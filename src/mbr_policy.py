import csv
import hashlib
import json
import os

import numpy as np
from typing import Dict, Any, Tuple

from ray.rllib.policy.policy import Policy
from ray.rllib.policy.sample_batch import SampleBatch


def _fingerprint(environment_type, price_points, params, self_idx):
    """Return a stable cache key without depending on a separate mbr_utils.py."""
    normalized = {
        "environment_type": str(environment_type),
        "price_points": np.asarray(price_points, dtype=float).tolist(),
        "params": {
            key: (
                np.asarray(value).tolist()
                if isinstance(value, (np.ndarray, list, tuple))
                else value
            )
            for key, value in sorted(params.items())
        },
        "self_idx": int(self_idx),
    }
    payload = json.dumps(normalized, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()





# ========= 固定 MBR 策略（查表 + 可选惯性/保存/调试） =========
_BR_CACHE = {}

class MBRPolicy(Policy):
    """
    agent0 的固定策略：基于【查表】的 myopic best response。
    - 启动时预计算 br_table[opp_idx] -> best_action_idx（带缓存，避免重复 O(m^2)）
    - 观测解析：支持
        * obs_extract="concat_hist" + obs_encoding="onehot"/"index"（常用，k=1）
        * obs_extract="last_is_opp_index"
    - br_inertia∈(0,1)：以该概率保持上一动作，平滑跳价
    - 可选保存 br 表（.npy + .csv），以及前 N 步调试落盘
    """
    def __init__(self, observation_space, action_space, config):
        super().__init__(observation_space, action_space, config)

        # 必要参数
        self.environment_type: str = config["environment_type"]
        self.price_points: np.ndarray = np.asarray(config["price_points"], dtype=float)
        self.m: int = int(len(self.price_points))
        self.self_idx: int = int(config.get("self_idx", 0))
        self.params: Dict[str, Any] = dict(config["params"])

        # 观测解析配置
        self.obs_extract: str = config.get("obs_extract", "concat_hist")  # "concat_hist" | "last_is_opp_index"
        self.obs_encoding: str = config.get("obs_encoding", "onehot")     # "onehot" | "index"
        self.k: int = int(config.get("k", 1))

        # 惯性与调试/保存
        self.br_inertia: float = float(config.get("br_inertia", 0.0))
        self.save_br_table_flag: bool = bool(config.get("save_br_table", False))
        self.br_save_dir: str = str(config.get("br_save_dir", "outputs/br_tables"))

        self.debug_first_n: int = int(config.get("debug_first_n", 0))
        self.debug_every: int = int(config.get("debug_every", 1))
        self.debug_dir: str = str(config.get("debug_dir", "outputs/debug"))

        self._last_action = None
        self._step_counter = 0
        self._debug_file = None
        self._debug_writer = None

        # 预计算（带缓存）
        fp = _fingerprint(self.environment_type, self.price_points, self.params, self.self_idx)
        if fp in _BR_CACHE:
            self.br_table = _BR_CACHE[fp]
        else:
            self.br_table = self._precompute_br_table()
            _BR_CACHE[fp] = self.br_table

        if self.save_br_table_flag:
            self._save_br_table_files()

        if self.debug_first_n > 0:
            os.makedirs(self.debug_dir, exist_ok=True)
            dbg_path = os.path.join(self.debug_dir, "mbr_step_debug.csv")
            self._debug_file = open(dbg_path, "w", newline="", encoding="utf-8")
            self._debug_writer = csv.writer(self._debug_file)
            self._debug_writer.writerow(
                ["step", "obs_preview", "opp_last_idx", "opp_price", "br_idx", "br_price"]
            )

    # ---- 即时利润（与你 env 的定义一致）----
    def _immediate_profit(self, prices, agent_idx):
        et = self.environment_type
        if et == "simple":
            M = float(self.params["market_size"]); mc = float(self.params["mc"])
            p0, p1 = prices
            if agent_idx == 0:
                d = (M - p0) if p0 < p1 else (0.5 * (M - p0) if p0 == p1 else 0.0)
                return (p0 - mc) * d
            else:
                d = (0.0 if p0 < p1 else (0.5 * (M - p1) if p0 == p1 else (M - p1)))
                return (p1 - mc) * d

        elif et == "linear":
            p0, p1 = prices
            if p0 < p1:
                d0, d1 = (10 - p0)/2, 0.0
            elif p0 == p1:
                d0 = d1 = (10 - p0)/4
            else:
                d0, d1 = 0.0, (10 - p1)/2
            d = d0 if agent_idx == 0 else d1
            mc_lin = float(self.params["mc_linear"])
            return (prices[agent_idx] - mc_lin) * d

        elif et == "edgeworth":
            M = float(self.params["market_size"]); c0 = float(self.params["c0"]); c1 = float(self.params["c1"]); mc = float(self.params["mc"])
            p0, p1 = prices
            if p0 < p1:
                d0, d1 = min(c0, M - p0), 0.0
            elif p0 == p1:
                d0 = d1 = (M - p0)/2.0
            else:
                d0, d1 = 0.0, min(c1, M - p1)
            d = d0 if agent_idx == 0 else d1
            return (prices[agent_idx] - mc) * d

        elif et == "calvano":
            a_vec = np.asarray(self.params["a"], dtype=float)
            a0_out = float(self.params["a_0"])
            mu = float(self.params["mu"])
            M = float(self.params.get("M", 1.0))
            c_i = float(self.params["c_i"])
            p0, p1 = prices
            u0 = (a_vec[0] - p0) / mu
            u1 = (a_vec[1] - p1) / mu
            den = np.exp(u0) + np.exp(u1) + np.exp(a0_out/mu)
            share0 = np.exp(u0) / den
            share1 = np.exp(u1) / den
            d = M * (share0 if agent_idx == 0 else share1)
            return (prices[agent_idx] - c_i) * d

        else:
            raise ValueError(f"Unknown environment_type: {et}")

    def _precompute_br_table(self):
        br_table = np.zeros(self.m, dtype=np.int64)
        for opp_idx in range(self.m):
            opp_price = float(self.price_points[opp_idx])
            best_idx, best_val = 0, -1e30
            for a_idx, p_self in enumerate(self.price_points):
                prices = [0.0, 0.0]
                prices[self.self_idx] = float(p_self)
                prices[1 - self.self_idx] = opp_price
                prof = self._immediate_profit(prices, self.self_idx)
                if prof > best_val:
                    best_val, best_idx = prof, a_idx
            br_table[opp_idx] = best_idx
        return br_table

    def _save_br_table_files(self):
        os.makedirs(self.br_save_dir, exist_ok=True)
        npy_path = os.path.join(self.br_save_dir, "br_table.npy")
        np.save(npy_path, self.br_table)

        csv_path = os.path.join(self.br_save_dir, "br_table.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["opp_idx", "opp_price", "br_idx", "br_price", "br_profit"])
            for opp_idx in range(self.m):
                opp_price = float(self.price_points[opp_idx])
                br_idx = int(self.br_table[opp_idx])
                br_price = float(self.price_points[br_idx])
                prices = [0.0, 0.0]
                prices[self.self_idx] = br_price
                prices[1 - self.self_idx] = opp_price
                br_profit = float(self._immediate_profit(prices, self.self_idx))
                w.writerow([opp_idx, opp_price, br_idx, br_price, br_profit])
        print(f"[MBR] BR table saved: {npy_path}, {csv_path}")

    # ---- 解析 obs -> 对手上一期动作索引 ----
    def _extract_opp_last_idx(self, obs: np.ndarray) -> int:
        obs = np.asarray(obs).reshape(-1)
        if self.obs_extract == "last_is_opp_index":
            return int(obs[-1])

        if self.obs_extract == "concat_hist":
            if self.obs_encoding == "index":
                # 期望 obs 长度 = 2k，前 k 为 self 历史，后 k 为 opp 历史（k=1 时取最后一位）
                if self.self_idx == 0:
                    return int(obs[2*self.k - 1])
                else:
                    return int(obs[self.k - 1])
            elif self.obs_encoding == "onehot":
                # 常用：k=1，obs = [self_onehot(m), opp_onehot(m)]
                if self.k != 1:
                    raise ValueError("onehot+concat_hist 示范默认 k=1；如需 k>1，请在此扩展。")
                if self.self_idx == 0:
                    seg = obs[self.m: 2*self.m]
                else:
                    seg = obs[0: self.m]
                return int(np.argmax(seg))
            else:
                raise ValueError(f"Unknown obs_encoding: {self.obs_encoding}")

        raise ValueError(f"Unknown obs_extract: {self.obs_extract}")

    # ---- 查表 + 可选惯性 + 可选调试 ----
    def compute_actions(self, obs_batch, state_batches=None, prev_action_batch=None,
                        prev_reward_batch=None, info_batch=None, episodes=None, **kwargs):
        actions = []
        for obs in obs_batch:
            self._step_counter += 1
            opp_last_idx = self._extract_opp_last_idx(obs)
            br_idx = int(self.br_table[opp_last_idx])

            if 0.0 < self.br_inertia < 1.0 and self._last_action is not None:
                act_idx = int(self._last_action) if (np.random.rand() < self.br_inertia) else br_idx
            else:
                act_idx = br_idx
            self._last_action = act_idx
            actions.append(act_idx)

            if self.debug_first_n > 0 and (self._step_counter <= self.debug_first_n) and \
               ((self._step_counter - 1) % max(1, self.debug_every) == 0):
                opp_price = float(self.price_points[opp_last_idx])
                br_price  = float(self.price_points[br_idx])
                preview = np.array2string(np.asarray(obs).reshape(-1)[:min(10, len(obs))], precision=2)
                print(f"[MBR-debug] step={self._step_counter} opp_last_idx={opp_last_idx} "
                      f"opp_price={opp_price:.4f} br_idx={br_idx} br_price={br_price:.4f}")
                if self._debug_writer is not None:
                    self._debug_writer.writerow([self._step_counter, preview, opp_last_idx, opp_price, br_idx, br_price])

        return np.asarray(actions, dtype=np.int64), [], {}

    def learn_on_batch(self, samples: SampleBatch):  # 固定策略：不学习
        return {}

    def get_weights(self):
        """Serialize the fixed BR table so the joint snapshot is auditable."""
        return {"br_table": np.asarray(self.br_table, dtype=np.int64).copy()}

    def set_weights(self, weights):
        # Older snapshots stored an empty dict because MBR has no learned
        # parameters.  Accept those snapshots, while restoring newer ones.
        if not weights or "br_table" not in weights:
            return
        table = np.asarray(weights["br_table"], dtype=np.int64)
        if table.shape != (self.m,):
            raise ValueError(
                f"Invalid MBR br_table shape {table.shape}; expected {(self.m,)}."
            )
        self.br_table = table.copy()

    def __del__(self):
        try:
            if self._debug_file is not None:
                self._debug_file.close()
        except Exception:
            pass
