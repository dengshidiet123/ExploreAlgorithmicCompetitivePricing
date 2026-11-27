import os, csv, logging, argparse
import random, numpy as np, torch, ray
from typing import Dict, Any, Tuple

from ray.tune import register_env

from ray.rllib.policy.policy import Policy, PolicySpec
from ray.rllib.policy.sample_batch import SampleBatch
from tql_drl_utils import _decode_obs_indices



class TQLPolicy(Policy):
    """
    Tabular Q-Learning 策略（用于“成熟但仍缓慢学习”的对手）.

    配置项（config 字段）：
      # 基本
      m: int                      # 离散价格数量（动作数）
      k: int                      # 历史长度编码参数（决定状态维度）
      gamma: float                # 折扣因子（默认 0.95）

      # 在线更新控制（本文件的核心）
      train_enabled: bool         # 是否允许阶段2在线更新（默认 False）
      alpha_init: float           # 恒定学习率 α（默认 0.1）
      update_every_n: int         # 每 N 个 timestep 允许一次更新（默认 10；1=每步）
      p_update: float             # 在允许步里，以该概率真正执行更新（默认 1.0）
      freeze_after_timesteps: int # 到达该全局步数后彻底冻结更新（默认 0=不启用）

      # 探索率 ε（严格尊重 explore=True/False）
      epsilon_mode: str           # "exp" / "linear" / "greedy"（默认 "exp"）
      epsilon_start: float        # ε 起始值（默认 1.0）
      epsilon_end: float          # ε 终值（默认 0.05）
      epsilon_decay_timesteps: int# 退火覆盖步数（默认 100_000）

      # 其他
      init_q_path: str | None     # 预训练 Q 的 .npy 路径
      seed: int                   # 随机种子
    """

    def __init__(self, observation_space, action_space, config: Dict[str, Any]):
        super().__init__(observation_space, action_space, config)

        # ---- 基本参数 ----
        self.m: int = int(config["m"])
        self.k: int = int(config.get("k", 1))
        self.gamma: float = float(config.get("gamma", 0.95))

        # ---- 在线更新控制（恒定α + 逐样本门控 + 可选冻结）----
        self.train_enabled: bool = bool(config.get("train_enabled", False))
        self.alpha_init: float = float(config.get("alpha_init", 0.1))
        self.update_every_n: int = int(config.get("update_every_n", 10))
        self.p_update: float = float(config.get("p_update", 1.0))
        self.freeze_after_timesteps: int = int(config.get("freeze_after_timesteps", 0))

        # ---- ε 探索设置 ----
        self.eps0: float = float(config.get("epsilon_start", 1.0))
        self.eps_end: float = float(config.get("epsilon_end", 0.05))
        self.eps_decay_timesteps: int = int(config.get("epsilon_decay_timesteps", 100_000))
        self.eps_mode: str = str(config.get("epsilon_mode", "exp")).lower()

        if self.eps_mode == "exp":
            # eps(t) = eps0 * exp(-decay * t)
            self.eps_decay = (np.log(max(self.eps0, 1e-8) / max(self.eps_end, 1e-8))
                              / max(self.eps_decay_timesteps, 1))
        elif self.eps_mode == "linear":
            # eps(t) = max(eps_end, eps0 - slope * t)
            self.eps_slope = (self.eps0 - self.eps_end) / max(self.eps_decay_timesteps, 1)
        elif self.eps_mode == "greedy":
            pass  # _epsilon() 会直接返回 0
        else:
            raise ValueError(f"Unsupported epsilon_mode={self.eps_mode}")

        # ---- Q 表 ----
        q_shape = (self.m,) * (2 * self.k) + (self.m,)
        self.q = np.zeros(q_shape, dtype=np.float32)

        # ---- 全局 timestep 计数器（在 compute_actions 中每步自增）----
        self._t: int = 0

        # ---- 可选：加载预训练 Q ----
        init_q = config.get("init_q", None)
        init_q_path = config.get("init_q_path", None)
        if init_q is not None:
            arr = np.asarray(init_q, dtype=np.float32)
            if arr.shape != q_shape:
                raise ValueError(f"Loaded Q shape {arr.shape} != expected {q_shape}")
            self.q[...] = arr
            print("[TQL] Loaded pretrained Q from in-memory snapshot")
        elif init_q_path:
            arr = np.load(init_q_path)
            if arr.shape != q_shape:
                raise ValueError(f"Loaded Q shape {arr.shape} != expected {q_shape}")
            self.q[...] = arr
            print(f"[TQL] Loaded pretrained Q from: {init_q_path}")

        # ---- 随机数 ----
        seed = int(config.get("seed", 0))
        self.rng = np.random.default_rng(seed)
        self._last_compute_explore = True

    # ---------- 内部：计算当前 ε ----------
    def _epsilon(self) -> float:
        if self.eps_mode == "exp":
            eps = float(self.eps0 * np.exp(-self.eps_decay * self._t))
            eps = float(max(self.eps_end, min(self.eps0, eps)))
        elif self.eps_mode == "linear":
            eps = float(self.eps0 - self.eps_slope * self._t)
            eps = float(max(self.eps_end, min(self.eps0, eps)))
        else:  # greedy
            eps = 0.0
        return eps

    # ---------- 必需：选择动作 ----------
    def compute_actions(self,
                        obs_batch,
                        state_batches=None,
                        prev_action_batch=None,
                        prev_reward_batch=None,
                        info_batch=None,
                        episodes=None,
                        **kwargs):
        """
        严格使用 RLlib 的 explore 标志（kwargs.get("explore", True)）。
        仅 training 决策（explore=True）使 _t 自增；diagnostic/test 不推进
        ε 退火或更新门控的时间索引。
        """
        explore: bool = bool(kwargs.get("explore", True))
        self._last_compute_explore = explore
        actions = []

        for obs in obs_batch:
            idx = _decode_obs_indices(obs, self.m, self.k)
            row = self.q[idx + (slice(None),)]

            if not explore:
                # Diagnostic/test must be deterministic and must not consume
                # the training RNG stream when several actions share max Q.
                a = int(np.argmax(row))
            elif self.rng.random() < self._epsilon():
                a = int(self.rng.integers(self.m))
            else:
                max_idxs = np.flatnonzero(row == row.max())
                a = int(self.rng.choice(max_idxs))

            actions.append(a)
            if explore:
                self._t += 1

            # 可选：监控 ε（减少打印频率）
            if explore and (self._t % 10000) == 0:
                print(f"[TQL] t={self._t} epsilon={self._epsilon():.6f} train_enabled={self.train_enabled}")

        return np.asarray(actions, dtype=np.int64), [], {}

    # ---------- 关键：逐样本门控的 TD(0) 更新 ----------
    def postprocess_trajectory(self, sample_batch: SampleBatch, other_agent_batches=None, episode=None):
        """
        采样端在收集到一个 fragment/episode 后调用。
        我们对 batch 中每条 transition 单独按照：
          - 每 update_every_n 步才允许更新；
          - 在允许步里，再以 p_update 的概率更新；
          - 如果达到 freeze_after_timesteps 则完全停止更新；
        来执行表格 Q-learning 的 TD(0) 更新（恒定 alpha）。
        """
        # 冻结：超出阈值后不再更新
        if (
            not self.train_enabled
            or not self._last_compute_explore
            or (self.freeze_after_timesteps and self._t >= self.freeze_after_timesteps)
        ):
            return sample_batch

        obs = np.asarray(sample_batch[SampleBatch.OBS])
        acts = np.asarray(sample_batch[SampleBatch.ACTIONS], dtype=np.int64)
        rews = np.asarray(sample_batch[SampleBatch.REWARDS], dtype=np.float32)
        next_obs = np.asarray(sample_batch[SampleBatch.NEXT_OBS])
        terms = np.asarray(sample_batch.get(SampleBatch.TERMINATEDS, np.zeros_like(rews, dtype=np.bool_)))
        truncs = np.asarray(sample_batch.get(SampleBatch.TRUNCATEDS, np.zeros_like(rews, dtype=np.bool_)))
        dones = np.logical_or(terms, truncs)

        n = len(acts)

        # 估算该 fragment 覆盖的时间范围 [t_start, t_end)
        # 注意：_t 在 compute_actions 中每步 +1，到这里时一般指向 fragment 结束后的计数
        t_end = self._t
        t_start = t_end - n

        for i in range(n):
            t_i = t_start + i

            # —— 逐样本门控：每 update_every_n 步才允许更新
            if self.update_every_n > 1 and (t_i % self.update_every_n) != 0:
                continue
            # —— 概率门控：进一步降频
            if self.p_update < 1.0 and self.rng.random() > self.p_update:
                continue
            # —— 冻结判定：若 fragment 跨越了冻结点，仍以当前步 t_i 为准
            if self.freeze_after_timesteps and t_i >= self.freeze_after_timesteps:
                continue

            s_idx = _decode_obs_indices(obs[i], self.m, self.k)
            a = int(acts[i]); r = float(rews[i])
            ns_idx = _decode_obs_indices(next_obs[i], self.m, self.k)

            if dones[i]:
                target = r
            else:
                best_next = float(np.max(self.q[ns_idx + (slice(None),)]))
                target = r + self.gamma * best_next

            q_old = float(self.q[s_idx + (a,)])
            delta = target - q_old

            # 恒定 α 更新（不裁剪）
            self.q[s_idx + (a,)] = q_old + self.alpha_init * delta

        return sample_batch

    # ---------- Learner 端更新（不使用） ----------
    def learn_on_batch(self, samples: SampleBatch):
        # 不让 learner 端更新（policies_to_train 不包含该策略）
        return {}

    # ---------- 状态保存/恢复 ----------
    def get_weights(self):
        return {
            "q": self.q.copy(),
            "t": self._t,
            "rng_state": self.rng.bit_generator.state,
        }

    def set_weights(self, weights):
        if "q" in weights:
            self.q[...] = weights["q"]
        if "t" in weights:
            self._t = int(weights["t"])
        if "rng_state" in weights:
            self.rng.bit_generator.state = weights["rng_state"]




# # ========= 自定义：TQL 策略（仅作对手，不训练） =========
# class TQLPolicy(Policy):
#     def __init__(self, observation_space, action_space, config):
#         super().__init__(observation_space, action_space, config)
#         self.m: int = int(config["m"])
#         self.k: int = int(config.get("k", 1))
#         self.alpha: float = float(config.get("alpha", 0.1))
#         self.gamma: float = float(config.get("gamma", 0.95))
#         self.eps0: float = float(config.get("epsilon_start", 1.0))

#         # 兼容 max_steps_total / max_steps
#         expected_T = int(config.get("max_steps_total", config.get("max_steps", 200_000)))
#         self.expected_T = expected_T
#         print("TQL expected T: ", self.expected_T)

#         tql_eps_start = 1.0
#         tql_eps_end = 0.05   # 训练期保留适度探索（比你之前的 0.001 更稳）
#         self.eps_decay = float(np.log(tql_eps_start / tql_eps_end) / self.expected_T)

#         q_shape = (self.m,) * (2 * self.k) + (self.m,)
#         self.q = np.zeros(q_shape, dtype=np.float32)
#         self._t = 0


#         # ---- 可选：加载预训练 Q 表 ----
#         init_q_path = config.get("init_q_path", None)
#         if init_q_path:
#             arr = np.load(init_q_path)
#             if arr.shape != q_shape:
#                 raise ValueError(f"Loaded Q shape {arr.shape} != expected {q_shape}")
#             self.q[...] = arr
#             print(f"[TQL] Loaded pretrained Q from: {init_q_path}")


#         seed = int(config.get("seed", 0))
#         self.rng = np.random.default_rng(seed)

#     def _epsilon(self) -> float:
#         return float(self.eps0 * np.exp(-self.eps_decay * self._t))

#     def compute_actions(self, obs_batch, state_batches=None, prev_action_batch=None,
#                         prev_reward_batch=None, info_batch=None, episodes=None, **kwargs):
#         is_sampling = episodes is not None
#         explore = True if is_sampling else kwargs.get("explore", False)
#         actions = []
#         for obs in obs_batch:
#             idx = _decode_obs_indices(obs, self.m, self.k)
#             if explore:
#                 eps = self._epsilon()
#                 if self.rng.random() < eps:
#                     a = int(self.rng.integers(self.m))
#                 else:
#                     row = self.q[idx + (slice(None),)]
#                     max_idxs = np.flatnonzero(row == row.max())
#                     a = int(self.rng.choice(max_idxs))
#                 self._t += 1
#                 if self._t % 1000 == 0:
#                     print(f"[TQL] step={self._t}  epsilon={self._epsilon():.6f}")
#             else:
#                 row = self.q[idx + (slice(None),)]
#                 max_idxs = np.flatnonzero(row == row.max())
#                 a = int(self.rng.choice(max_idxs))
#             actions.append(a)
#         return np.asarray(actions, dtype=np.int64), [], {}

#     def postprocess_trajectory(self, sample_batch: SampleBatch, other_agent_batches=None, episode=None):
#         obs = np.asarray(sample_batch[SampleBatch.OBS])
#         acts = np.asarray(sample_batch[SampleBatch.ACTIONS], dtype=np.int64)
#         rews = np.asarray(sample_batch[SampleBatch.REWARDS], dtype=np.float32)
#         next_obs = np.asarray(sample_batch[SampleBatch.NEXT_OBS])
#         terms = np.asarray(sample_batch.get(SampleBatch.TERMINATEDS, np.zeros_like(rews, dtype=np.bool_)))
#         truncs = np.asarray(sample_batch.get(SampleBatch.TRUNCATEDS, np.zeros_like(rews, dtype=np.bool_)))
#         dones = np.logical_or(terms, truncs)

#         n = len(acts)
#         for i in range(n):
#             s_idx = _decode_obs_indices(obs[i], self.m, self.k)
#             a = int(acts[i]); r = float(rews[i])
#             ns_idx = _decode_obs_indices(next_obs[i], self.m, self.k)
#             if dones[i]:
#                 target = r
#             else:
#                 best_next = float(np.max(self.q[ns_idx + (slice(None),)]))
#                 target = r + self.gamma * best_next
#             q_old = float(self.q[s_idx + (a,)])
#             self.q[s_idx + (a,)] = q_old + self.alpha * (target - q_old)
#         return sample_batch

#     def learn_on_batch(self, samples: SampleBatch):
#         # 不训练 TQL（仅作为对手）
#         return {}

#     def get_weights(self):
#         return {"q": self.q, "t": self._t}

#     def set_weights(self, weights):
#         if "q" in weights:
#             self.q[...] = weights["q"]
#         if "t" in weights:
#             self._t = int(weights["t"])

