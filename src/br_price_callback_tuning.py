# 只保留 BR 指标统计；不保存价格、不画图、不写任何文件
import numpy as np
from collections import deque
from typing import Dict
from ray.rllib.algorithms.callbacks import DefaultCallbacks

AGENTS = ("agent0", "agent1")
_BR_KEYS = ["br_hit"]


class BROnlyCallback(DefaultCallbacks):
    """只做三件事：
    1) 从 info 里抓 br_hit，按步求均值 -> episode.custom_metrics['br_ratio']
    2) 每个 iteration 计算 train/eval 的 br_ratio 均值
    3) 把 evaluation 的“最后 K 次均值”写回 result['metric_eval_last5_mean']（给 Tune 排序/早停用）
    """

    EVAL_TAIL_K = 5  # 稳定指标用最后 K 次 eval 的均值

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # 仅用于计算 eval_lastK 的历史缓存；不持久化
        self._eval_history = deque(maxlen=50)

    # ---- 小工具 ----
    def _extract_br_flag(self, info):
        if not isinstance(info, dict):
            return None
        for k in _BR_KEYS:
            if k in info:
                try:
                    return 1.0 if float(info[k]) > 0.0 else 0.0
                except Exception:
                    pass
        return None

    # ---- Episode 钩子 ----
    def on_episode_start(self, *, worker, base_env, policies, episode, env_index, **kwargs):
        episode.user_data["br_hits"] = []
        episode.user_data["br_total_steps"] = 0

    def on_episode_step(self, *, worker, base_env, policies, episode, env_index, **kwargs):
        # 抓 br_hit；若缺失则按 0 处理，保证“每步一位”
        br = self._extract_br_flag(episode.last_info_for("agent1"))
        if br is None:
            br = self._extract_br_flag(episode.last_info_for("agent0"))
        if br is None:
            br = 0.0
        episode.user_data["br_hits"].append(float(br))
        episode.user_data["br_total_steps"] += 1

    def on_episode_end(self, *, worker, base_env, policies, episode, env_index, **kwargs):
        hits = episode.user_data.get("br_hits", [])
        br_ratio = float(np.mean(hits)) if hits else 0.0
        episode.custom_metrics["br_ratio"] = br_ratio

    # ---- 每次训练迭代后 ----
    def on_train_result(self, *, algorithm, result: dict, **kwargs):
        # 计算 train/eval 的 br_ratio 均值（来自 sampler_results 或 custom_metrics）
        mean_train = self._compute_mean_from_result(result)
        mean_eval = self._compute_mean_from_result(result.get("evaluation") or {}, fallback=mean_train)

        # 写回 result（给 Reporter/Tune 用）
        result.setdefault("custom_metrics", {})["br_ratio_mean"] = mean_train
        result["metric_br_ratio_mean"] = mean_train
        result.setdefault("evaluation", {}).setdefault("custom_metrics", {})["br_ratio_mean"] = mean_eval
        result.setdefault("evaluation", {})["metric_br_ratio_mean"] = mean_eval

        # 维护 eval 的“最后 K 次均值”并写顶层指标（Tune 用它排序/早停）
        self._eval_history.append(float(mean_eval))
        tail_k = min(self.EVAL_TAIL_K, len(self._eval_history))
        eval_lastk_mean = float(np.mean(list(self._eval_history)[-tail_k:])) if tail_k > 0 else float(mean_eval)

        result["metric_eval_last5_mean"] = eval_lastk_mean
        result.setdefault("evaluation", {})["metric_eval_last5_mean"] = eval_lastk_mean

    # ---- 从 result 片段中取 br_ratio 列表均值 ----
    def _compute_mean_from_result(self, res_section: dict, fallback: float = 0.0) -> float:
        lst = None
        sr = res_section.get("sampler_results") or {}
        cm = sr.get("custom_metrics") or {}
        if isinstance(cm.get("br_ratio"), (list, tuple)):
            lst = cm["br_ratio"]
        if lst is None:
            cm2 = res_section.get("custom_metrics") or {}
            if isinstance(cm2.get("br_ratio"), (list, tuple)):
                lst = cm2["br_ratio"]
        return float(np.mean(lst)) if lst else float(fallback)
