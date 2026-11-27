"""Compact RLlib callback for training, diagnostic, and final-test phases.

The callback performs no file I/O and creates no plots. It emits one scalar
per episode for each statistic needed by the experiment.
"""

from typing import Dict

import numpy as np
from ray.rllib.algorithms.callbacks import DefaultCallbacks
from ray.rllib.evaluation import Episode


AGENTS = ("agent0", "agent1")


def create_callback(algorithm_name, environment_config):
    """Backward-compatible callback factory."""
    def callback(*args, **kwargs):
        return CustomMetricCallback(
            algorithm_name, environment_config, *args, **kwargs
        )
    return callback


class CustomMetricCallback(DefaultCallbacks):
    """Collect compact episode-level economic metrics only."""

    DISP_EPS = 1e-6

    def __init__(self, phase: str, environment_config: Dict, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.phase = phase
        self.env_cfg = dict(environment_config)

    def on_episode_start(
        self, *, worker, base_env, policies, episode: Episode,
        env_index: int, **kwargs
    ):
        # These lists live only for one episode and are never exported.
        for aid in AGENTS:
            episode.user_data[f"{aid}_prices"] = []
            episode.user_data[f"{aid}_rewards"] = []

    def on_episode_step(
        self, *, worker, base_env, policies, episode: Episode,
        env_index: int, **kwargs
    ):
        for aid in AGENTS:
            info = episode.last_info_for(aid) or {}
            if "action" in info:
                episode.user_data.setdefault(f"{aid}_prices", []).append(
                    float(info["action"])
                )
            reward = episode.last_reward_for(aid)
            if reward is not None:
                episode.user_data.setdefault(f"{aid}_rewards", []).append(
                    float(reward)
                )

    @staticmethod
    def _mean(values) -> float:
        array = np.asarray(values, dtype=float)
        return float(np.mean(array)) if array.size else float("nan")

    @staticmethod
    def _normalized(value: float, low, high) -> float:
        if low is None or high is None or not np.isfinite(value):
            return float("nan")
        denominator = float(high) - float(low)
        if abs(denominator) < 1e-12:
            return float("nan")
        return float((value - float(low)) / denominator)

    def on_episode_end(
        self, *, worker, base_env, policies, episode: Episode,
        env_index: int, **kwargs
    ):
        info0 = episode.last_info_for("agent0") or {}
        refs = {
            "nash_price": info0.get("nash"),
            "monopoly_price": info0.get("monopoly"),
            "nash_profit": info0.get("nash_profit"),
            "monopoly_profit": info0.get("monopoly_profit"),
            "low_p": info0.get("low_price"),
            "high_p": info0.get("high_price"),
            "low_r": info0.get("low_profit"),
            "high_r": info0.get("high_profit"),
        }

        # One reference value per episode keeps each result auditable.
        for name, value in refs.items():
            if value is not None:
                episode.hist_data.setdefault(f"ref_{name}", []).append(
                    float(value)
                )

        price_arrays = {}
        for aid in AGENTS:
            prices = np.asarray(
                episode.user_data.get(f"{aid}_prices", []), dtype=float
            )
            rewards = np.asarray(
                episode.user_data.get(f"{aid}_rewards", []), dtype=float
            )
            price_arrays[aid] = prices

            mean_price = self._mean(prices)
            mean_profit = self._mean(rewards)
            collusion = self._normalized(
                mean_profit, refs["nash_profit"], refs["monopoly_profit"]
            )
            rpdi = self._normalized(
                mean_price, refs["nash_price"], refs["monopoly_price"]
            )

            for metric, value in (
                ("mean_price", mean_price),
                ("mean_profit", mean_profit),
                ("collusion", collusion),
                ("rpdi", rpdi),
            ):
                episode.hist_data.setdefault(
                    f"{aid}_{metric}_ep", []
                ).append(float(value))

        p0 = price_arrays["agent0"]
        p1 = price_arrays["agent1"]
        paired = min(p0.size, p1.size)
        if paired:
            p0 = p0[:paired]
            p1 = p1[:paired]
            sigma = np.abs(p0 - p1) / np.sqrt(2.0)
            mean_price = 0.5 * (p0 + p1)
            cv = sigma / (mean_price + float(self.DISP_EPS))
            cv = cv[np.isfinite(cv)]
            dispersion_cv = self._mean(cv)
        else:
            dispersion_cv = float("nan")

        episode.hist_data.setdefault("dispersion_cv_ep", []).append(
            float(dispersion_cv)
        )

        # Only the independent frozen-policy test retains timestep-level data.
        # Training and diagnostic rollouts remain episode-level only.  The
        # orchestration script immediately compresses these test samples into
        # a joint-price histogram plus one representative episode CSV.
        if self.phase.endswith("_FINAL_TEST"):
            rewards0 = np.asarray(
                episode.user_data.get("agent0_rewards", []), dtype=float
            )
            rewards1 = np.asarray(
                episode.user_data.get("agent1_rewards", []), dtype=float
            )
            aligned = min(p0.size, p1.size, rewards0.size, rewards1.size)
            if aligned:
                episode.hist_data.setdefault(
                    "test_price_agent0_ts", []
                ).extend(map(float, p0[:aligned]))
                episode.hist_data.setdefault(
                    "test_price_agent1_ts", []
                ).extend(map(float, p1[:aligned]))
                episode.hist_data.setdefault(
                    "test_profit_agent0_ts", []
                ).extend(map(float, rewards0[:aligned]))
                episode.hist_data.setdefault(
                    "test_profit_agent1_ts", []
                ).extend(map(float, rewards1[:aligned]))
                episode.hist_data.setdefault(
                    "test_episode_length_ep", []
                ).append(int(aligned))
