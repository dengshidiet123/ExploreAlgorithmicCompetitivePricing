# -*- coding: utf-8 -*-
"""Batch-plot mean learning curves with shaded 95% confidence intervals.

The script discovers the six TD/TP × cal/edge/sim cases below ROOT_FOLDER,
aggregates seeds 1..50, and saves each case's figures back into that case folder.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# =================== STYLE ===================
plt.rcParams.update({
    "font.size": 12,
    "axes.labelsize": 14,
    "axes.labelweight": "bold",
    "axes.titlesize": 12,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "xtick.major.width": 1.2,
    "ytick.major.width": 1.2,
    "axes.linewidth": 1.2,
    "legend.fontsize": 11,
})


# =================== CONFIG ===================
# 此目录下应包含 logs_1127_TD_cal、...、logs_1127_TP_sim 六个文件夹。
# ROOT_FOLDER = Path(
#     "logs"
# )

ROOT_FOLDER = Path(
    "logs"
)


RUN_IDS = tuple(range(1, 51))
AGENT_IDS = (0, 1)
EPOCHS = 100

# 如某组实验的训练长度改变，只需修改这里；epoch 数仍固定为 100。
# TOTAL_TIMESTEPS_BY_PAIR = {
#     "TD": 1_00_000,
#     "TP": 1_00_000,
# }

TOTAL_TIMESTEPS_BY_PAIR = {
    "PD": 1_00_000,
}

# 顶层目录代码 -> CSV 前缀及 Agent 0/1 算法。
# PAIR_CONFIG = {
#     "TD": {
#         "csv_prefix": "TQL_DQN",
#         "algorithms": ("TQL", "DQN"),
#     },
#     "TP": {
#         "csv_prefix": "TQL_PPO",
#         "algorithms": ("TQL", "PPO"),
#     },
# }

PAIR_CONFIG = {
    "PD": {
        "csv_prefix": "PPOvDQN",
        "algorithms": ("PPO", "DQN"),
    },
}

ENV_ALIASES = {
    "cal": "calvano",
    "edge": "edgeworth",
    "sim": "simple",
}

BENCHMARKS = {
    "calvano": {
        "nash_price": 1.47,
        "monopoly_price": 1.93,
        "nash_profit": 0.223,
        "monopoly_profit": 0.337,
    },
    "simple": {
        "nash_price": 0.0,
        "monopoly_price": 0.5,
        "nash_profit": 0.0,
        "monopoly_profit": 0.125,
    },
    "edgeworth": {
        "nash_price": 0.0,
        "monopoly_price": 0.5,
        "nash_profit": 0.0,
        "monopoly_profit": 0.125,
    },
}

PHASE_OUTPUTS = {
    "learning": (
        "n_learning_curve_price_learning.png",
        "n_learning_curve_reward_learning.png",
    ),
    "evaluation": (
        "n_learning_curve_price_evaluation.png",
        "n_learning_curve_reward_evaluation.png",
    ),
    "fair_eval": (
        "n_learning_curve_price_fair_evaluation.png",
        "n_learning_curve_reward_fair_evaluation.png",
    ),
}

# 保持旧脚本行为：默认只画 fair evaluation。
# 如需全部阶段，改成 tuple(PHASE_OUTPUTS)。
PHASES_TO_PLOT = ("fair_eval",)
# PHASES_TO_PLOT = ("evaluation",)

# None | "ma" | "ema"
EPOCH_SMOOTH_KIND = None
EPOCH_MA_WINDOW = 5
EPOCH_EMA_HALFLIFE = 10

FIGSIZE = (5.8, 3.2)
DPI = 200
AGENT_COLORS = ["#1f77b4", "#ff7f0e"]
NASH_COLOR = "#d62728"
MONO_COLOR = "#000000"


@dataclass(frozen=True)
class CaseConfig:
    case_dir: Path
    pair_code: str
    env_code: str
    environment: str
    csv_prefix: str
    algorithms: tuple[str, str]
    total_timesteps: int

    @property
    def epoch_size(self) -> int:
        return self.total_timesteps // EPOCHS

    @property
    def agent_algorithms(self) -> dict[int, str]:
        return dict(zip(AGENT_IDS, self.algorithms))


def discover_cases(root_folder: Path) -> list[CaseConfig]:
    """Discover logs_1127_(TD|TP)_(cal|edge|sim) folders."""
    # pattern = re.compile(r"logs_1127_(TD|TP)_(cal|edge|sim)", re.I)
    pattern = re.compile(r"logs_1127_(PD)_(cal|edge|sim)", re.I)
    cases: list[CaseConfig] = []
    for case_dir in sorted(path for path in root_folder.iterdir() if path.is_dir()):
        match = pattern.fullmatch(case_dir.name)
        if not match:
            continue
        pair_code, env_code = (value.upper() for value in match.groups())
        env_code = env_code.lower()
        pair = PAIR_CONFIG[pair_code]
        cases.append(CaseConfig(
            case_dir=case_dir,
            pair_code=pair_code,
            env_code=env_code,
            environment=ENV_ALIASES[env_code],
            csv_prefix=str(pair["csv_prefix"]),
            algorithms=pair["algorithms"],
            total_timesteps=TOTAL_TIMESTEPS_BY_PAIR[pair_code],
        ))
    return cases


def _phase_token(phase: str) -> str:
    tokens = {
        "learning": "LEARN",
        "evaluation": "EVAL",
        "fair_eval": "FAIR",
    }
    try:
        return tokens[phase]
    except KeyError as exc:
        raise ValueError(f"Unknown phase: {phase}") from exc


def _filename(case: CaseConfig, phase: str, metric: str, agent_id: int) -> str:
    return (
        f"{case.csv_prefix}_{_phase_token(phase)}_"
        f"{metric}_agent{agent_id}.csv"
    )


def _find_csv(
    case: CaseConfig,
    run_id: int,
    phase: str,
    metric: str,
    agent_id: int,
) -> Path | None:
    """Find the unique phase CSV inside one seed folder."""
    run_dir = case.case_dir / f"{case.pair_code}_{case.env_code}_{run_id}"
    if not run_dir.is_dir():
        return None
    filename = _filename(case, phase, metric, agent_id)
    matches = sorted(
        path
        for path in run_dir.rglob(filename)
        if path.parent.name == phase
    )
    if len(matches) > 1:
        raise RuntimeError(
            f"{run_dir}: found multiple {phase}/{filename} files: {matches}"
        )
    return matches[0] if matches else None


def _collect(
    case: CaseConfig,
    run_ids: Sequence[int],
    phase: str,
    metric: str,
    agent_id: int,
) -> tuple[np.ndarray, int]:
    seqs: list[np.ndarray] = []
    for run_id in run_ids:
        csv_path = _find_csv(case, run_id, phase, metric, agent_id)
        if csv_path is None:
            print(
                f"[WARN] {case.case_dir.name}/run {run_id}: missing "
                f"{phase}/{_filename(case, phase, metric, agent_id)}"
            )
            continue
        try:
            arr = pd.read_csv(csv_path, header=None).iloc[:, 0].to_numpy()
        except Exception as exc:
            print(f"[WARN] read error {csv_path}: {exc}")
            continue
        seqs.append(arr)

    if not seqs:
        return np.empty((0, 0)), 0
    length = min(min(len(values) for values in seqs), case.total_timesteps)
    data = np.stack([values[:length] for values in seqs], axis=0)
    return data, data.shape[0]


def _to_epochs(data: np.ndarray, epoch_size: int) -> np.ndarray:
    if data.size == 0:
        return data
    n_runs, length = data.shape
    n_epochs = length // epoch_size
    if n_epochs == 0:
        return np.empty((n_runs, 0))
    usable = data[:, :n_epochs * epoch_size]
    return usable.reshape(n_runs, n_epochs, epoch_size).mean(axis=2)


def _smooth_epoch_series(values: np.ndarray) -> np.ndarray:
    if EPOCH_SMOOTH_KIND is None:
        return values
    series = pd.Series(values)
    if EPOCH_SMOOTH_KIND == "ma" and EPOCH_MA_WINDOW > 1:
        return series.rolling(EPOCH_MA_WINDOW, min_periods=1).mean().to_numpy()
    if EPOCH_SMOOTH_KIND == "ema" and EPOCH_EMA_HALFLIFE > 0:
        return series.ewm(
            halflife=EPOCH_EMA_HALFLIFE, adjust=False
        ).mean().to_numpy()
    return values


def _aggregate_epochs(data_epoch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if data_epoch.size == 0:
        return np.array([]), np.array([])
    n_runs = data_epoch.shape[0]
    mean_raw = data_epoch.mean(axis=0)
    mean = _smooth_epoch_series(mean_raw)
    if n_runs <= 1:
        return mean, np.zeros_like(mean)
    standard_deviation = data_epoch.std(axis=0, ddof=1)
    ci = 1.96 * standard_deviation / np.sqrt(n_runs)
    return mean, ci


def _agent_label(case: CaseConfig, agent_id: int) -> str:
    return f"Agent {agent_id} ({case.agent_algorithms[agent_id]})"


def _beautify(axis, xlabel: str, ylabel: str) -> None:
    axis.set_xlabel(xlabel, fontweight="bold")
    axis.set_ylabel(ylabel, fontweight="bold")
    for tick in axis.get_xticklabels() + axis.get_yticklabels():
        tick.set_fontweight("bold")
    axis.grid(True, alpha=0.25)


def _add_legend(axis) -> None:
    axis.legend(
        loc="upper right",
        bbox_to_anchor=(0.98, 0.98),
        frameon=True,
        framealpha=0.9,
        fontsize=9,
        borderpad=0.25,
        labelspacing=0.25,
        handlelength=1.4,
        handletextpad=0.4,
    )


def _plot_metric(
    case: CaseConfig,
    phase: str,
    metric: str,
    ylabel: str,
    output_name: str,
    nash_value: float,
    monopoly_value: float,
) -> bool:
    fig, axis = plt.subplots(figsize=FIGSIZE, dpi=DPI)
    plotted = False
    run_counts: list[int] = []
    for index, agent_id in enumerate(AGENT_IDS):
        data, n_runs = _collect(case, RUN_IDS, phase, metric, agent_id)
        if n_runs == 0:
            continue
        epoch_data = _to_epochs(data, case.epoch_size)
        mean, ci = _aggregate_epochs(epoch_data)
        if mean.size == 0:
            print(
                f"[WARN] {case.case_dir.name}: {phase}/{metric}/agent{agent_id} "
                f"has fewer than {case.epoch_size} timesteps"
            )
            continue
        x = np.arange(1, len(mean) + 1)
        color = AGENT_COLORS[index % len(AGENT_COLORS)]
        axis.plot(
            x,
            mean,
            label=_agent_label(case, agent_id),
            color=color,
            linewidth=1.8,
        )
        axis.fill_between(x, mean - ci, mean + ci, color=color, alpha=0.20)
        run_counts.append(n_runs)
        plotted = True

    if plotted:
        axis.axhline(
            nash_value,
            color=NASH_COLOR,
            linestyle="--",
            linewidth=2.0,
            label=f"Nash {ylabel}",
        )
        axis.axhline(
            monopoly_value,
            color=MONO_COLOR,
            linestyle="-.",
            linewidth=2.0,
            label=f"Monopoly {ylabel}",
        )
        _beautify(axis, xlabel="Epoch", ylabel=ylabel)
        _add_legend(axis)
        fig.tight_layout()
        fig.savefig(case.case_dir / output_name, bbox_inches="tight")
        print(
            f"[DONE] {case.case_dir.name}/{output_name}: "
            f"runs per agent={run_counts}"
        )
    else:
        print(f"[WARN] {case.case_dir.name}: no {metric} data for phase={phase}")
    plt.close(fig)
    return plotted


def plot_phase(case: CaseConfig, phase: str) -> int:
    benchmark = BENCHMARKS[case.environment]
    out_price, out_reward = PHASE_OUTPUTS[phase]
    completed = 0
    completed += _plot_metric(
        case,
        phase,
        "actions",
        "Price",
        out_price,
        benchmark["nash_price"],
        benchmark["monopoly_price"],
    )
    completed += _plot_metric(
        case,
        phase,
        "rewards",
        "Profit",
        out_reward,
        benchmark["nash_profit"],
        benchmark["monopoly_profit"],
    )
    return completed


def plot_all_cases(root_folder: str | Path = ROOT_FOLDER) -> None:
    root_folder = Path(root_folder)
    cases = discover_cases(root_folder)
    if not cases:
        raise RuntimeError(
            f"{root_folder} 下没有找到 logs_1127_TD/TP_cal/edge/sim 目录"
        )

    completed = 0
    failures: list[tuple[str, Exception]] = []
    for case in cases:
        try:
            for phase in PHASES_TO_PLOT:
                completed += plot_phase(case, phase)
        except Exception as exc:
            failures.append((case.case_dir.name, exc))
            print(f"[ERROR] {case.case_dir.name}: {exc}")

    if failures:
        details = "; ".join(f"{name}: {exc}" for name, exc in failures)
        raise RuntimeError(f"{len(failures)} 个情形绘图失败：{details}")
    print(
        f"[ALL DONE] {len(cases)} cases, {completed} figures; "
        f"saved inside each case folder."
    )


if __name__ == "__main__":
    plot_all_cases()
