import os
import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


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


# 填写包含 MD_cal_9、MD_edge_19、...、MT_sim_9 的总文件夹。
ROOT_FOLDER = Path(
    "logs"
)

AGENT_IDS = (0, 1)
EPOCHS = 100
LAST_K = 100

# 顶层目录首段 -> Agent 0、Agent 1 的算法。
ALGORITHM_PAIRS = {
    "MD": ("MBR", "DQN"),
    "MP": ("MBR", "PPO"),
    "MT": ("MBR", "TQL"),
}

# 顶层目录中间段 -> 环境全名。
ENV_ALIASES = {
    "sim": "simple",
    "edge": "edgeworth",
    "cal": "calvano",
}

# 各环境的基准线；如需调整，只改此表。
# 旧代码中的两组数值分别用于 simple/edgeworth 与 calvano (logit)。
BENCHMARKS = {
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
    "calvano": {
        "nash_price": 1.47,
        "monopoly_price": 1.93,
        "nash_profit": 0.223,
        "monopoly_profit": 0.337,
    },
}

OUT_PRICE = "eval_price_by_epoch.png"
OUT_REWARD = "eval_reward_by_epoch.png"
OUT_PRICE_LASTK = "eval_price_last100.png"
OUT_REWARD_LASTK = "eval_reward_last100.png"

AGENT_COLORS = ["#1f77b4", "#ff7f0e"]
NASH_COLOR = "#d62728"
MONO_COLOR = "#000000"


@dataclass(frozen=True)
class RunConfig:
    case_dir: Path
    eval_dir: Path
    case_name: str
    environment: str
    seed: int
    algorithms: tuple[str, str]
    total_timesteps: int

    @property
    def timesteps_per_epoch(self) -> int:
        return self.total_timesteps // EPOCHS

    @property
    def csv_prefix(self) -> str:
        return "_".join(self.algorithms)

    @property
    def agent_algorithms(self) -> dict[int, str]:
        return dict(zip(AGENT_IDS, self.algorithms))


def _parse_case(case_dir: Path) -> tuple[str, int, tuple[str, str], int]:
    """解析例如 MT_sim_9，并返回环境、seed、算法及总 timestep。"""
    match = re.fullmatch(r"(MD|MP|MT)_(sim|edge|cal)_(\d+)", case_dir.name)
    if not match:
        raise ValueError(
            f"无法识别目录名 {case_dir.name!r}；应类似 MD_cal_9 或 MT_sim_9"
        )
    pair_code, env_code, seed_text = match.groups()
    algorithms = ALGORITHM_PAIRS[pair_code]
    total_timesteps = 1_000_000 if "TQL" in algorithms else 100_000
    return ENV_ALIASES[env_code], int(seed_text), algorithms, total_timesteps


def _find_eval_dir(case_dir: Path) -> Path:
    """在一个情形目录内寻找唯一的 evaluation 文件夹。"""
    candidates = sorted(path for path in case_dir.rglob("evaluation") if path.is_dir())
    if len(candidates) != 1:
        raise RuntimeError(
            f"{case_dir}: 应有且只有一个 evaluation 文件夹，实际找到 {len(candidates)} 个"
        )
    return candidates[0]


def discover_runs(root_dir: Path) -> list[RunConfig]:
    """发现根目录下所有符合命名规则的情形。"""
    runs = []
    pattern = r"(MD|MP|MT)_(sim|edge|cal)_\d+"
    for case_dir in sorted(path for path in root_dir.iterdir() if path.is_dir()):
        if not re.fullmatch(pattern, case_dir.name):
            continue
        environment, seed, algorithms, total_timesteps = _parse_case(case_dir)
        runs.append(RunConfig(
            case_dir=case_dir,
            eval_dir=_find_eval_dir(case_dir),
            case_name=case_dir.name,
            environment=environment,
            seed=seed,
            algorithms=algorithms,
            total_timesteps=total_timesteps,
        ))
    return runs


def _agent_label(agent_id: int, agent_algorithms: dict[int, str]) -> str:
    algorithm = agent_algorithms.get(agent_id, "")
    return f"Agent {agent_id} ({algorithm})" if algorithm else f"Agent {agent_id}"


def _read_series(run: RunConfig, metric: str, agent_id: int) -> np.ndarray:
    """读取当前算法组合对应的 actions 或 rewards CSV。"""
    expected = run.eval_dir / f"{run.csv_prefix}_EVAL_{metric}_agent{agent_id}.csv"
    if not expected.is_file():
        # 兼容 CSV 前缀与顶层目录缩写不完全一致的情况。
        matches = sorted(run.eval_dir.glob(f"*_EVAL_{metric}_agent{agent_id}.csv"))
        if len(matches) == 1:
            expected = matches[0]
        else:
            available = ", ".join(path.name for path in matches) or "无"
            raise FileNotFoundError(
                f"{run.case_name}: 缺少 {expected.name}；可匹配文件：{available}"
            )
    return pd.read_csv(expected, header=None).iloc[:, 0].to_numpy()


def _to_epoch_mean(arr: np.ndarray, epochs: int, ts_per_epoch: int) -> np.ndarray:
    length = min(len(arr), epochs * ts_per_epoch)
    usable_epochs = length // ts_per_epoch
    if usable_epochs == 0:
        raise ValueError(
            f"数据只有 {len(arr)} 行，不足一个 epoch 所需的 {ts_per_epoch} 行"
        )
    usable = arr[:usable_epochs * ts_per_epoch]
    return usable.reshape(usable_epochs, ts_per_epoch).mean(axis=1)


def _beautify(ax, xlabel: str, ylabel: str) -> None:
    ax.set_xlabel(xlabel, fontweight="bold")
    ax.set_ylabel(ylabel, fontweight="bold")
    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_fontweight("bold")
    ax.grid(True, alpha=0.25)


def _add_legend(ax) -> None:
    ax.legend(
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


def _plot_epoch(
    run: RunConfig,
    metric: str,
    ylabel: str,
    out_png: str,
    nash_val: float,
    monopoly_val: float,
) -> None:
    fig, ax = plt.subplots(figsize=(5.8, 3.2), dpi=200)
    for i, agent_id in enumerate(AGENT_IDS):
        arr = _read_series(run, metric, agent_id)
        y = _to_epoch_mean(arr, EPOCHS, run.timesteps_per_epoch)
        x = np.arange(1, len(y) + 1)
        ax.plot(
            x,
            y,
            label=_agent_label(agent_id, run.agent_algorithms),
            linewidth=1.8,
            color=AGENT_COLORS[i % len(AGENT_COLORS)],
        )

    ax.axhline(nash_val, color=NASH_COLOR, linestyle="--", linewidth=2.0,
               label=f"Nash {ylabel}")
    ax.axhline(monopoly_val, color=MONO_COLOR, linestyle="-.", linewidth=2.0,
               label=f"Monopoly {ylabel}")
    _beautify(ax, xlabel="Epoch", ylabel=ylabel)
    _add_legend(ax)
    fig.tight_layout()
    fig.savefig(run.eval_dir / out_png, bbox_inches="tight")
    plt.close(fig)


def _plot_last_k(
    run: RunConfig,
    metric: str,
    ylabel: str,
    out_png: str,
    nash_val: float,
    monopoly_val: float,
    k: int = LAST_K,
) -> None:
    fig, ax = plt.subplots(figsize=(5.8, 3.2), dpi=200)
    for i, agent_id in enumerate(AGENT_IDS):
        arr = _read_series(run, metric, agent_id)
        y = arr[-k:]
        x = np.arange(1, len(y) + 1)
        ax.plot(
            x,
            y,
            label=_agent_label(agent_id, run.agent_algorithms),
            linewidth=1.8,
            color=AGENT_COLORS[i % len(AGENT_COLORS)],
        )

    ax.axhline(nash_val, color=NASH_COLOR, linestyle="--", linewidth=2.0,
               label=f"Nash {ylabel}")
    ax.axhline(monopoly_val, color=MONO_COLOR, linestyle="-.", linewidth=2.0,
               label=f"Monopoly {ylabel}")
    _beautify(ax, xlabel=f"Last {k} timesteps", ylabel=ylabel)
    _add_legend(ax)
    fig.tight_layout()
    fig.savefig(run.eval_dir / out_png, bbox_inches="tight")
    plt.close(fig)


def plot_run(run: RunConfig) -> None:
    """为一个情形生成四张图片，保存到该情形的 evaluation 文件夹。"""
    benchmark = BENCHMARKS[run.environment]
    _plot_epoch(run, "actions", "Price", OUT_PRICE,
                benchmark["nash_price"], benchmark["monopoly_price"])
    _plot_epoch(run, "rewards", "Profit", OUT_REWARD,
                benchmark["nash_profit"], benchmark["monopoly_profit"])
    _plot_last_k(run, "actions", "Price", OUT_PRICE_LASTK,
                 benchmark["nash_price"], benchmark["monopoly_price"])
    _plot_last_k(run, "rewards", "Profit", OUT_REWARD_LASTK,
                 benchmark["nash_profit"], benchmark["monopoly_profit"])


def plot_all_runs(root_dir: str | os.PathLike = ROOT_FOLDER) -> None:
    root_dir = Path(root_dir)
    runs = discover_runs(root_dir)
    if not runs:
        raise RuntimeError(f"{root_dir} 下没有找到符合命名规则的情形目录")

    failures = []
    for run in runs:
        try:
            plot_run(run)
            print(
                f"[DONE] {run.case_name}: {run.algorithms[0]} vs "
                f"{run.algorithms[1]}, {run.environment}, seed={run.seed}, "
                f"timesteps={run.total_timesteps:,} -> {run.eval_dir}"
            )
        except Exception as exc:
            failures.append((run.case_name, exc))
            print(f"[ERROR] {run.case_name}: {exc}")

    if failures:
        details = "; ".join(f"{name}: {exc}" for name, exc in failures)
        raise RuntimeError(f"{len(failures)} 个情形绘图失败：{details}")

    print(f"[ALL DONE] 共完成 {len(runs)} 个情形、{len(runs) * 4} 张图片。")


if __name__ == "__main__":
    plot_all_runs()
