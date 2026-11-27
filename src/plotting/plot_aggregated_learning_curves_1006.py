#!/usr/bin/env python3
"""Aggregate per-seed phase metrics and draw training/diagnostic curves.

The script recursively discovers ``phase_epoch_metrics.csv`` files, groups
runs by environment and matchup, averages each seed at each epoch first, and
then computes the cross-seed mean and 95% confidence interval.  It creates a
price figure and a profit figure for each scenario.  In both figures, training
and deterministic diagnostic rollout are displayed as side-by-side panels.
"""

from __future__ import annotations

import argparse
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Change this once if your command_files directory is elsewhere.  No positional
# terminal argument is required.
DEFAULT_INPUT_ROOT = Path("logs")

PHASE_FILE = "phase_epoch_metrics.csv"
TEST_FILE = "test_metrics.csv"
PHASES = ("training", "diagnostic")
AGENT_COLORS = {0: "#1f77b4", 1: "#ff7f0e"}

METRICS = {
    "price": {
        0: "mean_price_agent0",
        1: "mean_price_agent1",
    },
    "profit": {
        0: "mean_profit_agent0",
        1: "mean_profit_agent1",
    },
}

# Used only when a sibling test_metrics.csv does not contain finite benchmark
# values.  Per the experiment design, all non-Calvano environments use the
# same price/profit references.
DEFAULT_BENCHMARKS = {
    "calvano": {
        "nash_price": 1.4729266600306228,
        "monopoly_price": 1.924982520141732,
        "nash_profit": 0.22292666003062275,
        "monopoly_profit": 0.3374904595070102,
    },
    "other": {
        "nash_price": 0.0,
        "monopoly_price": 0.5,
        "nash_profit": 0.0,
        "monopoly_profit": 0.125,
    },
}

PAIR_PATTERNS = (
    ("MBR", "TQL"),
    ("MBR", "PPO"),
    ("MBR", "DQN"),
    ("TQL", "TQL"),
    ("TQL", "PPO"),
    ("TQL", "DQN"),
    ("PPO", "PPO"),
    ("PPO", "DQN"),
    ("DQN", "DQN"),
)

SHORT_PAIR_CODES = {
    "mt": ("MBR", "TQL"),
    "mp": ("MBR", "PPO"),
    "md": ("MBR", "DQN"),
    "tt": ("TQL", "TQL"),
    "tp": ("TQL", "PPO"),
    "td": ("TQL", "DQN"),
    "pp": ("PPO", "PPO"),
    "pd": ("PPO", "DQN"),
    "dd": ("DQN", "DQN"),
}


@dataclass(frozen=True)
class Benchmark:
    nash_price: float
    monopoly_price: float
    nash_profit: float
    monopoly_profit: float

    def value(self, metric: str, kind: str) -> float:
        return float(getattr(self, f"{kind}_{metric}"))


@dataclass
class Run:
    path: Path
    seed: int
    environment: str
    agent0_algorithm: str
    agent1_algorithm: str
    benchmark: Benchmark
    frame: pd.DataFrame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Aggregate phase_epoch_metrics.csv across seeds and draw separate "
            "training/diagnostic price and profit panels."
        )
    )
    parser.add_argument(
        "--input_root",
        type=Path,
        default=DEFAULT_INPUT_ROOT,
        help=f"Root searched recursively (default: {DEFAULT_INPUT_ROOT}).",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=None,
        help="Output directory (default: INPUT_ROOT/aggregated_learning_curves).",
    )
    parser.add_argument(
        "--expected_seeds",
        type=int,
        default=50,
        help="Expected independent seeds per scenario; mismatches produce a warning.",
    )
    parser.add_argument(
        "--strict_seed_count",
        action="store_true",
        help="Fail rather than warn when a scenario does not have expected_seeds.",
    )
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def finite_number(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def infer_environment(path: Path, test_frame: pd.DataFrame | None) -> str:
    if test_frame is not None and "env_type" in test_frame.columns:
        values = {
            str(value).strip().lower()
            for value in test_frame["env_type"].dropna()
            if str(value).strip()
        }
        if len(values) == 1:
            return next(iter(values))
        if len(values) > 1:
            raise ValueError(f"multiple env_type values: {sorted(values)}")

    text = str(path).lower()
    matches = [name for name in ("calvano", "edgeworth", "simple", "linear") if name in text]
    if len(matches) == 1:
        return matches[0]
    raise ValueError("could not infer one environment from test_metrics.csv or path")


def infer_algorithms(path: Path) -> tuple[str, str]:
    normalized = re.sub(r"[^A-Z0-9]+", "_", str(path).upper()).strip("_")
    for agent0, agent1 in PAIR_PATTERNS:
        if f"{agent0}_{agent1}" in normalized:
            return agent0, agent1

    # Short wrapper folders used by the boxplot/result layout, e.g. pd_cal_17.
    for part in reversed(path.parts):
        match = re.match(r"^(mt|mp|md|tt|tp|td|pp|pd|dd)(?:[_-]|$)", part.lower())
        if match:
            return SHORT_PAIR_CODES[match.group(1)]

    # Older homogeneous folders can be named calvano_DQN_17 or calvano_PPO_4.
    present = [name for name in ("MBR", "TQL", "PPO", "DQN") if name in normalized.split("_")]
    if len(present) == 1 and present[0] in {"TQL", "PPO", "DQN"}:
        return present[0], present[0]
    raise ValueError("could not infer the agent0/agent1 algorithms from the path")


def read_test_metrics(path: Path) -> pd.DataFrame | None:
    test_path = path.with_name(TEST_FILE)
    if not test_path.is_file():
        return None
    return pd.read_csv(test_path)


def first_finite(frame: pd.DataFrame | None, column: str) -> float | None:
    if frame is None or column not in frame.columns:
        return None
    for value in frame[column]:
        number = finite_number(value)
        if number is not None:
            return number
    return None


def get_benchmark(environment: str, test_frame: pd.DataFrame | None) -> Benchmark:
    fallback = DEFAULT_BENCHMARKS["calvano" if environment == "calvano" else "other"]
    values = {}
    for name in ("nash_price", "monopoly_price", "nash_profit", "monopoly_profit"):
        values[name] = first_finite(test_frame, name)
        if values[name] is None:
            values[name] = fallback[name]
    return Benchmark(**values)


def load_run(path: Path) -> Run:
    frame = pd.read_csv(path)
    required = {
        "seed",
        "phase",
        "epoch",
        "mean_price_agent0",
        "mean_price_agent1",
        "mean_profit_agent0",
        "mean_profit_agent1",
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"missing columns: {', '.join(missing)}")

    frame["phase"] = frame["phase"].astype(str).str.strip().str.lower()
    frame = frame[frame["phase"].isin(PHASES)].copy()
    if frame.empty:
        raise ValueError("no training or diagnostic rows")

    frame["seed"] = pd.to_numeric(frame["seed"], errors="coerce")
    seeds = frame["seed"].dropna().astype(int).unique()
    if len(seeds) != 1:
        raise ValueError(f"expected one seed, found {seeds.tolist()}")
    seed = int(seeds[0])

    frame["epoch"] = pd.to_numeric(frame["epoch"], errors="coerce")
    for columns in METRICS.values():
        for column in columns.values():
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["epoch"])
    frame["epoch"] = frame["epoch"].astype(int)

    test_frame = read_test_metrics(path)
    environment = infer_environment(path, test_frame)
    agent0, agent1 = infer_algorithms(path)
    benchmark = get_benchmark(environment, test_frame)

    keep = ["seed", "phase", "epoch"] + [
        column for columns in METRICS.values() for column in columns.values()
    ]
    return Run(
        path=path,
        seed=seed,
        environment=environment,
        agent0_algorithm=agent0,
        agent1_algorithm=agent1,
        benchmark=benchmark,
        frame=frame[keep],
    )


def benchmarks_are_equal(left: Benchmark, right: Benchmark) -> bool:
    return all(
        math.isclose(getattr(left, field), getattr(right, field), rel_tol=1e-10, abs_tol=1e-12)
        for field in left.__dataclass_fields__
    )


def aggregate_runs(runs: list[Run]) -> pd.DataFrame:
    # A seed is one independent statistical unit.  If its phase CSV happens to
    # contain more than one row for an epoch, average within seed first so that
    # it cannot receive extra weight in the cross-seed CI.
    combined = pd.concat([run.frame for run in runs], ignore_index=True)
    value_columns = [column for columns in METRICS.values() for column in columns.values()]
    within_seed = (
        combined.groupby(["seed", "phase", "epoch"], as_index=False, sort=True)[value_columns]
        .mean()
    )

    output_rows: list[dict[str, object]] = []
    agent_algorithms = {0: runs[0].agent0_algorithm, 1: runs[0].agent1_algorithm}
    for metric, agent_columns in METRICS.items():
        for agent, column in agent_columns.items():
            for (phase, epoch), values in within_seed.groupby(["phase", "epoch"])[column]:
                values = values.dropna().astype(float)
                count = int(values.size)
                if count == 0:
                    continue
                mean = float(values.mean())
                std = float(values.std(ddof=1)) if count > 1 else 0.0
                sem = std / math.sqrt(count)
                half_width = 1.96 * sem
                output_rows.append(
                    {
                        "phase": phase,
                        "epoch": int(epoch),
                        "metric": metric,
                        "agent": agent,
                        "algorithm": agent_algorithms[agent],
                        "n_seeds": count,
                        "mean": mean,
                        "std": std,
                        "sem": sem,
                        "ci95_low": mean - half_width,
                        "ci95_high": mean + half_width,
                    }
                )
    return pd.DataFrame(output_rows).sort_values(
        ["metric", "phase", "agent", "epoch"], ignore_index=True
    )


def padded_limits(values: Iterable[float]) -> tuple[float, float]:
    finite = np.asarray([value for value in values if math.isfinite(float(value))], dtype=float)
    low, high = float(finite.min()), float(finite.max())
    span = high - low
    padding = max(0.05 * span, 1e-4)
    return low - padding, high + padding


def plot_metric(
    aggregated: pd.DataFrame,
    metric: str,
    benchmark: Benchmark,
    algorithms: tuple[str, str],
    environment: str,
    output_path: Path,
    dpi: int,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.2), sharey=True)
    ylabel = "Price" if metric == "price" else "Profit"
    all_y: list[float] = [
        benchmark.value(metric, "nash"),
        benchmark.value(metric, "monopoly"),
    ]

    for ax, phase in zip(axes, PHASES):
        phase_data = aggregated[
            (aggregated["metric"] == metric) & (aggregated["phase"] == phase)
        ]
        for agent in (0, 1):
            data = phase_data[phase_data["agent"] == agent].sort_values("epoch")
            if data.empty:
                continue
            x = data["epoch"].to_numpy(dtype=float)
            mean = data["mean"].to_numpy(dtype=float)
            low = data["ci95_low"].to_numpy(dtype=float)
            high = data["ci95_high"].to_numpy(dtype=float)
            color = AGENT_COLORS[agent]
            ax.plot(
                x,
                mean,
                color=color,
                linewidth=1.8,
                label=f"Agent {agent} ({algorithms[agent]})",
            )
            ax.fill_between(x, low, high, color=color, alpha=0.20, linewidth=0)
            all_y.extend(low[np.isfinite(low)].tolist())
            all_y.extend(high[np.isfinite(high)].tolist())

        ax.axhline(
            benchmark.value(metric, "nash"),
            color="#d62728",
            linestyle="--",
            linewidth=1.7,
            label=f"Nash {ylabel}",
        )
        ax.axhline(
            benchmark.value(metric, "monopoly"),
            color="black",
            linestyle="-.",
            linewidth=1.7,
            label=f"Monopoly {ylabel}",
        )
        ax.set_title("Training" if phase == "training" else "Diagnostic rollout", fontweight="bold")
        ax.set_xlabel("Epoch", fontweight="bold")
        ax.grid(True, alpha=0.22, linewidth=0.7)
        ax.legend(loc="upper right", fontsize=8, frameon=True)

    axes[0].set_ylabel(ylabel, fontweight="bold")
    axes[0].set_ylim(*padded_limits(all_y))
    fig.suptitle(
        f"{environment.capitalize()}: {algorithms[0]} vs {algorithms[1]} — {ylabel} dynamics",
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def safe_scenario_name(environment: str, algorithms: tuple[str, str]) -> str:
    return f"{environment}_{algorithms[0]}_vs_{algorithms[1]}".lower()


def main() -> None:
    args = parse_args()
    input_root = args.input_root.expanduser().resolve()
    if not input_root.is_dir():
        raise SystemExit(f"Input root does not exist or is not a directory: {input_root}")
    output_root = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else input_root / "aggregated_learning_curves"
    )

    paths = sorted(input_root.rglob(PHASE_FILE))
    if not paths:
        raise SystemExit(f"No {PHASE_FILE} files found under: {input_root}")

    groups: dict[tuple[str, str, str], list[Run]] = {}
    failures: list[tuple[Path, str]] = []
    for path in paths:
        # Never re-read an aggregate output accidentally placed under input_root.
        if output_root in path.parents:
            continue
        try:
            run = load_run(path)
            key = (run.environment, run.agent0_algorithm, run.agent1_algorithm)
            groups.setdefault(key, []).append(run)
        except Exception as exc:
            failures.append((path, str(exc)))

    if failures:
        print("[WARN] Files skipped because their schema or path could not be interpreted:")
        for path, reason in failures:
            print(f"  - {path}: {reason}")
    if not groups:
        raise SystemExit("No usable training/diagnostic phase files were found.")

    output_root.mkdir(parents=True, exist_ok=True)
    for (environment, agent0, agent1), runs in sorted(groups.items()):
        unique_seeds = sorted({run.seed for run in runs})
        if len(unique_seeds) != len(runs):
            print(
                f"[WARN] {environment} {agent0} vs {agent1}: duplicate seed IDs were found; "
                "rows with the same seed/phase/epoch will be averaged before aggregation."
            )
        if len(unique_seeds) != args.expected_seeds:
            message = (
                f"{environment} {agent0} vs {agent1}: expected {args.expected_seeds} seeds, "
                f"found {len(unique_seeds)} ({unique_seeds[:5]}{'...' if len(unique_seeds) > 5 else ''})"
            )
            if args.strict_seed_count:
                raise SystemExit("[ERROR] " + message)
            print("[WARN] " + message)

        reference = runs[0].benchmark
        inconsistent = [run.path for run in runs[1:] if not benchmarks_are_equal(reference, run.benchmark)]
        if inconsistent:
            raise SystemExit(
                f"Inconsistent benchmark values in {environment} {agent0} vs {agent1}; "
                f"first conflicting file: {inconsistent[0]}"
            )

        aggregated = aggregate_runs(runs)
        scenario_dir = output_root / safe_scenario_name(environment, (agent0, agent1))
        scenario_dir.mkdir(parents=True, exist_ok=True)

        aggregated.insert(0, "environment", environment)
        aggregated.insert(1, "agent0_algorithm", agent0)
        aggregated.insert(2, "agent1_algorithm", agent1)
        aggregated["nash_price"] = reference.nash_price
        aggregated["monopoly_price"] = reference.monopoly_price
        aggregated["nash_profit"] = reference.nash_profit
        aggregated["monopoly_profit"] = reference.monopoly_profit
        aggregated.to_csv(scenario_dir / "aggregated_learning_curve.csv", index=False)

        plot_metric(
            aggregated,
            "price",
            reference,
            (agent0, agent1),
            environment,
            scenario_dir / "price_dynamics_training_vs_diagnostic.png",
            args.dpi,
        )
        plot_metric(
            aggregated,
            "profit",
            reference,
            (agent0, agent1),
            environment,
            scenario_dir / "profit_dynamics_training_vs_diagnostic.png",
            args.dpi,
        )
        print(
            f"[DONE] {environment} {agent0} vs {agent1}: "
            f"{len(unique_seeds)} seeds -> {scenario_dir}"
        )


if __name__ == "__main__":
    main()
