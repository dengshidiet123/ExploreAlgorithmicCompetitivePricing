#!/usr/bin/env python3
"""Plot TD/TP collusion-index boxplots from final evaluation rewards.

For each seed and agent, the final 1,000 values in
*_EVAL_rewards_agent[01].csv are averaged.  The mean profit is normalized as

    Delta = (mean_profit - Nash_profit) / (Monopoly_profit - Nash_profit).

Six scenario plots (TD/TP x cal/edge/sim) are saved in their own case folders.
All plots use one shared y-axis.  Per-seed and descriptive summary CSV files are
written below the common root folder.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DEFAULT_ROOT = Path(
    "logs"
)
LAST_K = 1_000
RUN_IDS = tuple(range(1, 51))
Y_TICK_STEP = 0.5

PAIR_CONFIG = {
    "TD": {
        "csv_prefix": "TQL_DQN",
        "algorithms": ("TQL", "DQN"),
    },
    "TP": {
        "csv_prefix": "TQL_PPO",
        "algorithms": ("TQL", "PPO"),
    },
}

ENV_ALIASES = {
    "cal": "calvano",
    "edge": "edgeworth",
    "sim": "simple",
}

# Profit benchmarks used to normalize the final evaluation reward.
PROFIT_BENCHMARKS = {
    "calvano": {"nash": 0.223, "monopoly": 0.337},
    "simple": {"nash": 0.0, "monopoly": 0.125},
    "edgeworth": {"nash": 0.0, "monopoly": 0.125},
}

PLOT_PNG = "boxplot_collusion_by_agent.png"
PLOT_TEX = "boxplot_collusion_by_agent.tex"
SEED_CSV = "collusion_index_by_seed.csv"
SUMMARY_CSV = "collusion_index_summary.csv"


@dataclass(frozen=True)
class CaseConfig:
    case_dir: Path
    pair_code: str
    env_code: str
    environment: str
    csv_prefix: str
    algorithms: tuple[str, str]


@dataclass(frozen=True)
class SeedResult:
    case_name: str
    environment: str
    pair_code: str
    seed: int
    agent: int
    algorithm: str
    mean_reward_last_k: float
    nash_profit: float
    monopoly_profit: float
    collusion_index: float
    source_file: Path


@dataclass(frozen=True)
class BoxStats:
    minimum: float
    q1: float
    median: float
    q3: float
    maximum: float
    low_whisker: float
    high_whisker: float
    outliers: tuple[float, ...]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute normalized collusion indices from the last 1,000 "
            "evaluation rewards and plot all six TD/TP scenarios."
        )
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_ROOT,
        help=f"Folder containing logs_1127_TD/TP_* (default: {DEFAULT_ROOT}).",
    )
    parser.add_argument("--expected-seeds", type=int, default=50)
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="Plot available seeds instead of failing when a case is incomplete.",
    )
    parser.add_argument("--last-k", type=int, default=LAST_K)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--y-min", type=float, default=None)
    parser.add_argument("--y-max", type=float, default=None)
    parser.add_argument("--y-tick-step", type=float, default=Y_TICK_STEP)
    parser.add_argument(
        "--show-fliers",
        action="store_true",
        help="Display Tukey outliers; hidden by default to match the paper.",
    )
    return parser.parse_args()


def discover_cases(root: Path) -> list[CaseConfig]:
    pattern = re.compile(r"logs_1127_(TD|TP)_(cal|edge|sim)", re.IGNORECASE)
    cases: list[CaseConfig] = []
    for case_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        match = pattern.fullmatch(case_dir.name)
        if not match:
            continue
        pair_code = match.group(1).upper()
        env_code = match.group(2).lower()
        pair_config = PAIR_CONFIG[pair_code]
        cases.append(CaseConfig(
            case_dir=case_dir,
            pair_code=pair_code,
            env_code=env_code,
            environment=ENV_ALIASES[env_code],
            csv_prefix=str(pair_config["csv_prefix"]),
            algorithms=pair_config["algorithms"],
        ))
    expected = {
        f"logs_1127_{pair}_{env}"
        for pair in PAIR_CONFIG
        for env in ENV_ALIASES
    }
    found = {case.case_dir.name for case in cases}
    missing = sorted(expected - found)
    if missing:
        raise ValueError("Missing scenario folders: " + ", ".join(missing))
    return cases


def find_reward_csv(case: CaseConfig, seed: int, agent: int) -> Path:
    run_dir = case.case_dir / f"{case.pair_code}_{case.env_code}_{seed}"
    if not run_dir.is_dir():
        raise FileNotFoundError(f"missing seed directory: {run_dir}")
    filename = f"{case.csv_prefix}_EVAL_rewards_agent{agent}.csv"
    matches = sorted(
        path
        for path in run_dir.rglob(filename)
        if path.parent.name == "evaluation"
    )
    if len(matches) != 1:
        raise FileNotFoundError(
            f"expected exactly one evaluation/{filename} in {run_dir}, "
            f"found {len(matches)}"
        )
    return matches[0]


def final_mean(path: Path, last_k: int) -> float:
    if last_k <= 0:
        raise ValueError("--last-k must be positive")
    values = pd.read_csv(path, header=None).iloc[:, 0].to_numpy(dtype=float)
    if len(values) < last_k:
        raise ValueError(
            f"{path}: requires at least {last_k:,} rows, found {len(values):,}"
        )
    tail = values[-last_k:]
    if not np.isfinite(tail).all():
        raise ValueError(f"{path}: final {last_k:,} rows contain non-finite values")
    return float(tail.mean())


def collect_results(
    cases: Sequence[CaseConfig],
    expected_seeds: int,
    allow_incomplete: bool,
    last_k: int,
) -> list[SeedResult]:
    run_ids = tuple(range(1, expected_seeds + 1))
    results: list[SeedResult] = []
    errors: list[str] = []
    for case in cases:
        benchmark = PROFIT_BENCHMARKS[case.environment]
        denominator = benchmark["monopoly"] - benchmark["nash"]
        if denominator <= 0:
            raise ValueError(f"invalid profit benchmarks for {case.environment}")
        for seed in run_ids:
            for agent, algorithm in enumerate(case.algorithms):
                try:
                    source = find_reward_csv(case, seed, agent)
                    mean_reward = final_mean(source, last_k)
                    delta = (mean_reward - benchmark["nash"]) / denominator
                    results.append(SeedResult(
                        case_name=case.case_dir.name,
                        environment=case.environment,
                        pair_code=case.pair_code,
                        seed=seed,
                        agent=agent,
                        algorithm=algorithm,
                        mean_reward_last_k=mean_reward,
                        nash_profit=benchmark["nash"],
                        monopoly_profit=benchmark["monopoly"],
                        collusion_index=delta,
                        source_file=source,
                    ))
                except Exception as exc:
                    errors.append(
                        f"{case.case_dir.name}/seed {seed}/agent {agent}: {exc}"
                    )
    if errors and not allow_incomplete:
        details = "\n".join(f"  - {message}" for message in errors)
        raise ValueError(
            "Some expected reward files could not be processed; no outputs "
            f"were written:\n{details}"
        )
    for message in errors:
        print("[WARN] " + message)
    if not results:
        raise ValueError("No collusion-index observations were collected")
    return results


def tukey_stats(values: Sequence[float]) -> BoxStats:
    array = np.sort(np.asarray(values, dtype=float))
    if array.size == 0:
        raise ValueError("cannot summarize an empty box")
    q1, median, q3 = np.percentile(array, [25, 50, 75], method="linear")
    iqr = q3 - q1
    inside = array[(array >= q1 - 1.5 * iqr) & (array <= q3 + 1.5 * iqr)]
    outliers = array[(array < inside[0]) | (array > inside[-1])]
    return BoxStats(
        minimum=float(array[0]),
        q1=float(q1),
        median=float(median),
        q3=float(q3),
        maximum=float(array[-1]),
        low_whisker=float(inside[0]),
        high_whisker=float(inside[-1]),
        outliers=tuple(float(value) for value in outliers),
    )


def determine_y_axis(
    results: Sequence[SeedResult],
    requested_min: float | None,
    requested_max: float | None,
    step: float,
) -> tuple[float, float, np.ndarray]:
    if not math.isfinite(step) or step <= 0:
        raise ValueError("--y-tick-step must be positive and finite")
    values = np.asarray([row.collusion_index for row in results], dtype=float)
    raw_min, raw_max = float(values.min()), float(values.max())
    if (requested_min is None) != (requested_max is None):
        raise ValueError("--y-min and --y-max must be supplied together")
    if requested_min is not None and requested_max is not None:
        if requested_min >= requested_max:
            raise ValueError("--y-min must be smaller than --y-max")
        if raw_min < requested_min or raw_max > requested_max:
            raise ValueError(
                f"requested y-axis clips data spanning [{raw_min}, {raw_max}]"
            )
        y_min, y_max = requested_min, requested_max
    else:
        span = max(raw_max - raw_min, step)
        margin = max(0.05 * span, 0.05)
        y_min = math.floor((raw_min - margin) / step) * step
        y_max = math.ceil((raw_max + margin) / step) * step
    count = int(round((y_max - y_min) / step))
    ticks = y_min + np.arange(count + 1) * step
    return y_min, y_max, ticks


def case_values(
    results: Sequence[SeedResult], case: CaseConfig
) -> list[np.ndarray]:
    boxes = []
    for agent in (0, 1):
        selected = sorted(
            (
                row for row in results
                if row.case_name == case.case_dir.name and row.agent == agent
            ),
            key=lambda row: row.seed,
        )
        if not selected:
            raise ValueError(f"no values for {case.case_dir.name}/agent {agent}")
        boxes.append(np.asarray([row.collusion_index for row in selected]))
    return boxes


def configure_matplotlib() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 10,
        "axes.labelsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 9,
    })


def plot_png(
    case: CaseConfig,
    boxes: list[np.ndarray],
    y_min: float,
    y_max: float,
    y_ticks: np.ndarray,
    dpi: int,
    show_fliers: bool,
) -> None:
    configure_matplotlib()
    fig, axis = plt.subplots(figsize=(4.6, 3.1))
    axis.boxplot(
        boxes,
        positions=(1, 2),
        widths=0.40,
        whis=1.5,
        patch_artist=True,
        showfliers=show_fliers,
        boxprops={"facecolor": "white", "edgecolor": "black", "linewidth": 0.9},
        whiskerprops={"color": "black", "linewidth": 0.9},
        capprops={"color": "black", "linewidth": 0.9},
        medianprops={"color": "red", "linewidth": 1.1},
        flierprops={
            "marker": "o", "markersize": 3, "markerfacecolor": "white",
            "markeredgecolor": "black", "markeredgewidth": 0.7,
        },
    )
    axis.set_xlim(0.5, 2.5)
    axis.set_ylim(y_min, y_max)
    axis.set_yticks(y_ticks)
    axis.set_xticks((1, 2), case.algorithms)
    axis.set_ylabel(r"$\Delta$")
    axis.grid(axis="y", color="0.72", linewidth=0.65)
    axis.set_axisbelow(True)
    axis.tick_params(direction="out", length=4, width=0.8)
    for spine in axis.spines.values():
        spine.set_linewidth(0.8)
        spine.set_color("black")
    fig.tight_layout(pad=0.7)
    fig.savefig(case.case_dir / PLOT_PNG, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fmt(value: float) -> str:
    return f"{value:.12g}"


def write_tikz(
    case: CaseConfig,
    boxes: list[np.ndarray],
    y_min: float,
    y_max: float,
    y_ticks: np.ndarray,
    show_fliers: bool,
) -> None:
    stats = [tukey_stats(values) for values in boxes]
    tick_text = ",".join(fmt(float(value)) for value in y_ticks)
    lines = [
        "% Generated by plot_td_tp_collusion_boxplots.py.",
        "% All six scenarios use the same y limits and ticks.",
        r"\begin{tikzpicture}[baseline=(current bounding box.north)]",
        r"\definecolor{darkgray176}{RGB}{176,176,176}",
        r"\scriptsize",
        r"\begin{axis}[",
        r"width=\linewidth,",
        r"height=0.65\linewidth,",
        r"tick align=outside,",
        r"tick pos=left,",
        r"x grid style={darkgray176},",
        r"xmin=0.5, xmax=2.5,",
        r"xtick style={color=black},",
        r"xtick={1,2},",
        f"xticklabels={{{case.algorithms[0]},{case.algorithms[1]}}},",
        r"y grid style={darkgray176},",
        r"ylabel={Collusion index \(\displaystyle \Delta\)},",
        r"ymajorgrids,",
        f"ymin={fmt(y_min)}, ymax={fmt(y_max)},",
        f"ytick={{{tick_text}}},",
        r"ytick style={color=black}",
        r"]",
    ]
    half_width, cap_half_width = 0.20, 0.10
    for position, box in enumerate(stats, start=1):
        x = float(position)
        lines.extend([
            f"% {case.case_dir.name}; {case.algorithms[position-1]}; n={len(boxes[position-1])}",
            r"\path [draw=black, semithick]",
            f"(axis cs:{fmt(x-half_width)},{fmt(box.q1)})",
            f"--(axis cs:{fmt(x+half_width)},{fmt(box.q1)})",
            f"--(axis cs:{fmt(x+half_width)},{fmt(box.q3)})",
            f"--(axis cs:{fmt(x-half_width)},{fmt(box.q3)})",
            f"--(axis cs:{fmt(x-half_width)},{fmt(box.q1)})",
            r"--cycle;",
            r"\addplot [semithick, black]",
            f"table {{%\n{fmt(x)} {fmt(box.q1)}\n{fmt(x)} {fmt(box.low_whisker)}\n}};",
            r"\addplot [semithick, black]",
            f"table {{%\n{fmt(x)} {fmt(box.q3)}\n{fmt(x)} {fmt(box.high_whisker)}\n}};",
            r"\addplot [semithick, black]",
            (
                f"table {{%\n{fmt(x-cap_half_width)} {fmt(box.low_whisker)}\n"
                f"{fmt(x+cap_half_width)} {fmt(box.low_whisker)}\n}};"
            ),
            r"\addplot [semithick, black]",
            (
                f"table {{%\n{fmt(x-cap_half_width)} {fmt(box.high_whisker)}\n"
                f"{fmt(x+cap_half_width)} {fmt(box.high_whisker)}\n}};"
            ),
            r"\addplot [thick, red]",
            (
                f"table {{%\n{fmt(x-half_width)} {fmt(box.median)}\n"
                f"{fmt(x+half_width)} {fmt(box.median)}\n}};"
            ),
        ])
        if show_fliers:
            for outlier in box.outliers:
                lines.append(
                    f"\\addplot[only marks,mark=o,mark size=1pt] coordinates "
                    f"{{({fmt(x)},{fmt(outlier)})}};"
                )
    lines.extend([r"\end{axis}", r"\end{tikzpicture}", ""])
    (case.case_dir / PLOT_TEX).write_text("\n".join(lines), encoding="utf-8")


def write_seed_csv(results: Sequence[SeedResult], output: Path, last_k: int) -> None:
    fields = [
        "case", "environment", "interaction", "seed", "agent", "algorithm",
        "last_k", "mean_reward_last_k", "nash_profit", "monopoly_profit",
        "collusion_index", "source_file",
    ]
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in sorted(results, key=lambda x: (x.case_name, x.seed, x.agent)):
            writer.writerow({
                "case": row.case_name,
                "environment": row.environment,
                "interaction": row.pair_code,
                "seed": row.seed,
                "agent": row.agent,
                "algorithm": row.algorithm,
                "last_k": last_k,
                "mean_reward_last_k": format(row.mean_reward_last_k, ".17g"),
                "nash_profit": format(row.nash_profit, ".17g"),
                "monopoly_profit": format(row.monopoly_profit, ".17g"),
                "collusion_index": format(row.collusion_index, ".17g"),
                "source_file": str(row.source_file),
            })


def write_summary_csv(
    results: Sequence[SeedResult],
    cases: Sequence[CaseConfig],
    output: Path,
    y_min: float,
    y_max: float,
) -> None:
    fields = [
        "case", "environment", "interaction", "agent", "algorithm", "n",
        "mean", "std", "minimum", "q1", "median", "q3", "maximum",
        "low_whisker", "high_whisker", "outlier_count", "shared_y_min",
        "shared_y_max",
    ]
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for case in cases:
            boxes = case_values(results, case)
            for agent, values in enumerate(boxes):
                box = tukey_stats(values)
                writer.writerow({
                    "case": case.case_dir.name,
                    "environment": case.environment,
                    "interaction": case.pair_code,
                    "agent": agent,
                    "algorithm": case.algorithms[agent],
                    "n": len(values),
                    "mean": format(float(values.mean()), ".17g"),
                    "std": format(float(values.std(ddof=1)), ".17g"),
                    "minimum": format(box.minimum, ".17g"),
                    "q1": format(box.q1, ".17g"),
                    "median": format(box.median, ".17g"),
                    "q3": format(box.q3, ".17g"),
                    "maximum": format(box.maximum, ".17g"),
                    "low_whisker": format(box.low_whisker, ".17g"),
                    "high_whisker": format(box.high_whisker, ".17g"),
                    "outlier_count": len(box.outliers),
                    "shared_y_min": y_min,
                    "shared_y_max": y_max,
                })


def main() -> None:
    args = parse_args()
    root = args.root.expanduser().resolve()
    if not root.is_dir():
        raise SystemExit(f"Root folder does not exist: {root}")
    if args.expected_seeds <= 0:
        raise SystemExit("--expected-seeds must be positive")

    cases = discover_cases(root)
    results = collect_results(
        cases,
        expected_seeds=args.expected_seeds,
        allow_incomplete=args.allow_incomplete,
        last_k=args.last_k,
    )
    y_min, y_max, y_ticks = determine_y_axis(
        results, args.y_min, args.y_max, args.y_tick_step
    )

    for case in cases:
        boxes = case_values(results, case)
        plot_png(
            case, boxes, y_min, y_max, y_ticks, args.dpi, args.show_fliers
        )
        write_tikz(
            case, boxes, y_min, y_max, y_ticks, args.show_fliers
        )
        print(
            f"[DONE] {case.case_dir.name}: {case.algorithms[0]} vs "
            f"{case.algorithms[1]}, n={[len(values) for values in boxes]}"
        )

    write_seed_csv(results, root / SEED_CSV, args.last_k)
    write_summary_csv(results, cases, root / SUMMARY_CSV, y_min, y_max)
    print(
        f"[ALL DONE] {len(cases)} PNG + {len(cases)} TikZ; "
        f"{len(results)} seed-agent rows; shared y-axis=[{y_min}, {y_max}]"
    )
    print(f"[CSV] {root / SEED_CSV}")
    print(f"[CSV] {root / SUMMARY_CSV}")


if __name__ == "__main__":
    main()
