#!/usr/bin/env python3
"""Plot PPO-vs-DQN RPDI and collusion-index boxplots for three environments.

For every seed and agent, this script averages the final 1,000 FAIR actions and
rewards, then computes

    RPDI  = (mean_price  - Nash_price)  / (Monopoly_price  - Nash_price)
    Delta = (mean_profit - Nash_profit) / (Monopoly_profit - Nash_profit).

Each logs_1127_PD_{cal,edge,sim} folder receives PNG and input-ready TikZ files
for both metrics.  RPDI has one common y-axis across all environments, and
Delta has a separate common y-axis across all environments.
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
ALGORITHMS = ("PPO", "DQN")  # Agent 0, Agent 1
CSV_PREFIX = "PPOvDQN"

ENV_ALIASES = {
    "cal": "calvano",
    "edge": "edgeworth",
    "sim": "simple",
}

BENCHMARKS = {
    "calvano": {
        "nash_price": 1.4729266600306228,
        "monopoly_price": 1.924982520141732,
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

METRICS = {
    "rpdi": {
        "source_metric": "actions",
        "mean_field": "mean_price_last_k",
        "value_field": "rpdi",
        "ylabel_png": "RPDI",
        "ylabel_tex": "RPDI",
        "png": "boxplot_rpdi_by_agent.png",
        "tex": "boxplot_rpdi_by_agent.tex",
        "tikz_height": "0.655\\linewidth",
    },
    "delta": {
        "source_metric": "rewards",
        "mean_field": "mean_profit_last_k",
        "value_field": "collusion_index",
        "ylabel_png": r"$\Delta$",
        "ylabel_tex": r"\(\displaystyle \Delta\)",
        "png": "boxplot_collusion_by_agent.png",
        "tex": "boxplot_collusion_by_agent.tex",
        "tikz_height": "0.65\\linewidth",
    },
}

SEED_CSV = "pd_rpdi_collusion_by_seed.csv"
SUMMARY_CSV = "pd_rpdi_collusion_summary.csv"


@dataclass(frozen=True)
class CaseConfig:
    case_dir: Path
    env_code: str
    environment: str


@dataclass(frozen=True)
class SeedResult:
    case_name: str
    environment: str
    seed: int
    agent: int
    algorithm: str
    mean_price_last_k: float
    rpdi: float
    mean_profit_last_k: float
    collusion_index: float
    action_file: Path
    reward_file: Path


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
            "Compute PPO-vs-DQN RPDI from FAIR actions and Delta from FAIR "
            "rewards, then draw all three environment boxplots."
        )
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--expected-seeds", type=int, default=50)
    parser.add_argument("--last-k", type=int, default=LAST_K)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--show-fliers", action="store_true")
    parser.add_argument("--rpdi-y-min", type=float, default=None)
    parser.add_argument("--rpdi-y-max", type=float, default=None)
    parser.add_argument("--rpdi-y-tick-step", type=float, default=0.1)
    parser.add_argument("--delta-y-min", type=float, default=None)
    parser.add_argument("--delta-y-max", type=float, default=None)
    parser.add_argument("--delta-y-tick-step", type=float, default=0.5)
    return parser.parse_args()


def discover_cases(root: Path) -> list[CaseConfig]:
    pattern = re.compile(r"logs_1127_PD_(cal|edge|sim)", re.IGNORECASE)
    cases: list[CaseConfig] = []
    for case_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        match = pattern.fullmatch(case_dir.name)
        if match:
            env_code = match.group(1).lower()
            cases.append(CaseConfig(case_dir, env_code, ENV_ALIASES[env_code]))
    expected = {f"logs_1127_PD_{env}" for env in ENV_ALIASES}
    missing = sorted(expected - {case.case_dir.name for case in cases})
    if missing:
        raise ValueError("Missing scenario folders: " + ", ".join(missing))
    return cases


def find_fair_csv(
    case: CaseConfig, seed: int, source_metric: str, agent: int
) -> Path:
    run_dir = case.case_dir / f"PD_{case.env_code}_{seed}"
    if not run_dir.is_dir():
        raise FileNotFoundError(f"missing seed directory: {run_dir}")
    filename = f"{CSV_PREFIX}_FAIR_{source_metric}_agent{agent}.csv"
    matches = sorted(
        path
        for path in run_dir.rglob(filename)
        if path.parent.name == "fair_eval"
    )
    if len(matches) != 1:
        raise FileNotFoundError(
            f"expected exactly one fair_eval/{filename} in {run_dir}, "
            f"found {len(matches)}"
        )
    return matches[0]


def final_mean(path: Path, last_k: int) -> float:
    if last_k <= 0:
        raise ValueError("--last-k must be positive")
    values = pd.read_csv(path, header=None).iloc[:, 0].to_numpy(dtype=float)
    if len(values) < last_k:
        raise ValueError(
            f"{path}: expected at least {last_k:,} rows, found {len(values):,}"
        )
    tail = values[-last_k:]
    if not np.isfinite(tail).all():
        raise ValueError(f"{path}: final {last_k:,} values are not all finite")
    return float(tail.mean())


def collect_results(
    cases: Sequence[CaseConfig],
    expected_seeds: int,
    last_k: int,
    allow_incomplete: bool,
) -> list[SeedResult]:
    results: list[SeedResult] = []
    errors: list[str] = []
    for case in cases:
        benchmark = BENCHMARKS[case.environment]
        price_denominator = benchmark["monopoly_price"] - benchmark["nash_price"]
        profit_denominator = benchmark["monopoly_profit"] - benchmark["nash_profit"]
        if price_denominator <= 0 or profit_denominator <= 0:
            raise ValueError(f"invalid benchmarks for {case.environment}")
        for seed in range(1, expected_seeds + 1):
            for agent, algorithm in enumerate(ALGORITHMS):
                try:
                    action_file = find_fair_csv(case, seed, "actions", agent)
                    reward_file = find_fair_csv(case, seed, "rewards", agent)
                    mean_price = final_mean(action_file, last_k)
                    mean_profit = final_mean(reward_file, last_k)
                    results.append(SeedResult(
                        case_name=case.case_dir.name,
                        environment=case.environment,
                        seed=seed,
                        agent=agent,
                        algorithm=algorithm,
                        mean_price_last_k=mean_price,
                        rpdi=(mean_price - benchmark["nash_price"]) / price_denominator,
                        mean_profit_last_k=mean_profit,
                        collusion_index=(mean_profit - benchmark["nash_profit"]) / profit_denominator,
                        action_file=action_file,
                        reward_file=reward_file,
                    ))
                except Exception as exc:
                    errors.append(
                        f"{case.case_dir.name}/seed {seed}/agent {agent}: {exc}"
                    )
    if errors and not allow_incomplete:
        detail = "\n".join(f"  - {message}" for message in errors)
        raise ValueError(
            "Some expected FAIR files could not be processed; no outputs were "
            f"written:\n{detail}"
        )
    for message in errors:
        print("[WARN] " + message)
    if not results:
        raise ValueError("No seed-agent results were collected")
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
        minimum=float(array[0]), q1=float(q1), median=float(median), q3=float(q3),
        maximum=float(array[-1]), low_whisker=float(inside[0]),
        high_whisker=float(inside[-1]),
        outliers=tuple(float(value) for value in outliers),
    )


def metric_boxes(
    results: Sequence[SeedResult], case: CaseConfig, value_field: str
) -> list[np.ndarray]:
    boxes: list[np.ndarray] = []
    for agent in (0, 1):
        rows = sorted(
            (
                row for row in results
                if row.case_name == case.case_dir.name and row.agent == agent
            ),
            key=lambda row: row.seed,
        )
        if not rows:
            raise ValueError(f"no values for {case.case_dir.name}/agent {agent}")
        boxes.append(np.asarray([getattr(row, value_field) for row in rows]))
    return boxes


def determine_y_axis(
    boxes: Sequence[np.ndarray],
    requested_min: float | None,
    requested_max: float | None,
    step: float,
    show_fliers: bool,
) -> tuple[float, float, np.ndarray]:
    if not math.isfinite(step) or step <= 0:
        raise ValueError("y tick step must be positive and finite")
    if show_fliers:
        visible_min = min(float(values.min()) for values in boxes)
        visible_max = max(float(values.max()) for values in boxes)
    else:
        stats = [tukey_stats(values) for values in boxes]
        visible_min = min(box.low_whisker for box in stats)
        visible_max = max(box.high_whisker for box in stats)
    if (requested_min is None) != (requested_max is None):
        raise ValueError("both y min and y max must be supplied together")
    if requested_min is not None and requested_max is not None:
        if requested_min >= requested_max:
            raise ValueError("y min must be smaller than y max")
        if visible_min < requested_min or visible_max > requested_max:
            raise ValueError(
                f"requested y-axis clips visible range [{visible_min}, {visible_max}]"
            )
        y_min, y_max = requested_min, requested_max
    else:
        span = max(visible_max - visible_min, step)
        margin = max(0.05 * span, 0.05 * step)
        y_min = math.floor((visible_min - margin) / step) * step
        y_max = math.ceil((visible_max + margin) / step) * step
    tick_count = int(round((y_max - y_min) / step))
    ticks = y_min + np.arange(tick_count + 1) * step
    return y_min, y_max, ticks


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
    metric_config: dict[str, str],
    y_min: float,
    y_max: float,
    y_ticks: np.ndarray,
    dpi: int,
    show_fliers: bool,
) -> None:
    configure_matplotlib()
    fig, axis = plt.subplots(figsize=(4.6, 3.1))
    axis.boxplot(
        boxes, positions=(1, 2), widths=0.40, whis=1.5,
        patch_artist=True, showfliers=show_fliers,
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
    axis.set_xticks((1, 2), ALGORITHMS)
    axis.set_ylabel(metric_config["ylabel_png"])
    axis.grid(axis="y", color="0.72", linewidth=0.65)
    axis.set_axisbelow(True)
    axis.tick_params(direction="out", length=4, width=0.8)
    for spine in axis.spines.values():
        spine.set_linewidth(0.8)
        spine.set_color("black")
    fig.tight_layout(pad=0.7)
    fig.savefig(
        case.case_dir / metric_config["png"], dpi=dpi,
        bbox_inches="tight", facecolor="white",
    )
    plt.close(fig)


def fmt(value: float) -> str:
    return f"{value:.12g}"


def write_tikz(
    case: CaseConfig,
    boxes: list[np.ndarray],
    metric_config: dict[str, str],
    y_min: float,
    y_max: float,
    y_ticks: np.ndarray,
    show_fliers: bool,
) -> None:
    stats = [tukey_stats(values) for values in boxes]
    tick_text = ",".join(fmt(float(value)) for value in y_ticks)
    lines = [
        "% Generated by plot_pd_rpdi_collusion_boxplots_1007.py.",
        "% This metric uses one shared y-axis across all three environments.",
        r"\begin{tikzpicture}[baseline=(current bounding box.north)]",
        r"\definecolor{darkgray176}{RGB}{176,176,176}",
        r"\scriptsize",
        r"\begin{axis}[",
        r"width=\linewidth,",
        f"height={metric_config['tikz_height']},",
        r"tick align=outside,",
        r"tick pos=left,",
        r"x grid style={darkgray176},",
        r"xmin=0.5, xmax=2.5,",
        r"xtick style={color=black},",
        r"xtick={1,2},",
        r"xticklabels={PPO,DQN},",
        r"y grid style={darkgray176},",
        f"ylabel={{{metric_config['ylabel_tex']}}},",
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
            f"% {case.case_dir.name}; {ALGORITHMS[position-1]}; n={len(boxes[position-1])}",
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
            f"table {{%\n{fmt(x-cap_half_width)} {fmt(box.low_whisker)}\n{fmt(x+cap_half_width)} {fmt(box.low_whisker)}\n}};",
            r"\addplot [semithick, black]",
            f"table {{%\n{fmt(x-cap_half_width)} {fmt(box.high_whisker)}\n{fmt(x+cap_half_width)} {fmt(box.high_whisker)}\n}};",
            r"\addplot [thick, red]",
            f"table {{%\n{fmt(x-half_width)} {fmt(box.median)}\n{fmt(x+half_width)} {fmt(box.median)}\n}};",
        ])
        if show_fliers:
            for outlier in box.outliers:
                lines.append(
                    f"\\addplot[only marks,mark=o,mark size=1pt] coordinates "
                    f"{{({fmt(x)},{fmt(outlier)})}};"
                )
    lines.extend([r"\end{axis}", r"\end{tikzpicture}", ""])
    (case.case_dir / metric_config["tex"]).write_text(
        "\n".join(lines), encoding="utf-8"
    )


def write_seed_csv(results: Sequence[SeedResult], output: Path, last_k: int) -> None:
    fields = [
        "case", "environment", "seed", "agent", "algorithm", "last_k",
        "mean_price_last_k", "rpdi", "mean_profit_last_k", "collusion_index",
        "action_file", "reward_file",
    ]
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in sorted(results, key=lambda x: (x.case_name, x.seed, x.agent)):
            writer.writerow({
                "case": row.case_name,
                "environment": row.environment,
                "seed": row.seed,
                "agent": row.agent,
                "algorithm": row.algorithm,
                "last_k": last_k,
                "mean_price_last_k": format(row.mean_price_last_k, ".17g"),
                "rpdi": format(row.rpdi, ".17g"),
                "mean_profit_last_k": format(row.mean_profit_last_k, ".17g"),
                "collusion_index": format(row.collusion_index, ".17g"),
                "action_file": str(row.action_file),
                "reward_file": str(row.reward_file),
            })


def write_summary_csv(
    results: Sequence[SeedResult],
    cases: Sequence[CaseConfig],
    axes: dict[str, tuple[float, float, np.ndarray]],
    output: Path,
) -> None:
    fields = [
        "case", "environment", "metric", "agent", "algorithm", "n", "mean",
        "std", "minimum", "q1", "median", "q3", "maximum", "low_whisker",
        "high_whisker", "outlier_count", "shared_y_min", "shared_y_max",
    ]
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for case in cases:
            for metric_name, config in METRICS.items():
                boxes = metric_boxes(results, case, config["value_field"])
                y_min, y_max, _ = axes[metric_name]
                for agent, values in enumerate(boxes):
                    box = tukey_stats(values)
                    writer.writerow({
                        "case": case.case_dir.name,
                        "environment": case.environment,
                        "metric": metric_name,
                        "agent": agent,
                        "algorithm": ALGORITHMS[agent],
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
        cases, args.expected_seeds, args.last_k, args.allow_incomplete
    )

    all_boxes = {
        metric_name: [
            box
            for case in cases
            for box in metric_boxes(results, case, config["value_field"])
        ]
        for metric_name, config in METRICS.items()
    }
    axes = {
        "rpdi": determine_y_axis(
            all_boxes["rpdi"], args.rpdi_y_min, args.rpdi_y_max,
            args.rpdi_y_tick_step, args.show_fliers,
        ),
        "delta": determine_y_axis(
            all_boxes["delta"], args.delta_y_min, args.delta_y_max,
            args.delta_y_tick_step, args.show_fliers,
        ),
    }

    for case in cases:
        for metric_name, config in METRICS.items():
            boxes = metric_boxes(results, case, config["value_field"])
            y_min, y_max, y_ticks = axes[metric_name]
            plot_png(
                case, boxes, config, y_min, y_max, y_ticks,
                args.dpi, args.show_fliers,
            )
            write_tikz(
                case, boxes, config, y_min, y_max, y_ticks, args.show_fliers
            )
        print(
            f"[DONE] {case.case_dir.name}: RPDI + Delta, "
            f"PPO/DQN n={[len(box) for box in metric_boxes(results, case, 'rpdi')]}"
        )

    write_seed_csv(results, root / SEED_CSV, args.last_k)
    write_summary_csv(results, cases, axes, root / SUMMARY_CSV)
    print(
        f"[ALL DONE] {len(cases) * len(METRICS)} PNG + "
        f"{len(cases) * len(METRICS)} TikZ; rows={len(results)}"
    )
    print(f"[AXIS] RPDI={axes['rpdi'][:2]}, Delta={axes['delta'][:2]}")
    print(f"[CSV] {root / SEED_CSV}")
    print(f"[CSV] {root / SUMMARY_CSV}")


if __name__ == "__main__":
    main()
