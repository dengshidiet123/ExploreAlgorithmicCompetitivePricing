#!/usr/bin/env python3
"""Draw homogeneous-agent evaluation boxplots from summary CSV files.

The current result layout stores one summary CSV per matchup/environment in a
flat directory, for example ``T_cal_test_metrics_summary.csv`` and
``PD_edge_test_metrics_summary.csv``.  The script reads those files directly,
groups their seed rows by environment and matchup, and writes RPDI and
collusion-index figures for TQL--TQL, DQN--DQN and PPO--PPO in the Calvano,
Simple and Edgeworth environments.  Every figure is written as both PNG and
an input-ready TikZ fragment.  The older nested ``test_metrics.csv`` layout
remains supported as a fallback.

For each homogeneous matchup, both agents and all seeds are pooled into one
box, matching the paper figures supplied with this script.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


DEFAULT_INPUT_ROOT = Path(
    "results/main"
)

ALGORITHM_NAMES = {"m": "MBR", "t": "TQL", "p": "PPO", "d": "DQN"}
PRIORITY = {"m": 0, "t": 1, "p": 2, "d": 3}
METRIC_FILENAMES = {"test_metrics.csv", "test_metric.csv"}
SUMMARY_FILE_PATTERN = re.compile(
    r"^(?P<pair>[mtpd]{1,2})_"
    r"(?P<environment>cal|calvano|edge|edgeworth|sim|simple|lin|linear)_"
    r"test_metrics_summary(?:\s*\(\d+\))?\.csv$",
    re.I,
)
PAIR_PATTERN = re.compile(r"(?:^|[^a-z])([mtpd]{2})(?=[_-]|$)", re.I)
LONG_PAIR_NAMES = {
    "MBR_MBR": "mm",
    "MBR_TQL": "mt",
    "MBR_PPO": "mp",
    "MBR_DQN": "md",
    "TQL_TQL": "tt",
    "TQL_PPO": "tp",
    "TQL_DQN": "td",
    "PPO_PPO": "pp",
    "PPO_DQN": "pd",
    "DQN_DQN": "dd",
}
ENVIRONMENT_ORDER = {"calvano": 0, "edgeworth": 1, "simple": 2, "linear": 3}
PAPER_ENVIRONMENTS = ("calvano", "simple", "edgeworth")
# Preserve the order used by the existing paper figure.
PAPER_ALGORITHM_ORDER = ("TQL", "DQN", "PPO")


@dataclass(frozen=True)
class Observation:
    environment: str
    pair: str
    seed: int
    path: Path
    collusion0: float
    collusion1: float
    rpdi0: float
    rpdi1: float


@dataclass(frozen=True)
class BoxSeries:
    environment: str
    pair: str
    agent: int | None
    label: str
    values: np.ndarray
    position: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Draw homogeneous TQL, DQN and PPO RPDI/collusion boxplots for "
            "Calvano, Simple and Edgeworth as PNG and TikZ."
        )
    )
    parser.add_argument(
        "--input_root",
        type=Path,
        default=DEFAULT_INPUT_ROOT,
        help=f"Complete results root (default: {DEFAULT_INPUT_ROOT}).",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=None,
        help="Default: INPUT_ROOT/aggregated_evaluation_boxplots.",
    )
    parser.add_argument(
        "--environments",
        nargs="*",
        default=None,
        help="Optional filter, e.g. --environments calvano edgeworth.",
    )
    parser.add_argument("--expected_seeds", type=int, default=50)
    parser.add_argument(
        "--strict_seed_count",
        action="store_true",
        help="Fail instead of warn when an environment/matchup is incomplete.",
    )
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument(
        "--y_min",
        type=float,
        default=None,
        help="Optional shared lower limit; use together with --y_max.",
    )
    parser.add_argument(
        "--y_max",
        type=float,
        default=None,
        help="Optional shared upper limit; use together with --y_min.",
    )
    parser.add_argument(
        "--y_tick_step",
        type=float,
        default=0.5,
        help="Shared tick spacing and auto-limit rounding step.",
    )
    parser.add_argument(
        "--show_fliers",
        action="store_true",
        help="Show Tukey outlier circles; hidden by default.",
    )
    return parser.parse_args()


def canonical_pair(pair: str) -> str:
    a0, a1 = pair.lower()
    return "".join(sorted((a0, a1), key=PRIORITY.__getitem__))


def pair_sort_key(pair: str) -> tuple[int, int]:
    return PRIORITY[pair[0]], PRIORITY[pair[1]]


def validate_pair(pair: str) -> str:
    """Validate the fixed agent ordering MBR > TQL > PPO > DQN."""
    pair = pair.lower()
    if len(pair) != 2 or any(code not in ALGORITHM_NAMES for code in pair):
        raise ValueError(f"invalid matchup code: {pair!r}")
    expected = canonical_pair(pair)
    if pair != expected:
        raise ValueError(
            f"non-canonical matchup code {pair!r}; expected {expected!r} "
            "so agent 0 follows MBR>TQL>PPO>DQN"
        )
    return pair


def algorithm_code(value: str) -> str | None:
    normalized = re.sub(r"[^A-Z0-9]+", "", value.upper())
    aliases = {
        "M": "m",
        "MBR": "m",
        "T": "t",
        "TQL": "t",
        "P": "p",
        "PPO": "p",
        "D": "d",
        "DQN": "d",
    }
    return aliases.get(normalized)


def infer_pair_from_row(row: dict[str, str]) -> str | None:
    """Prefer explicit agent columns in the new summary CSV format."""
    agent0 = algorithm_code((row.get("agent0_algorithm") or "").strip())
    agent1 = algorithm_code((row.get("agent1_algorithm") or "").strip())
    if agent0 and agent1:
        return validate_pair(agent0 + agent1)

    pairing = (row.get("pairing") or "").upper()
    if pairing:
        names = re.findall(r"MBR|TQL|PPO|DQN", pairing)
        if len(names) >= 2:
            codes = [algorithm_code(name) for name in names[:2]]
            if all(codes):
                return validate_pair("".join(codes))
    return None


def infer_pair(path: Path, input_root: Path) -> str:
    # New flat summaries encode the matchup in the filename.  A one-letter
    # prefix is a homogeneous pairing: T -> TT, P -> PP, D -> DD, M -> MM.
    summary_match = SUMMARY_FILE_PATTERN.match(path.name)
    if summary_match:
        token = summary_match.group("pair").lower()
        return validate_pair(token * 2 if len(token) == 1 else token)

    try:
        parts = path.relative_to(input_root).parts[:-1]
    except ValueError:
        parts = path.parts[:-1]
    normalized = re.sub(
        r"[^A-Z0-9]+", "_", "_".join(parts).upper()
    ).strip("_")

    for long_name, pair in LONG_PAIR_NAMES.items():
        if long_name in normalized:
            return pair

    tokens = set(normalized.split("_"))
    present = [code for code, name in ALGORITHM_NAMES.items() if name in tokens]
    if len(present) == 1 and present[0] != "m":
        return present[0] * 2

    for part in parts:
        match = PAIR_PATTERN.search(part.lower())
        if match:
            return validate_pair(match.group(1))
    raise ValueError(
        "could not infer matchup; expected PPO_DQN or a wrapper such as pd_cal_1"
    )


def infer_environment(row: dict[str, str], path: Path) -> str:
    value = (row.get("env_type") or "").strip().lower()
    if value:
        return value
    tokens = set(re.sub(r"[^a-z0-9]+", "_", str(path).lower()).split("_"))
    aliases = {
        "calvano": {"calvano", "cal"},
        "edgeworth": {"edgeworth", "edge", "edg"},
        "simple": {"simple", "sim"},
        "linear": {"linear", "lin"},
    }
    found = [name for name, names in aliases.items() if tokens.intersection(names)]
    if len(found) == 1:
        return found[0]
    raise ValueError("could not infer one environment from env_type or path")


def parse_finite(row: dict[str, str], column: str, path: Path) -> float:
    if column not in row or row[column] in (None, ""):
        raise ValueError(f"missing {column!r}")
    try:
        value = float(row[column])
    except ValueError as exc:
        raise ValueError(f"invalid {column!r}: {row[column]!r}") from exc
    if not math.isfinite(value):
        raise ValueError(
            f"non-finite {column!r}={value}; repair this metrics file first: {path}"
        )
    return value


def discover_metric_files(input_root: Path, output_root: Path) -> list[Path]:
    candidates = [
        path
        for path in input_root.rglob("*")
        if path.is_file()
        and output_root not in path.parents
    ]
    summary_files = [
        path for path in candidates if SUMMARY_FILE_PATTERN.match(path.name)
    ]
    if summary_files:
        # Do not mix flat summaries with their underlying per-run files; doing
        # so would count every seed twice when both layouts coexist.
        return sorted(summary_files)

    legacy_files = [
        path for path in candidates if path.name.lower() in METRIC_FILENAMES
    ]
    if not legacy_files:
        raise FileNotFoundError(
            "No files matching '<pair>_<env>_test_metrics_summary.csv' "
            f"or legacy test_metrics.csv/test_metric.csv found below {input_root}"
        )
    return sorted(legacy_files)


def load_observations(
    input_root: Path,
    output_root: Path,
    environment_filter: set[str] | None,
) -> list[Observation]:
    observations: list[Observation] = []
    seen: dict[tuple[str, str, int], Path] = {}
    errors: list[str] = []

    for path in discover_metric_files(input_root, output_root):
        try:
            filename_pair = infer_pair(path, input_root)
            with path.open("r", newline="", encoding="utf-8-sig") as handle:
                rows = list(csv.DictReader(handle))
            if not rows:
                raise ValueError("empty metrics file")

            for row in rows:
                pair = infer_pair_from_row(row) or filename_pair
                if pair != filename_pair:
                    raise ValueError(
                        f"row matchup {pair.upper()} conflicts with filename "
                        f"matchup {filename_pair.upper()}"
                    )
                environment = infer_environment(row, path)
                if environment_filter and environment not in environment_filter:
                    continue
                seed = int(float(row["seed"]))
                key = (environment, pair, seed)
                if key in seen:
                    raise ValueError(
                        f"duplicate environment={environment}, matchup={pair}, "
                        f"seed={seed}; first file: {seen[key]}"
                    )
                seen[key] = path
                observations.append(
                    Observation(
                        environment=environment,
                        pair=pair,
                        seed=seed,
                        path=path,
                        collusion0=parse_finite(
                            row, "collusion_agent0", path
                        ),
                        collusion1=parse_finite(
                            row, "collusion_agent1", path
                        ),
                        rpdi0=parse_finite(row, "rpdi_agent0", path),
                        rpdi1=parse_finite(row, "rpdi_agent1", path),
                    )
                )
        except Exception as exc:
            errors.append(f"{path}: {exc}")

    if errors:
        detail = "\n".join(f"  - {message}" for message in errors)
        raise ValueError(
            "Some metric files could not be loaded. Nothing was plotted, so "
            f"incomplete results cannot be mistaken for a full comparison:\n{detail}"
        )
    if not observations:
        raise ValueError("No observations matched the requested environments.")
    return observations


def algorithm_pair_label(pair: str) -> str:
    return f"{ALGORITHM_NAMES[pair[0]]} vs {ALGORITHM_NAMES[pair[1]]}"


def make_label(pair: str, agent: int | None) -> str:
    matchup = algorithm_pair_label(pair)
    if agent is None:
        return f"{matchup}\nPooled agents"
    return f"{matchup}\nAgent {agent} ({ALGORITHM_NAMES[pair[agent]]})"


def build_series(
    observations: Iterable[Observation],
    environment: str,
    metric: str,
) -> list[BoxSeries]:
    grouped: dict[str, list[Observation]] = {}
    for observation in observations:
        if observation.environment == environment:
            grouped.setdefault(observation.pair, []).append(observation)

    series: list[BoxSeries] = []
    position = 1.0
    for pair in sorted(grouped, key=pair_sort_key):
        rows = sorted(grouped[pair], key=lambda item: item.seed)
        if metric == "collusion":
            agent0 = np.asarray([item.collusion0 for item in rows], dtype=float)
            agent1 = np.asarray([item.collusion1 for item in rows], dtype=float)
        elif metric == "rpdi":
            agent0 = np.asarray([item.rpdi0 for item in rows], dtype=float)
            agent1 = np.asarray([item.rpdi1 for item in rows], dtype=float)
        else:
            raise ValueError(f"Unsupported metric: {metric}")

        if pair[0] == pair[1]:
            series.append(
                BoxSeries(
                    environment,
                    pair,
                    None,
                    make_label(pair, None),
                    np.concatenate([agent0, agent1]),
                    position,
                )
            )
            position += 1.65
        else:
            series.append(
                BoxSeries(
                    environment, pair, 0, make_label(pair, 0), agent0, position
                )
            )
            series.append(
                BoxSeries(
                    environment,
                    pair,
                    1,
                    make_label(pair, 1),
                    agent1,
                    position + 0.72,
                )
            )
            position += 2.15
    return series


def build_homogeneous_series(
    observations: Iterable[Observation],
    environment: str,
    metric: str,
    algorithms: Sequence[str] = PAPER_ALGORITHM_ORDER,
) -> list[BoxSeries]:
    """Pool both agents for TT/DD/PP, matching the supplied paper boxplots."""
    code_by_name = {name: code for code, name in ALGORITHM_NAMES.items()}
    rows = list(observations)
    series: list[BoxSeries] = []
    missing: list[str] = []
    for position, algorithm in enumerate(algorithms, start=1):
        if algorithm not in code_by_name:
            raise ValueError(f"Unknown paper algorithm: {algorithm}")
        code = code_by_name[algorithm]
        pair = code * 2
        selected = sorted(
            (
                item
                for item in rows
                if item.environment == environment and item.pair == pair
            ),
            key=lambda item: item.seed,
        )
        if not selected:
            missing.append(algorithm)
            continue
        if metric == "collusion":
            values = np.asarray(
                [
                    value
                    for item in selected
                    for value in (item.collusion0, item.collusion1)
                ],
                dtype=float,
            )
        elif metric == "rpdi":
            values = np.asarray(
                [
                    value
                    for item in selected
                    for value in (item.rpdi0, item.rpdi1)
                ],
                dtype=float,
            )
        else:
            raise ValueError(f"Unsupported homogeneous metric: {metric}")
        series.append(
            BoxSeries(
                environment=environment,
                pair=pair,
                agent=None,
                label=algorithm,
                values=values,
                position=float(position),
            )
        )
    if missing:
        raise ValueError(
            f"{environment}/{metric}: missing homogeneous data for "
            f"{', '.join(missing)}"
        )
    return series


def tukey_summary(values: np.ndarray) -> dict[str, float | list[float]]:
    values = np.sort(np.asarray(values, dtype=float))
    if values.size == 0:
        raise ValueError("Cannot summarize an empty box.")
    q1, median, q3 = np.percentile(values, [25, 50, 75], method="linear")
    iqr = q3 - q1
    low_limit, high_limit = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    inside = values[(values >= low_limit) & (values <= high_limit)]
    outliers = values[(values < inside[0]) | (values > inside[-1])]
    return {
        "minimum": float(values[0]),
        "q1": float(q1),
        "median": float(median),
        "q3": float(q3),
        "maximum": float(values[-1]),
        "low_whisker": float(inside[0]),
        "high_whisker": float(inside[-1]),
        "outliers": [float(value) for value in outliers],
    }


def determine_y_limits(
    observations: Sequence[Observation],
    requested_min: float | None,
    requested_max: float | None,
    step: float,
) -> tuple[float, float]:
    if not math.isfinite(step) or step <= 0:
        raise ValueError("--y_tick_step must be a positive finite number.")
    raw = np.asarray(
        [
            value
            for item in observations
            for value in (
                item.collusion0,
                item.collusion1,
                item.rpdi0,
                item.rpdi1,
            )
        ],
        dtype=float,
    )
    raw_min, raw_max = float(raw.min()), float(raw.max())
    if (requested_min is None) != (requested_max is None):
        raise ValueError("--y_min and --y_max must be supplied together.")
    if requested_min is not None and requested_max is not None:
        if not (
            math.isfinite(requested_min) and math.isfinite(requested_max)
        ):
            raise ValueError("Explicit y limits must be finite.")
        if requested_min >= requested_max:
            raise ValueError("--y_min must be smaller than --y_max.")
        if raw_min < requested_min or raw_max > requested_max:
            raise ValueError(
                f"Range [{requested_min}, {requested_max}] would clip raw "
                f"observations spanning [{raw_min:.6g}, {raw_max:.6g}]."
            )
        return requested_min, requested_max

    span = max(raw_max - raw_min, step)
    margin = max(0.05 * span, 0.05)
    auto_min = math.floor((raw_min - margin) / step) * step
    auto_max = math.ceil((raw_max + margin) / step) * step
    return min(-0.5, auto_min), max(2.0, auto_max)


def determine_series_y_limits(
    all_series: Sequence[BoxSeries],
    requested_min: float | None,
    requested_max: float | None,
    step: float,
) -> tuple[float, float]:
    """Find one shared scale from exactly the boxes shown in the paper."""
    if not all_series:
        raise ValueError("No paper boxplot series were supplied.")
    if not math.isfinite(step) or step <= 0:
        raise ValueError("--y_tick_step must be a positive finite number.")
    values = np.concatenate([item.values for item in all_series])
    raw_min, raw_max = float(values.min()), float(values.max())
    if (requested_min is None) != (requested_max is None):
        raise ValueError("--y_min and --y_max must be supplied together.")
    if requested_min is not None and requested_max is not None:
        if not (math.isfinite(requested_min) and math.isfinite(requested_max)):
            raise ValueError("Explicit y limits must be finite.")
        if requested_min >= requested_max:
            raise ValueError("--y_min must be smaller than --y_max.")
        if raw_min < requested_min or raw_max > requested_max:
            raise ValueError(
                f"Range [{requested_min}, {requested_max}] would clip paper "
                f"boxplot observations spanning [{raw_min:.6g}, {raw_max:.6g}]."
            )
        return requested_min, requested_max
    span = max(raw_max - raw_min, step)
    margin = max(0.05 * span, 0.05)
    return (
        math.floor((raw_min - margin) / step) * step,
        math.ceil((raw_max + margin) / step) * step,
    )


def shared_y_ticks(y_min: float, y_max: float, step: float) -> np.ndarray:
    count = int(round((y_max - y_min) / step))
    return y_min + np.arange(count + 1, dtype=float) * step


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 10,
            "axes.labelsize": 11,
            "xtick.labelsize": 8,
            "ytick.labelsize": 9,
        }
    )


def plot_png(
    series: list[BoxSeries],
    title: str,
    ylabel: str,
    output: Path,
    dpi: int,
    y_min: float,
    y_max: float,
    y_tick_step: float,
    show_fliers: bool,
) -> None:
    configure_matplotlib()
    width = max(6.5, 1.4 + 0.82 * len(series))
    fig, axis = plt.subplots(figsize=(width, 4.25))
    axis.boxplot(
        [item.values for item in series],
        positions=[item.position for item in series],
        widths=0.50,
        whis=1.5,
        patch_artist=True,
        showfliers=show_fliers,
        boxprops={
            "facecolor": "white",
            "edgecolor": "black",
            "linewidth": 0.9,
        },
        whiskerprops={"color": "black", "linewidth": 0.9},
        capprops={"color": "black", "linewidth": 0.9},
        medianprops={"color": "red", "linewidth": 1.1},
        flierprops={
            "marker": "o",
            "markersize": 3.0,
            "markerfacecolor": "white",
            "markeredgecolor": "black",
            "markeredgewidth": 0.7,
        },
    )
    axis.set_xticks(
        [item.position for item in series],
        [item.label for item in series],
    )
    axis.set_ylabel(ylabel, fontweight="bold")
    axis.set_title(title, fontweight="bold")
    axis.axhline(
        0.0,
        color="#d62728",
        linestyle="--",
        linewidth=1.2,
        label="Nash benchmark (0)",
        zorder=0,
    )
    axis.axhline(
        1.0,
        color="black",
        linestyle="-.",
        linewidth=1.2,
        label="Monopoly benchmark (1)",
        zorder=0,
    )
    axis.grid(axis="y", color="0.84", linewidth=0.65)
    axis.set_axisbelow(True)
    axis.set_ylim(y_min, y_max)
    axis.set_yticks(shared_y_ticks(y_min, y_max, y_tick_step))
    axis.set_xlim(0.3, max(item.position for item in series) + 0.7)
    axis.tick_params(direction="out", length=4, width=0.8)
    axis.legend(loc="upper right", fontsize=8, frameon=True)
    for spine in axis.spines.values():
        spine.set_linewidth(0.8)
        spine.set_color("black")
    fig.tight_layout(pad=0.8)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_homogeneous_png(
    series: list[BoxSeries],
    metric: str,
    output: Path,
    dpi: int,
    y_min: float,
    y_max: float,
    y_tick_step: float,
    show_fliers: bool,
) -> None:
    """Write a PNG with the same minimal style as the supplied TikZ files."""
    configure_matplotlib()
    fig, axis = plt.subplots(figsize=(4.5, 3.2))
    axis.boxplot(
        [item.values for item in series],
        positions=[item.position for item in series],
        widths=0.30,
        whis=1.5,
        patch_artist=True,
        showfliers=show_fliers,
        boxprops={"facecolor": "white", "edgecolor": "black", "linewidth": 0.9},
        whiskerprops={"color": "black", "linewidth": 0.9},
        capprops={"color": "black", "linewidth": 0.9},
        medianprops={"color": "red", "linewidth": 1.2},
        flierprops={
            "marker": "o",
            "markersize": 3.0,
            "markerfacecolor": "white",
            "markeredgecolor": "black",
            "markeredgewidth": 0.7,
        },
    )
    axis.set_xlim(0.5, 3.5)
    axis.set_ylim(y_min, y_max)
    axis.set_yticks(shared_y_ticks(y_min, y_max, y_tick_step))
    axis.set_xticks(
        [item.position for item in series],
        [item.label for item in series],
    )
    if metric == "collusion":
        axis.set_title("Collusion index by algorithm")
        axis.set_ylabel(r"$\Delta$")
    elif metric == "rpdi":
        axis.set_title("RPDI by algorithm")
        axis.set_ylabel("RPDI")
    else:
        raise ValueError(f"Unsupported homogeneous metric: {metric}")
    axis.set_xlabel("Algorithm")
    axis.grid(axis="y", color="0.75", linewidth=0.65)
    axis.set_axisbelow(True)
    axis.tick_params(direction="out", length=4, width=0.8)
    for spine in axis.spines.values():
        spine.set_linewidth(0.8)
        spine.set_color("black")
    fig.tight_layout(pad=0.7)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def tex_escape(text: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    return "".join(
        replacements.get(character, character) for character in text
    )


def tikz_label(label: str) -> str:
    return (
        r"\shortstack{"
        + r"\\".join(tex_escape(part) for part in label.split("\n"))
        + "}"
    )


def fmt(value: float) -> str:
    return f"{value:.12g}"


def write_homogeneous_tikz(
    series: list[BoxSeries],
    metric: str,
    output: Path,
    y_min: float,
    y_max: float,
    y_tick_step: float,
    show_fliers: bool,
) -> None:
    """Write an input-ready TikZ fragment in the supplied figure style."""
    if metric == "collusion":
        title = "Collusion index by algorithm"
        ylabel = r"\(\displaystyle \Delta\)"
    elif metric == "rpdi":
        title = "RPDI by algorithm"
        ylabel = "RPDI"
    else:
        raise ValueError(f"Unsupported homogeneous metric: {metric}")
    summaries = [tukey_summary(item.values) for item in series]
    ticks = ",".join(fmt(item.position) for item in series)
    labels = ",".join(item.label for item in series)
    y_ticks = ",".join(
        fmt(value) for value in shared_y_ticks(y_min, y_max, y_tick_step)
    )
    lines = [
        "% Generated by plot_all_evaluation_boxplots_1006.py.",
        "% All paper panels use the same y limits and tick locations.",
        r"\begin{tikzpicture}",
        r"\definecolor{darkgray176}{RGB}{176,176,176}",
        r"\scriptsize",
        r"\begin{axis}[",
        r"width=0.9\textwidth,",
        r"height=0.64\textwidth,",
        r"tick align=outside,",
        r"tick pos=left,",
        f"title={{{title}}},",
        r"x grid style={darkgray176},",
        r"xlabel={Algorithm},",
        r"xmin=0.5, xmax=3.5,",
        r"xtick style={color=black},",
        f"xtick={{{ticks}}},",
        f"xticklabels={{{labels}}},",
        r"y grid style={darkgray176},",
        f"ylabel={{{ylabel}}},",
        r"ymajorgrids,",
        f"ymin={fmt(y_min)}, ymax={fmt(y_max)},",
        f"ytick={{{y_ticks}}},",
        r"ytick style={color=black}",
        r"]",
    ]
    half_width, cap_half_width = 0.15, 0.075
    for item, stats in zip(series, summaries):
        x = item.position
        q1 = float(stats["q1"])
        median = float(stats["median"])
        q3 = float(stats["q3"])
        low = float(stats["low_whisker"])
        high = float(stats["high_whisker"])
        lines.extend(
            [
                f"% {item.environment}/{item.pair}; n={item.values.size}",
                r"\path [draw=black, semithick]",
                f"(axis cs:{fmt(x-half_width)},{fmt(q1)})",
                f"--(axis cs:{fmt(x+half_width)},{fmt(q1)})",
                f"--(axis cs:{fmt(x+half_width)},{fmt(q3)})",
                f"--(axis cs:{fmt(x-half_width)},{fmt(q3)})",
                f"--(axis cs:{fmt(x-half_width)},{fmt(q1)})",
                r"--cycle;",
                r"\addplot [semithick, black]",
                f"table {{%\n{fmt(x)} {fmt(q1)}\n{fmt(x)} {fmt(low)}\n}};",
                r"\addplot [semithick, black]",
                f"table {{%\n{fmt(x)} {fmt(q3)}\n{fmt(x)} {fmt(high)}\n}};",
                r"\addplot [semithick, black]",
                (
                    f"table {{%\n{fmt(x-cap_half_width)} {fmt(low)}\n"
                    f"{fmt(x+cap_half_width)} {fmt(low)}\n}};"
                ),
                r"\addplot [semithick, black]",
                (
                    f"table {{%\n{fmt(x-cap_half_width)} {fmt(high)}\n"
                    f"{fmt(x+cap_half_width)} {fmt(high)}\n}};"
                ),
                r"\addplot [thick, red]",
                (
                    f"table {{%\n{fmt(x-half_width)} {fmt(median)}\n"
                    f"{fmt(x+half_width)} {fmt(median)}\n}};"
                ),
            ]
        )
        if show_fliers:
            for outlier in stats["outliers"]:
                lines.append(
                    f"\\addplot[only marks,mark=o,mark size=1pt] coordinates "
                    f"{{({fmt(x)},{fmt(float(outlier))})}};"
                )
    lines.extend([r"\end{axis}", r"\end{tikzpicture}", ""])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")


def write_tikz(
    series: list[BoxSeries],
    title: str,
    ylabel_tex: str,
    output: Path,
    y_min: float,
    y_max: float,
    y_tick_step: float,
    show_fliers: bool,
) -> None:
    summaries = [tukey_summary(item.values) for item in series]
    xmin, xmax = 0.3, max(item.position for item in series) + 0.7
    width_cm = max(14.0, 3.0 + 1.75 * len(series))
    ticks = ",".join(fmt(item.position) for item in series)
    labels = ",".join(
        "{" + tikz_label(item.label) + "}" for item in series
    )
    y_ticks = ",".join(
        fmt(value) for value in shared_y_ticks(y_min, y_max, y_tick_step)
    )
    lines = [
        r"\documentclass[tikz,border=2pt]{standalone}",
        r"\usepackage{pgfplots}",
        r"\usepackage{amsmath}",
        r"\pgfplotsset{compat=1.18}",
        r"\begin{document}",
        r"\begin{tikzpicture}",
        r"\begin{axis}[",
        f"  width={width_cm:.1f}cm, height=8.2cm,",
        f"  xmin={fmt(xmin)}, xmax={fmt(xmax)},",
        f"  ymin={fmt(y_min)}, ymax={fmt(y_max)},",
        f"  ytick={{{y_ticks}}},",
        f"  xtick={{{ticks}}},",
        f"  xticklabels={{{labels}}},",
        r"  x tick label style={font=\scriptsize,align=center},",
        r"  tick align=outside,",
        r"  ymajorgrids=true, grid style={gray!35,line width=0.35pt},",
        r"  axis line style={black,line width=0.5pt},",
        f"  title={{{tex_escape(title)}}},",
        r"  title style={font=\bfseries\small},",
        f"  ylabel={{{ylabel_tex}}},",
        r"  ylabel style={font=\bfseries\small},",
        r"  legend style={font=\scriptsize,at={(0.98,0.98)},anchor=north east},",
        r"]",
        (
            f"\\addplot[red,dashed,line width=0.7pt] coordinates "
            f"{{({fmt(xmin)},0) ({fmt(xmax)},0)}};"
        ),
        r"\addlegendentry{Nash benchmark (0)}",
        (
            f"\\addplot[black,dashdotted,line width=0.7pt] coordinates "
            f"{{({fmt(xmin)},1) ({fmt(xmax)},1)}};"
        ),
        r"\addlegendentry{Monopoly benchmark (1)}",
    ]
    half_width, cap_half_width = 0.25, 0.13
    for item, stats in zip(series, summaries):
        x = item.position
        q1, median, q3 = stats["q1"], stats["median"], stats["q3"]
        low = stats["low_whisker"]
        high = stats["high_whisker"]
        lines.extend(
            [
                f"% {item.environment}/{item.pair}; n={item.values.size}",
                (
                    f"\\draw[black,line width=0.55pt,fill=white] "
                    f"(axis cs:{fmt(x-half_width)},{fmt(q1)}) rectangle "
                    f"(axis cs:{fmt(x+half_width)},{fmt(q3)});"
                ),
                (
                    f"\\draw[red,line width=0.7pt] "
                    f"(axis cs:{fmt(x-half_width)},{fmt(median)}) -- "
                    f"(axis cs:{fmt(x+half_width)},{fmt(median)});"
                ),
                (
                    f"\\draw[black,line width=0.55pt] "
                    f"(axis cs:{fmt(x)},{fmt(low)}) -- "
                    f"(axis cs:{fmt(x)},{fmt(q1)});"
                ),
                (
                    f"\\draw[black,line width=0.55pt] "
                    f"(axis cs:{fmt(x)},{fmt(q3)}) -- "
                    f"(axis cs:{fmt(x)},{fmt(high)});"
                ),
                (
                    f"\\draw[black,line width=0.55pt] "
                    f"(axis cs:{fmt(x-cap_half_width)},{fmt(low)}) -- "
                    f"(axis cs:{fmt(x+cap_half_width)},{fmt(low)});"
                ),
                (
                    f"\\draw[black,line width=0.55pt] "
                    f"(axis cs:{fmt(x-cap_half_width)},{fmt(high)}) -- "
                    f"(axis cs:{fmt(x+cap_half_width)},{fmt(high)});"
                ),
            ]
        )
        if show_fliers:
            for outlier in stats["outliers"]:
                lines.append(
                    f"\\draw[black,fill=white,line width=0.45pt] "
                    f"(axis cs:{fmt(x)},{fmt(outlier)}) "
                    f"circle[radius=1.0pt];"
                )
    lines.extend(
        [r"\end{axis}", r"\end{tikzpicture}", r"\end{document}", ""]
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")


def write_observations_csv(
    observations: Sequence[Observation], output: Path
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "environment",
        "matchup",
        "seed",
        "agent0_algorithm",
        "agent1_algorithm",
        "collusion_agent0",
        "collusion_agent1",
        "rpdi_agent0",
        "rpdi_agent1",
        "source_file",
    ]
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        ordered = sorted(
            observations,
            key=lambda row: (
                ENVIRONMENT_ORDER.get(row.environment, 99),
                pair_sort_key(row.pair),
                row.seed,
            ),
        )
        for item in ordered:
            writer.writerow(
                {
                    "environment": item.environment,
                    "matchup": item.pair.upper(),
                    "seed": item.seed,
                    "agent0_algorithm": ALGORITHM_NAMES[item.pair[0]],
                    "agent1_algorithm": ALGORITHM_NAMES[item.pair[1]],
                    "collusion_agent0": format(item.collusion0, ".17g"),
                    "collusion_agent1": format(item.collusion1, ".17g"),
                    "rpdi_agent0": format(item.rpdi0, ".17g"),
                    "rpdi_agent1": format(item.rpdi1, ".17g"),
                    "source_file": str(item.path),
                }
            )


def write_summary_csv(
    all_series: Sequence[tuple[str, str, BoxSeries]],
    output: Path,
    y_min: float,
    y_max: float,
) -> None:
    fields = [
        "environment",
        "metric",
        "matchup",
        "agent",
        "algorithm",
        "n",
        "minimum",
        "q1",
        "median",
        "q3",
        "maximum",
        "low_whisker",
        "high_whisker",
        "outlier_count",
        "shared_y_min",
        "shared_y_max",
    ]
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for environment, metric, item in all_series:
            stats = tukey_summary(item.values)
            if item.agent is None:
                agent = "pooled"
                algorithm = ALGORITHM_NAMES[item.pair[0]]
            else:
                agent = f"agent{item.agent}"
                algorithm = ALGORITHM_NAMES[item.pair[item.agent]]
            writer.writerow(
                {
                    "environment": environment,
                    "metric": metric,
                    "matchup": item.pair.upper(),
                    "agent": agent,
                    "algorithm": algorithm,
                    "n": item.values.size,
                    "minimum": format(float(stats["minimum"]), ".17g"),
                    "q1": format(float(stats["q1"]), ".17g"),
                    "median": format(float(stats["median"]), ".17g"),
                    "q3": format(float(stats["q3"]), ".17g"),
                    "maximum": format(float(stats["maximum"]), ".17g"),
                    "low_whisker": format(
                        float(stats["low_whisker"]), ".17g"
                    ),
                    "high_whisker": format(
                        float(stats["high_whisker"]), ".17g"
                    ),
                    "outlier_count": len(stats["outliers"]),
                    "shared_y_min": y_min,
                    "shared_y_max": y_max,
                }
            )


def validate_seed_counts(
    observations: Sequence[Observation],
    expected: int,
    strict: bool,
) -> None:
    counts: dict[tuple[str, str], set[int]] = {}
    for item in observations:
        counts.setdefault((item.environment, item.pair), set()).add(item.seed)
    problems = [
        (environment, pair, len(seeds))
        for (environment, pair), seeds in sorted(counts.items())
        if len(seeds) != expected
    ]
    for environment, pair, count in problems:
        print(
            f"[WARN] {environment} {pair.upper()}: "
            f"expected {expected} seeds, found {count}."
        )
    if strict and problems:
        raise ValueError("Seed-count validation failed; no figures were written.")


def main() -> None:
    args = parse_args()
    input_root = args.input_root.expanduser().resolve()
    if not input_root.is_dir():
        raise SystemExit(
            f"Input root does not exist or is not a directory: {input_root}"
        )
    output_root = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else input_root / "homo_evaluation_boxplots"
    )
    environment_filter = (
        {
            value.strip().lower()
            for value in args.environments
            if value.strip()
        }
        if args.environments
        else None
    )

    loaded_observations = load_observations(
        input_root, output_root, environment_filter
    )
    selected_codes = {
        code
        for code, name in ALGORITHM_NAMES.items()
        if name in PAPER_ALGORITHM_ORDER
    }
    observations = [
        item
        for item in loaded_observations
        if item.environment in PAPER_ENVIRONMENTS
        and item.pair[0] == item.pair[1]
        and item.pair[0] in selected_codes
    ]
    if not observations:
        raise SystemExit(
            "No homogeneous TQL/DQN/PPO observations were found for "
            "Calvano, Simple or Edgeworth."
        )
    validate_seed_counts(
        observations, args.expected_seeds, args.strict_seed_count
    )

    # Only homogeneous paper panels are produced.  For each metric, compute one
    # shared y-axis from all three environments before writing any panel.
    observed_environments = {item.environment for item in observations}
    paper_environments = [
        environment
        for environment in PAPER_ENVIRONMENTS
        if environment in observed_environments
    ]
    all_series: list[tuple[str, str, BoxSeries]] = []
    metric_limits: dict[str, tuple[float, float]] = {}
    for metric in ("collusion", "rpdi"):
        by_environment = {
            environment: build_homogeneous_series(
                observations, environment, metric
            )
            for environment in paper_environments
        }
        metric_series = [
            item
            for environment in paper_environments
            for item in by_environment[environment]
        ]
        y_min, y_max = determine_series_y_limits(
            metric_series, args.y_min, args.y_max, args.y_tick_step
        )
        metric_limits[metric] = (y_min, y_max)

        for environment in paper_environments:
            series = by_environment[environment]
            all_series.extend(
                (environment, metric, item) for item in series
            )
            stem = f"{environment}_boxplot_{metric}_by_algorithm"
            plot_homogeneous_png(
                series,
                metric,
                output_root / f"{stem}.png",
                args.dpi,
                y_min,
                y_max,
                args.y_tick_step,
                args.show_fliers,
            )
            write_homogeneous_tikz(
                series,
                metric,
                output_root / f"{stem}.tex",
                y_min,
                y_max,
                args.y_tick_step,
                args.show_fliers,
            )
            print(
                f"[DONE] {environment}/{metric}: TQL, DQN, PPO -> "
                f"{output_root}"
            )

    output_root.mkdir(parents=True, exist_ok=True)
    write_observations_csv(
        observations, output_root / "boxplot_observations.csv"
    )
    write_summary_csv(
        all_series,
        output_root / "boxplot_summary.csv",
        min(value[0] for value in metric_limits.values()),
        max(value[1] for value in metric_limits.values()),
    )
    print(
        f"[DONE] {len(observations)} homogeneous seed rows; "
        f"environments={paper_environments}; metric_y_limits={metric_limits}; "
        f"output={output_root}"
    )


if __name__ == "__main__":
    main()
