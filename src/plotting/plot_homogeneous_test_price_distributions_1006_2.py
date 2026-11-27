#!/usr/bin/env python3
"""Aggregate and plot homogeneous-agent frozen-test price distributions.

Every test_joint_price_distribution.csv below the input root is discovered.
Only homogeneous matchups are retained. Per-seed joint counts are summed, then
divided by the total number of frozen-test timesteps, so every heatmap is an
empirical joint occurrence distribution across independent seeds.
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
from matplotlib.colors import LogNorm
from matplotlib.ticker import MaxNLocator


DEFAULT_INPUT_ROOT = Path(
    "logs"
)
JOINT_FILENAME = "test_joint_price_distribution.csv"
TEST_FILENAMES = ("test_metrics.csv", "test_metric.csv")

ALGORITHM_NAMES = {"m": "MBR", "t": "TQL", "p": "PPO", "d": "DQN"}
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
PAIR_PATTERN = re.compile(r"(?:^|[^a-z])([mtpd]{2})(?=[_-]|$)", re.I)
DEFAULT_ALGORITHM_ORDER = ("DQN", "PPO", "TQL")
ENVIRONMENT_ORDER = ("calvano", "simple", "edgeworth", "linear")
ENVIRONMENT_LABELS = {
    "calvano": "Logit Bertrand",
    "simple": "Standard Bertrand",
    "edgeworth": "Bertrand Edgeworth",
    "linear": "Linear Bertrand",
}
FALLBACK_BENCHMARKS = {
    "calvano": (1.4729266600306228, 1.924982520141732),
    "other": (0.0, 0.5),
}


@dataclass(frozen=True)
class SeedDistribution:
    environment: str
    algorithm: str
    seed: int
    path: Path
    nash_price: float
    monopoly_price: float
    total_count: int
    cells: dict[tuple[int, int], tuple[float, float, int]]


@dataclass(frozen=True)
class PanelDistribution:
    environment: str
    algorithm: str
    seeds: tuple[int, ...]
    nash_price: float
    monopoly_price: float
    total_count: int
    action0_indices: np.ndarray
    action1_indices: np.ndarray
    price0: np.ndarray
    price1: np.ndarray
    counts: np.ndarray
    probabilities: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Aggregate the final frozen-test joint price distributions for "
            "homogeneous DQN/PPO/TQL interactions."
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
        help=(
            "Default: INPUT_ROOT/aggregated_homogeneous_price_distributions."
        ),
    )
    parser.add_argument(
        "--environments",
        nargs="*",
        default=None,
        help="Optional row filter/order. Default: detected standard order.",
    )
    parser.add_argument(
        "--algorithms",
        nargs="*",
        default=list(DEFAULT_ALGORITHM_ORDER),
        help="Column order (default: DQN PPO TQL).",
    )
    parser.add_argument("--expected_seeds", type=int, default=50)
    parser.add_argument("--expected_timesteps", type=int, default=10_000)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail if a panel has missing seeds or a seed is not 10,000 steps.",
    )
    parser.add_argument("--vmin", type=float, default=1e-4)
    parser.add_argument("--vmax", type=float, default=1.0)
    parser.add_argument(
        "--horizontal_gap",
        type=float,
        default=0.055,
        help=(
            "Horizontal gap between adjacent square panels in normalized "
            "figure coordinates (default: 0.055)."
        ),
    )
    parser.add_argument("--dpi", type=int, default=600)
    return parser.parse_args()


def infer_pair(path: Path, input_root: Path) -> str:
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
            return match.group(1).lower()
    raise ValueError(
        "could not infer matchup from a long name or a code such as dd_cal_1"
    )


def read_test_metrics(joint_path: Path) -> list[dict[str, str]] | None:
    for filename in TEST_FILENAMES:
        path = joint_path.with_name(filename)
        if path.is_file():
            with path.open("r", newline="", encoding="utf-8-sig") as handle:
                return list(csv.DictReader(handle))
    return None


def infer_environment(
    test_rows: list[dict[str, str]] | None, path: Path
) -> str:
    if test_rows:
        values = {
            str(row.get("env_type") or "").strip().lower()
            for row in test_rows
            if str(row.get("env_type") or "").strip()
        }
        if len(values) == 1:
            return next(iter(values))
        if len(values) > 1:
            raise ValueError(f"multiple env_type values: {sorted(values)}")

    tokens = set(re.sub(r"[^a-z0-9]+", "_", str(path).lower()).split("_"))
    aliases = {
        "calvano": {"calvano", "cal"},
        "simple": {"simple", "sim"},
        "edgeworth": {"edgeworth", "edge", "edg"},
        "linear": {"linear", "lin"},
    }
    found = [name for name, names in aliases.items() if tokens.intersection(names)]
    if len(found) == 1:
        return found[0]
    raise ValueError("could not infer exactly one environment")


def first_finite(
    rows: list[dict[str, str]] | None, column: str
) -> float | None:
    if not rows:
        return None
    for row in rows:
        try:
            value = float(row.get(column, ""))
        except (TypeError, ValueError):
            continue
        if math.isfinite(value):
            return value
    return None


def benchmark_prices(
    environment: str, test_rows: list[dict[str, str]] | None
) -> tuple[float, float]:
    fallback = FALLBACK_BENCHMARKS[
        "calvano" if environment == "calvano" else "other"
    ]
    nash = first_finite(test_rows, "nash_price")
    monopoly = first_finite(test_rows, "monopoly_price")
    return (
        fallback[0] if nash is None else nash,
        fallback[1] if monopoly is None else monopoly,
    )


def parse_int(value: object, column: str, path: Path) -> int:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid {column}: {value!r} in {path}") from exc
    if not math.isfinite(number) or not number.is_integer():
        raise ValueError(f"invalid integer {column}: {value!r} in {path}")
    return int(number)


def parse_float(value: object, column: str, path: Path) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid {column}: {value!r} in {path}") from exc
    if not math.isfinite(number):
        raise ValueError(f"non-finite {column}: {number} in {path}")
    return number


def load_seed_distribution(
    path: Path, input_root: Path
) -> SeedDistribution | None:
    pair = infer_pair(path, input_root)
    if pair[0] != pair[1]:
        return None
    algorithm = ALGORITHM_NAMES[pair[0]]

    test_rows = read_test_metrics(path)
    environment = infer_environment(test_rows, path)
    nash_price, monopoly_price = benchmark_prices(environment, test_rows)

    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"empty joint distribution: {path}")

    required = {
        "seed",
        "action_index_agent0",
        "action_index_agent1",
        "price_agent0",
        "price_agent1",
        "count",
    }
    missing = required.difference(rows[0])
    if missing:
        raise ValueError(f"missing columns {sorted(missing)} in {path}")

    seeds = {parse_int(row["seed"], "seed", path) for row in rows}
    if len(seeds) != 1:
        raise ValueError(f"expected one seed in {path}, found {sorted(seeds)}")
    seed = next(iter(seeds))

    cells: dict[tuple[int, int], tuple[float, float, int]] = {}
    for row in rows:
        i0 = parse_int(row["action_index_agent0"], "action_index_agent0", path)
        i1 = parse_int(row["action_index_agent1"], "action_index_agent1", path)
        key = (i0, i1)
        if key in cells:
            raise ValueError(f"duplicate action pair {key} in {path}")
        p0 = parse_float(row["price_agent0"], "price_agent0", path)
        p1 = parse_float(row["price_agent1"], "price_agent1", path)
        count = parse_int(row["count"], "count", path)
        if count < 0:
            raise ValueError(f"negative count at {key} in {path}")
        cells[key] = (p0, p1, count)

    i0_values = sorted({key[0] for key in cells})
    i1_values = sorted({key[1] for key in cells})
    expected_cells = {(i0, i1) for i0 in i0_values for i1 in i1_values}
    if set(cells) != expected_cells:
        raise ValueError(f"joint action grid is incomplete in {path}")
    total_count = sum(cell[2] for cell in cells.values())
    if total_count <= 0:
        raise ValueError(f"joint distribution has zero total count in {path}")

    return SeedDistribution(
        environment=environment,
        algorithm=algorithm,
        seed=seed,
        path=path,
        nash_price=nash_price,
        monopoly_price=monopoly_price,
        total_count=total_count,
        cells=cells,
    )


def discover_seed_distributions(
    input_root: Path, output_root: Path
) -> tuple[list[SeedDistribution], int]:
    paths = sorted(
        path
        for path in input_root.rglob(JOINT_FILENAME)
        if output_root not in path.parents
    )
    if not paths:
        raise FileNotFoundError(f"No {JOINT_FILENAME} found below {input_root}")

    distributions: list[SeedDistribution] = []
    skipped_heterogeneous = 0
    seen: dict[tuple[str, str, int], Path] = {}
    errors: list[str] = []
    for path in paths:
        try:
            item = load_seed_distribution(path, input_root)
            if item is None:
                skipped_heterogeneous += 1
                continue
            key = (item.environment, item.algorithm, item.seed)
            if key in seen:
                raise ValueError(
                    f"duplicate {key}; first file was {seen[key]}"
                )
            seen[key] = path
            distributions.append(item)
        except Exception as exc:
            errors.append(f"{path}: {exc}")
    if errors:
        details = "\n".join(f"  - {message}" for message in errors)
        raise ValueError(
            "Some joint-distribution files were invalid. Nothing was plotted:\n"
            + details
        )
    if not distributions:
        raise ValueError("No valid homogeneous matchup was found.")
    return distributions, skipped_heterogeneous


def close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-12)


def aggregate_panel(items: Sequence[SeedDistribution]) -> PanelDistribution:
    first = items[0]
    keys = sorted(first.cells)
    price_by_i0: dict[int, float] = {}
    price_by_i1: dict[int, float] = {}
    counts_by_key = {key: 0 for key in keys}
    total_count = 0

    for item in items:
        if set(item.cells) != set(keys):
            raise ValueError(
                f"inconsistent action grid: {item.path} differs from {first.path}"
            )
        if not close(item.nash_price, first.nash_price) or not close(
            item.monopoly_price, first.monopoly_price
        ):
            raise ValueError(
                f"inconsistent price benchmarks in {item.environment}/"
                f"{item.algorithm}: {item.path}"
            )
        for key, (p0, p1, count) in item.cells.items():
            i0, i1 = key
            if i0 in price_by_i0 and not close(price_by_i0[i0], p0):
                raise ValueError(f"inconsistent agent-0 price grid in {item.path}")
            if i1 in price_by_i1 and not close(price_by_i1[i1], p1):
                raise ValueError(f"inconsistent agent-1 price grid in {item.path}")
            price_by_i0[i0] = p0
            price_by_i1[i1] = p1
            counts_by_key[key] += count
        total_count += item.total_count

    i0_values = np.asarray(sorted(price_by_i0), dtype=int)
    i1_values = np.asarray(sorted(price_by_i1), dtype=int)
    price0 = np.asarray([price_by_i0[index] for index in i0_values], dtype=float)
    price1 = np.asarray([price_by_i1[index] for index in i1_values], dtype=float)
    row0 = {index: col for col, index in enumerate(i0_values)}
    row1 = {index: row for row, index in enumerate(i1_values)}
    counts = np.zeros((i1_values.size, i0_values.size), dtype=np.int64)
    for (i0, i1), count in counts_by_key.items():
        counts[row1[i1], row0[i0]] = count
    probabilities = counts.astype(float) / float(total_count)

    return PanelDistribution(
        environment=first.environment,
        algorithm=first.algorithm,
        seeds=tuple(sorted(item.seed for item in items)),
        nash_price=first.nash_price,
        monopoly_price=first.monopoly_price,
        total_count=total_count,
        action0_indices=i0_values,
        action1_indices=i1_values,
        price0=price0,
        price1=price1,
        counts=counts,
        probabilities=probabilities,
    )


def aggregate_all(
    distributions: Sequence[SeedDistribution],
) -> dict[tuple[str, str], PanelDistribution]:
    grouped: dict[tuple[str, str], list[SeedDistribution]] = {}
    for item in distributions:
        grouped.setdefault((item.environment, item.algorithm), []).append(item)
    return {
        key: aggregate_panel(sorted(items, key=lambda item: item.seed))
        for key, items in grouped.items()
    }


def validate_counts(
    distributions: Sequence[SeedDistribution],
    panels: dict[tuple[str, str], PanelDistribution],
    expected_seeds: int,
    expected_timesteps: int,
    strict: bool,
) -> None:
    problems: list[str] = []
    for key, panel in sorted(panels.items()):
        if len(panel.seeds) != expected_seeds:
            problems.append(
                f"{key[0]}/{key[1]}: expected {expected_seeds} seeds, "
                f"found {len(panel.seeds)}"
            )
    for item in distributions:
        if item.total_count != expected_timesteps:
            problems.append(
                f"{item.environment}/{item.algorithm}/seed {item.seed}: "
                f"expected {expected_timesteps} timesteps, "
                f"found {item.total_count}"
            )
    for message in problems:
        print("[WARN] " + message)
    if strict and problems:
        raise ValueError("Seed/timestep validation failed; no outputs were written.")


def price_edges(centers: np.ndarray) -> np.ndarray:
    centers = np.asarray(centers, dtype=float)
    if centers.size == 1:
        width = max(abs(float(centers[0])) * 0.05, 0.05)
        return np.asarray([centers[0] - width, centers[0] + width])
    midpoints = 0.5 * (centers[:-1] + centers[1:])
    return np.concatenate(
        (
            [centers[0] - 0.5 * (centers[1] - centers[0])],
            midpoints,
            [centers[-1] + 0.5 * (centers[-1] - centers[-2])],
        )
    )


def environment_limits(
    panels: dict[tuple[str, str], PanelDistribution],
    environment: str,
    algorithms: Sequence[str],
) -> tuple[float, float, float, float]:
    selected = [
        panels[(environment, algorithm)]
        for algorithm in algorithms
        if (environment, algorithm) in panels
    ]
    # The paper figures use the discrete price grid's actual low/high choices
    # as the visible axis limits (rather than adding half a cell outside them).
    x_values = np.concatenate([panel.price0 for panel in selected])
    y_values = np.concatenate([panel.price1 for panel in selected])
    return (
        float(x_values.min()),
        float(x_values.max()),
        float(y_values.min()),
        float(y_values.max()),
    )


def panel_letters(index: int) -> str:
    return chr(ord("a") + index)


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.labelweight": "bold",
            "axes.titlesize": 11,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "xtick.major.width": 1.0,
            "ytick.major.width": 1.0,
            "axes.linewidth": 1.0,
        }
    )


def plot_heatmaps(
    panels: dict[tuple[str, str], PanelDistribution],
    environments: Sequence[str],
    algorithms: Sequence[str],
    output_png: Path,
    output_pdf: Path,
    vmin: float,
    vmax: float,
    horizontal_gap: float,
    dpi: int,
) -> None:
    if not (0 < vmin < vmax):
        raise ValueError("Require 0 < --vmin < --vmax.")
    if not np.isfinite(horizontal_gap) or horizontal_gap < 0:
        raise ValueError("--horizontal_gap must be a finite non-negative value.")
    configure_style()
    nrows, ncols = len(environments), len(algorithms)
    # Fixed axes positions reproduce the compact paper layout.  GridSpec plus
    # equal aspect previously centered tiny squares in oversized grid cells.
    figure_width = max(8.8, 3.0 * ncols)
    # A slightly shorter canvas keeps the environment rows visually connected
    # while preserving square heatmap panels.
    figure_height = max(3.8, 2.55 * nrows + 0.65)
    fig = plt.figure(figsize=(figure_width, figure_height))
    panel_width = 0.190 if ncols == 3 else min(0.25, 0.78 / ncols)
    panel_height = panel_width * figure_width / figure_height
    if ncols == 1:
        panel_lefts = [0.5 - panel_width / 2.0]
    else:
        occupied_width = ncols * panel_width + (ncols - 1) * horizontal_gap
        if occupied_width > 0.96:
            raise ValueError(
                "The panels plus --horizontal_gap are wider than the figure; "
                "reduce --horizontal_gap or the number of algorithms."
            )
        left_edge = 0.5 - occupied_width / 2.0
        panel_lefts = [
            left_edge + col * (panel_width + horizontal_gap)
            for col in range(ncols)
        ]
    top_of_first_row = 0.88
    bottom_of_last_row = 0.08
    if nrows == 1:
        row_bottoms = [0.5 * (top_of_first_row + bottom_of_last_row - panel_height)]
    else:
        pitch = (
            top_of_first_row - panel_height - bottom_of_last_row
        ) / (nrows - 1)
        row_bottoms = [
            top_of_first_row - panel_height - row * pitch
            for row in range(nrows)
        ]
    color_axis = fig.add_axes([0.11, 0.955, 0.78, 0.012])
    axes: list[list[plt.Axes]] = []
    norm = LogNorm(vmin=vmin, vmax=vmax, clip=True)
    cmap = plt.get_cmap("Reds").copy()
    cmap.set_bad("white")
    cmap.set_under("white")
    mappable = None

    for row, environment in enumerate(environments):
        row_axes: list[plt.Axes] = []
        limits = environment_limits(panels, environment, algorithms)
        for col, algorithm in enumerate(algorithms):
            axis = fig.add_axes(
                [panel_lefts[col], row_bottoms[row], panel_width, panel_height]
            )
            row_axes.append(axis)
            panel = panels.get((environment, algorithm))
            if panel is None:
                axis.set_axis_off()
                axis.text(
                    0.5,
                    0.5,
                    "No data",
                    transform=axis.transAxes,
                    ha="center",
                    va="center",
                    color="0.45",
                )
                axis.set_title(algorithm, fontweight="bold", pad=5)
                continue

            masked = np.ma.masked_less_equal(panel.probabilities, 0.0)
            mappable = axis.pcolormesh(
                price_edges(panel.price0),
                price_edges(panel.price1),
                masked,
                cmap=cmap,
                norm=norm,
                shading="flat",
                rasterized=False,
            )
            axis.scatter(
                panel.nash_price,
                panel.nash_price,
                color="blue",
                s=40,
                marker="o",
                edgecolors="none",
                zorder=4,
            )
            x_span = limits[1] - limits[0]
            y_span = limits[3] - limits[2]
            axis.text(
                panel.nash_price + 0.018 * x_span,
                panel.nash_price + 0.018 * y_span,
                "Nash",
                color="blue",
                fontsize=9,
                fontweight="bold",
                ha="left",
                va="center",
                clip_on=True,
                zorder=5,
            )
            axis.scatter(
                panel.monopoly_price,
                panel.monopoly_price,
                marker="x",
                color="black",
                s=40,
                linewidths=1.2,
                zorder=4,
            )
            axis.text(
                panel.monopoly_price - 0.018 * x_span,
                panel.monopoly_price - 0.018 * y_span,
                "Monopoly",
                ha="right",
                va="top",
                color="black",
                fontsize=9,
                fontweight="bold",
                clip_on=True,
                zorder=5,
            )
            axis.set_xlim(limits[0], limits[1])
            axis.set_ylim(limits[2], limits[3])
            axis.set_aspect("equal", adjustable="box")
            axis.xaxis.set_major_locator(MaxNLocator(4))
            axis.yaxis.set_major_locator(MaxNLocator(4))
            axis.set_xlabel("Agent 0 Price", labelpad=3)
            if col == 0:
                axis.set_ylabel("Agent 1 Price", labelpad=4)
            else:
                axis.tick_params(labelleft=False)
            axis.set_title(algorithm, fontweight="bold", pad=5)
            for tick in axis.get_xticklabels() + axis.get_yticklabels():
                tick.set_fontweight("bold")
            for spine in axis.spines.values():
                spine.set_linewidth(1.0)
        axes.append(row_axes)

    if mappable is None:
        raise ValueError("No requested environment/algorithm panel had data.")
    colorbar = fig.colorbar(
        mappable, cax=color_axis, orientation="horizontal"
    )
    colorbar.set_label(
        "Occurrence Ratio", fontsize=9, fontweight="bold", labelpad=2
    )
    color_axis.xaxis.set_ticks_position("bottom")
    color_axis.xaxis.set_label_position("bottom")
    color_axis.tick_params(labelsize=8, pad=1, width=0.9)
    for tick in color_axis.get_xticklabels():
        tick.set_fontweight("bold")

    fig.canvas.draw()
    for row, (environment, row_axes) in enumerate(zip(environments, axes)):
        visible = [axis for axis in row_axes if axis.axison]
        left = min(axis.get_position().x0 for axis in visible)
        right = max(axis.get_position().x1 for axis in visible)
        bottom = min(axis.get_position().y0 for axis in visible)
        caption = (
            f"({panel_letters(row)}) "
            f"{ENVIRONMENT_LABELS.get(environment, environment.capitalize())}"
        )
        fig.text(
            0.5 * (left + right),
            bottom - 0.045,
            caption,
            ha="center",
            va="top",
            fontsize=11,
            fontweight="bold",
        )

    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=dpi, facecolor="white")
    fig.savefig(output_pdf, facecolor="white")
    plt.close(fig)


def write_aggregated_csv(
    panels: dict[tuple[str, str], PanelDistribution], output: Path
) -> None:
    fields = [
        "environment",
        "algorithm",
        "n_seeds",
        "total_test_timesteps",
        "nash_price",
        "monopoly_price",
        "action_index_agent0",
        "action_index_agent1",
        "price_agent0",
        "price_agent1",
        "count",
        "probability",
    ]
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for (environment, algorithm), panel in sorted(panels.items()):
            for row, i1 in enumerate(panel.action1_indices):
                for col, i0 in enumerate(panel.action0_indices):
                    writer.writerow(
                        {
                            "environment": environment,
                            "algorithm": algorithm,
                            "n_seeds": len(panel.seeds),
                            "total_test_timesteps": panel.total_count,
                            "nash_price": format(panel.nash_price, ".17g"),
                            "monopoly_price": format(
                                panel.monopoly_price, ".17g"
                            ),
                            "action_index_agent0": int(i0),
                            "action_index_agent1": int(i1),
                            "price_agent0": format(
                                float(panel.price0[col]), ".17g"
                            ),
                            "price_agent1": format(
                                float(panel.price1[row]), ".17g"
                            ),
                            "count": int(panel.counts[row, col]),
                            "probability": format(
                                float(panel.probabilities[row, col]), ".17g"
                            ),
                        }
                    )


def ordered_environments(
    found: Iterable[str], requested: Sequence[str] | None
) -> list[str]:
    found_set = set(found)
    if requested:
        result = [value.strip().lower() for value in requested if value.strip()]
        missing = [value for value in result if value not in found_set]
        if missing:
            raise ValueError(f"No homogeneous data for environments: {missing}")
        return result
    standard = [name for name in ENVIRONMENT_ORDER if name in found_set]
    return standard + sorted(found_set.difference(standard))


def validate_requested_panels(
    panels: dict[tuple[str, str], PanelDistribution],
    environments: Sequence[str],
    algorithms: Sequence[str],
    strict: bool,
) -> None:
    missing = [
        (environment, algorithm)
        for environment in environments
        for algorithm in algorithms
        if (environment, algorithm) not in panels
    ]
    for environment, algorithm in missing:
        print(f"[WARN] missing homogeneous panel: {environment}/{algorithm}")
    if strict and missing:
        raise ValueError(
            "Requested environment/algorithm panels are incomplete; "
            "no outputs were written."
        )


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
        else input_root / "aggregated_homogeneous_price_distributions"
    )
    algorithms = [value.strip().upper() for value in args.algorithms if value.strip()]
    unknown = [value for value in algorithms if value not in ALGORITHM_NAMES.values()]
    if unknown:
        raise ValueError(f"Unknown algorithms: {unknown}")
    if len(set(algorithms)) != len(algorithms):
        raise ValueError("--algorithms contains duplicates.")

    distributions, skipped = discover_seed_distributions(
        input_root, output_root
    )
    selected = [
        item for item in distributions if item.algorithm in set(algorithms)
    ]
    if not selected:
        raise ValueError("No homogeneous data matched --algorithms.")
    panels = aggregate_all(selected)
    validate_counts(
        selected,
        panels,
        args.expected_seeds,
        args.expected_timesteps,
        args.strict,
    )
    environments = ordered_environments(
        (item.environment for item in selected), args.environments
    )
    panels = {
        key: value
        for key, value in panels.items()
        if key[0] in set(environments)
    }
    validate_requested_panels(panels, environments, algorithms, args.strict)

    output_root.mkdir(parents=True, exist_ok=True)
    csv_path = output_root / "homogeneous_joint_price_distribution_aggregated.csv"
    png_path = output_root / "homogeneous_joint_price_distribution.png"
    pdf_path = output_root / "homogeneous_joint_price_distribution.pdf"
    write_aggregated_csv(panels, csv_path)
    plot_heatmaps(
        panels,
        environments,
        algorithms,
        png_path,
        pdf_path,
        args.vmin,
        args.vmax,
        args.horizontal_gap,
        args.dpi,
    )
    print(
        f"[DONE] panels={len(panels)}, homogeneous seed files={len(selected)}, "
        f"skipped heterogeneous files={skipped}, output={output_root}"
    )


if __name__ == "__main__":
    main()
