#!/usr/bin/env python3
"""Plot population cross-play boxplots and summarize price dispersion.

Expected input layout::

    population_crossplay/
      calvano_DQN_population_crossplay/test_metrics.csv
      calvano_PPO_population_crossplay/test_metrics.csv
      calvano_PPO_DQN_population_crossplay/test_metrics.csv
      calvano_TQL_population_crossplay/test_metrics.csv
      calvano_TQL_PPO_population_crossplay/test_metrics.csv
      calvano_TQL_DQN_population_crossplay/test_metrics.csv
      edgeworth_.../test_metrics.csv
      simple_.../test_metrics.csv

For homogeneous matchups (DD, PP and TT), agent 0 and agent 1 values are
pooled into one box.  For heterogeneous matchups (PD, TP and TD), agent 0 and
agent 1 are plotted separately.  The mixed-matchup checkpoint convention is
PPO-DQN, TQL-PPO and TQL-DQN, respectively.
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
from matplotlib.cbook import boxplot_stats
import numpy as np


# Edit this once if you prefer not to pass --input_root in the terminal.
DEFAULT_INPUT_ROOT = Path(
    "results/crossplay"
)

ENVIRONMENTS = ("calvano", "simple", "edgeworth")
ENVIRONMENT_LABELS = {
    "calvano": "Logit",
    "simple": "Standard",
    "edgeworth": "Edgeworth",
}
ENVIRONMENT_OUTPUT_NAMES = {
    "calvano": "logit",
    "simple": "simple",
    "edgeworth": "edgeworth",
}
MATCHUPS = ("dd", "pp", "tt", "pd", "tp", "td")
MATCHUP_LABELS = {
    "dd": "DQN vs DQN",
    "pp": "PPO vs PPO",
    "tt": "TQL vs TQL",
    "pd": "PPO vs DQN",
    "tp": "TQL vs PPO",
    "td": "TQL vs DQN",
}
DIRECTORY_NAMES = {
    "dd": "{env}_DQN_population_crossplay",
    "pp": "{env}_PPO_population_crossplay",
    "tt": "{env}_TQL_population_crossplay",
    "pd": "{env}_PPO_DQN_population_crossplay",
    "tp": "{env}_TQL_PPO_population_crossplay",
    "td": "{env}_TQL_DQN_population_crossplay",
}

# (matchup, source agent, algorithm, label).  ``None`` means pool agent 0 and
# agent 1 for a homogeneous population.  A small gap separates matchups.
BOX_SPECS = (
    ("dd", None, "DQN", "DQN\n(DD)"),
    ("pp", None, "PPO", "PPO\n(PP)"),
    ("tt", None, "TQL", "TQL\n(TT)"),
    ("pd", 0, "PPO", "PPO\n(PD)"),
    ("pd", 1, "DQN", "DQN\n(PD)"),
    ("tp", 0, "TQL", "TQL\n(TP)"),
    ("tp", 1, "PPO", "PPO\n(TP)"),
    ("td", 0, "TQL", "TQL\n(TD)"),
    ("td", 1, "DQN", "DQN\n(TD)"),
)
BOX_POSITIONS = (1.0, 2.0, 3.0, 4.25, 4.85, 6.10, 6.70, 7.95, 8.55)
BOX_LABELS = (
    "DQN\n(DD)",
    "PPO\n(PP)",
    "TQL\n(TT)",
    "PPO\n(PD)",
    "DQN\n(PD)",
    "TQL\n(TP)",
    "PPO\n(TP)",
    "TQL\n(TD)",
    "DQN\n(TD)",
)
GROUP_SEPARATORS = (3.625, 5.475, 7.325)
REQUIRED_COLUMNS = {
    "seed",
    "collusion_agent0",
    "collusion_agent1",
    "rpdi_agent0",
    "rpdi_agent1",
    "dispersion_cv",
}


@dataclass(frozen=True)
class SeedRow:
    seed: int
    collusion_agent0: float
    collusion_agent1: float
    rpdi_agent0: float
    rpdi_agent1: float
    dispersion_cv: float


@dataclass(frozen=True)
class Series:
    environment: str
    matchup: str
    agent_role: str
    algorithm: str
    metric: str
    values: np.ndarray
    seeds: np.ndarray
    source_agents: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Draw population cross-play collusion/RPDI boxplots and export "
            "dispersion-CV statistics."
        )
    )
    parser.add_argument(
        "--input_root",
        type=Path,
        default=DEFAULT_INPUT_ROOT,
        help="Directory containing the 18 *_population_crossplay folders.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=None,
        help="Output directory (default: INPUT_ROOT/boxplot_summary).",
    )
    parser.add_argument("--expected_seeds", type=int, default=50)
    parser.add_argument("--dpi", type=int, default=400)
    parser.add_argument(
        "--collusion_ylim",
        nargs=2,
        type=float,
        metavar=("YMIN", "YMAX"),
        default=None,
        help="Fixed collusion y range. Default: one common data-driven range.",
    )
    parser.add_argument(
        "--rpdi_ylim",
        nargs=2,
        type=float,
        metavar=("YMIN", "YMAX"),
        default=None,
        help="Fixed RPDI y range. Default: one common data-driven range.",
    )
    parser.add_argument(
        "--showfliers",
        action="store_true",
        help="Show outlier markers. They are hidden by default.",
    )
    parser.add_argument(
        "--collusion_ytick_step",
        type=float,
        default=0.2,
        help="Collusion-axis tick interval and automatic-range rounding step.",
    )
    parser.add_argument(
        "--rpdi_ytick_step",
        type=float,
        default=0.2,
        help="RPDI-axis tick interval and automatic-range rounding step.",
    )
    return parser.parse_args()


def finite_float(value: str, *, column: str, path: Path) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {column!r} in {path}: {value!r}") from exc
    if not math.isfinite(result):
        raise ValueError(f"Non-finite {column!r} in {path}: {value!r}")
    return result


def read_test_metrics(path: Path, expected_seeds: int) -> list[SeedRow]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required file: {path}")
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        columns = set(reader.fieldnames or [])
        missing = REQUIRED_COLUMNS - columns
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")
        rows = [
            SeedRow(
                seed=int(row["seed"]),
                collusion_agent0=finite_float(
                    row["collusion_agent0"], column="collusion_agent0", path=path
                ),
                collusion_agent1=finite_float(
                    row["collusion_agent1"], column="collusion_agent1", path=path
                ),
                rpdi_agent0=finite_float(
                    row["rpdi_agent0"], column="rpdi_agent0", path=path
                ),
                rpdi_agent1=finite_float(
                    row["rpdi_agent1"], column="rpdi_agent1", path=path
                ),
                dispersion_cv=finite_float(
                    row["dispersion_cv"], column="dispersion_cv", path=path
                ),
            )
            for row in reader
        ]
    seeds = [row.seed for row in rows]
    if len(rows) != expected_seeds:
        raise ValueError(
            f"{path} contains {len(rows)} seed rows; expected {expected_seeds}."
        )
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"Duplicate seeds detected in {path}.")
    return sorted(rows, key=lambda row: row.seed)


def load_all(root: Path, expected_seeds: int) -> dict[tuple[str, str], list[SeedRow]]:
    datasets: dict[tuple[str, str], list[SeedRow]] = {}
    for environment in ENVIRONMENTS:
        for matchup in MATCHUPS:
            folder = DIRECTORY_NAMES[matchup].format(env=environment)
            path = root / folder / "test_metrics.csv"
            datasets[(environment, matchup)] = read_test_metrics(
                path, expected_seeds
            )
    return datasets


def values(rows: Iterable[SeedRow], name: str) -> np.ndarray:
    return np.asarray([getattr(row, name) for row in rows], dtype=float)


def build_metric_series(
    datasets: dict[tuple[str, str], list[SeedRow]], metric: str
) -> dict[str, list[Series]]:
    output: dict[str, list[Series]] = {}
    for environment in ENVIRONMENTS:
        env_series: list[Series] = []
        for matchup, source_agent, algorithm, _ in BOX_SPECS:
            rows = datasets[(environment, matchup)]
            seeds = np.asarray([row.seed for row in rows], dtype=int)
            if source_agent is None:
                series_values = np.concatenate(
                    [
                        values(rows, f"{metric}_agent0"),
                        values(rows, f"{metric}_agent1"),
                    ]
                )
                series_seeds = np.concatenate([seeds, seeds])
                source_agents = np.concatenate(
                    [
                        np.zeros(len(seeds), dtype=int),
                        np.ones(len(seeds), dtype=int),
                    ]
                )
                agent_role = "both agents (pooled)"
            else:
                series_values = values(rows, f"{metric}_agent{source_agent}")
                series_seeds = seeds
                source_agents = np.full(len(seeds), source_agent, dtype=int)
                agent_role = f"{algorithm} agent"
            env_series.append(
                Series(
                    environment=environment,
                    matchup=matchup,
                    agent_role=agent_role,
                    algorithm=algorithm,
                    metric=metric,
                    values=series_values,
                    seeds=series_seeds,
                    source_agents=source_agents,
                )
            )
        output[environment] = env_series
    return output


def prepared_stat(data: np.ndarray) -> dict[str, float | list[float]]:
    stat = boxplot_stats(data, whis=1.5)[0]
    return {
        "med": float(stat["med"]),
        "q1": float(stat["q1"]),
        "q3": float(stat["q3"]),
        "whislo": float(stat["whislo"]),
        "whishi": float(stat["whishi"]),
        "fliers": [float(value) for value in stat["fliers"]],
    }


def determine_y_axis(
    series_by_env: dict[str, list[Series]],
    requested_ylim: tuple[float, float] | list[float] | None,
    step: float,
    showfliers: bool,
) -> tuple[float, float, np.ndarray]:
    """Return one compact axis shared by all three environment panels.

    When outliers are hidden, only Tukey whiskers determine the visible range.
    This follows the reference plotting code and avoids reserving empty space
    for observations that are not drawn.
    """
    if not math.isfinite(step) or step <= 0:
        raise ValueError("y tick step must be positive and finite")

    all_series = [series for group in series_by_env.values() for series in group]
    if showfliers:
        visible_min = min(float(series.values.min()) for series in all_series)
        visible_max = max(float(series.values.max()) for series in all_series)
    else:
        stats = [prepared_stat(series.values) for series in all_series]
        visible_min = min(float(stat["whislo"]) for stat in stats)
        visible_max = max(float(stat["whishi"]) for stat in stats)

    if requested_ylim is not None:
        y_min, y_max = map(float, requested_ylim)
        if not (math.isfinite(y_min) and math.isfinite(y_max)) or y_min >= y_max:
            raise ValueError("requested y-axis limits must be finite and increasing")
        if visible_min < y_min or visible_max > y_max:
            raise ValueError(
                "requested y-axis clips the visible boxplot range "
                f"[{visible_min:.6g}, {visible_max:.6g}]"
            )
    else:
        span = max(visible_max - visible_min, step)
        margin = max(0.05 * span, 0.05 * step)
        y_min = math.floor((visible_min - margin) / step) * step
        y_max = math.ceil((visible_max + margin) / step) * step
        if math.isclose(y_min, y_max):
            y_max = y_min + step

    tick_count = int(math.floor((y_max - y_min) / step + 1e-9))
    ticks = y_min + np.arange(tick_count + 1, dtype=float) * step
    if ticks[-1] < y_max - 1e-9:
        ticks = np.append(ticks, y_max)
    return float(y_min), float(y_max), ticks


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "mathtext.fontset": "stix",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def plot_metric(
    series_by_env: dict[str, list[Series]],
    metric: str,
    ylabel: str,
    output_dir: Path,
    dpi: int,
    ylim: tuple[float, float] | None,
    ytick_step: float,
    showfliers: bool,
) -> tuple[float, float, np.ndarray]:
    configure_matplotlib()
    y_min, y_max, y_ticks = determine_y_axis(
        series_by_env, ylim, ytick_step, showfliers
    )
    stem = "delta" if metric == "collusion" else "rpdi"
    for environment in ENVIRONMENTS:
        figure, axis = plt.subplots(
            1, 1, figsize=(5.8, 3.65), constrained_layout=False
        )
        boxes = [series.values for series in series_by_env[environment]]
        axis.boxplot(
            boxes,
            positions=BOX_POSITIONS,
            widths=0.38,
            whis=1.5,
            patch_artist=True,
            showfliers=showfliers,
            manage_ticks=False,
            boxprops={"facecolor": "white", "edgecolor": "black", "linewidth": 0.9},
            whiskerprops={"color": "black", "linewidth": 0.9},
            capprops={"color": "black", "linewidth": 0.9},
            medianprops={"color": "red", "linewidth": 1.1},
            flierprops={
                "marker": "o",
                "markersize": 3,
                "markerfacecolor": "white",
                "markeredgecolor": "black",
                "markeredgewidth": 0.7,
            },
        )
        axis.set_title(ENVIRONMENT_LABELS[environment], pad=5)
        axis.set_xticks(BOX_POSITIONS, BOX_LABELS)
        axis.tick_params(axis="x", labelsize=7.7, pad=2)
        axis.set_xlim(0.4, 9.15)
        axis.set_ylim(y_min, y_max)
        axis.set_yticks(y_ticks)
        axis.grid(axis="y", color="0.72", linewidth=0.65)
        for separator in GROUP_SEPARATORS:
            axis.axvline(separator, color="0.84", linewidth=0.55, zorder=0)
        axis.set_axisbelow(True)
        axis.tick_params(direction="out", length=4, width=0.8)
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.8)
            spine.set_color("black")
        axis.set_ylabel(ylabel)
        figure.subplots_adjust(left=0.12, right=0.99, bottom=0.22, top=0.88)
        environment_name = ENVIRONMENT_OUTPUT_NAMES[environment]
        figure.savefig(
            output_dir / f"{environment_name}_crossplay_{stem}_boxplots.png",
            dpi=dpi,
            bbox_inches="tight",
            facecolor="white",
        )
        figure.savefig(
            output_dir / f"{environment_name}_crossplay_{stem}_boxplots.pdf",
            bbox_inches="tight",
            facecolor="white",
        )
        plt.close(figure)
    return y_min, y_max, y_ticks


def tex_number(value: float) -> str:
    return f"{value:.10g}"


def write_metric_tikz(
    path: Path,
    series: list[Series],
    environment: str,
    ylabel: str,
    axis_spec: tuple[float, float, np.ndarray],
    showfliers: bool,
) -> None:
    y_min, y_max, y_ticks = axis_spec
    tick_text = ",".join(tex_number(float(value)) for value in y_ticks)
    x_tick_text = ",".join(tex_number(position) for position in BOX_POSITIONS)
    x_tick_labels = ",".join(
        "{\\shortstack[c]{\\strut "
        + label.replace("\n", "\\\\\\strut ")
        + "}}"
        for label in BOX_LABELS
    )
    axis_options = rf"""\begin{{axis}}[
width=\linewidth,height=0.65\linewidth,
xmin=0.4,xmax=9.15,
ymin={tex_number(y_min)},ymax={tex_number(y_max)},
ytick={{{tick_text}}},
xtick={{{x_tick_text}}},
xticklabels={{{x_tick_labels}}},
x tick label style={{font=\scriptsize,align=center,anchor=north}},
tick pos=left,tick align=outside,tick style={{black,line width=0.5pt}},
ymajorgrids=true,grid style={{gray!40,line width=0.35pt}},
ylabel={{{ylabel}}},
ylabel style={{font=\small,at={{(axis description cs:-0.05,0.5)}},anchor=south}},
]"""
    metric_label = "delta" if series[0].metric == "collusion" else series[0].metric
    lines = [
        f"% {metric_label.upper()} panel for {ENVIRONMENT_LABELS[environment]}.",
        "% Embeddable TikZ fragment; no document preamble.",
        r"\begin{tikzpicture}",
        axis_options,
    ]
    for separator in GROUP_SEPARATORS:
        lines.append(
            "\\draw[gray!45,line width=0.4pt] "
            f"(axis cs:{tex_number(separator)},{tex_number(y_min)}) -- "
            f"(axis cs:{tex_number(separator)},{tex_number(y_max)});"
        )

    box_half_width = 0.225
    cap_half_width = 0.117
    for position, item in zip(BOX_POSITIONS, series):
        stat = prepared_stat(item.values)
        left = position - box_half_width
        right = position + box_half_width
        cap_left = position - cap_half_width
        cap_right = position + cap_half_width
        source_agent = (
            "None"
            if item.agent_role == "both agents (pooled)"
            else str(int(item.source_agents[0]))
        )
        lines.append(
            f"% {item.metric}; {item.matchup.upper()} agent={source_agent}; "
            f"n={item.values.size}"
        )
        lines.append(
            "\\draw[black,line width=0.55pt,fill=white] "
            f"(axis cs:{tex_number(left)},{tex_number(float(stat['q1']))}) "
            f"rectangle (axis cs:{tex_number(right)},{tex_number(float(stat['q3']))});"
        )
        lines.append(
            "\\draw[red,line width=0.75pt] "
            f"(axis cs:{tex_number(left)},{tex_number(float(stat['med']))}) -- "
            f"(axis cs:{tex_number(right)},{tex_number(float(stat['med']))});"
        )
        lines.append(
            "\\draw[black,line width=0.55pt] "
            f"(axis cs:{tex_number(position)},{tex_number(float(stat['whislo']))}) -- "
            f"(axis cs:{tex_number(position)},{tex_number(float(stat['q1']))});"
        )
        lines.append(
            "\\draw[black,line width=0.55pt] "
            f"(axis cs:{tex_number(position)},{tex_number(float(stat['q3']))}) -- "
            f"(axis cs:{tex_number(position)},{tex_number(float(stat['whishi']))});"
        )
        lines.append(
            "\\draw[black,line width=0.55pt] "
            f"(axis cs:{tex_number(cap_left)},{tex_number(float(stat['whislo']))}) -- "
            f"(axis cs:{tex_number(cap_right)},{tex_number(float(stat['whislo']))});"
        )
        lines.append(
            "\\draw[black,line width=0.55pt] "
            f"(axis cs:{tex_number(cap_left)},{tex_number(float(stat['whishi']))}) -- "
            f"(axis cs:{tex_number(cap_right)},{tex_number(float(stat['whishi']))});"
        )
        if showfliers:
            for value in stat["fliers"]:
                lines.append(
                    "\\filldraw[draw=black,fill=white,line width=0.4pt] "
                    f"(axis cs:{tex_number(position)},{tex_number(float(value))}) "
                    "circle[radius=0.7pt];"
                )
    lines.extend(
        [
            r"\end{axis}",
            r"\end{tikzpicture}",
        ]
    )
    tikz_text = "\n".join(lines) + "\n"
    forbidden_commands = ("boxplot prepared", "boxplot prepared position", "\\addplot")
    found = [command for command in forbidden_commands if command in tikz_text]
    if found:
        raise RuntimeError(
            "Refusing to write a legacy PGFPlots boxplot file; found: "
            + ", ".join(found)
        )
    path.write_text(tikz_text, encoding="utf-8")


def write_long_values(
    path: Path,
    collusion: dict[str, list[Series]],
    rpdi: dict[str, list[Series]],
) -> None:
    fieldnames = [
        "environment",
        "environment_label",
        "matchup",
        "scenario",
        "agent_role",
        "algorithm",
        "metric",
        "seed",
        "source_agent",
        "value",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for collection in (collusion, rpdi):
            for environment in ENVIRONMENTS:
                for series in collection[environment]:
                    for seed, source_agent, value in zip(
                        series.seeds, series.source_agents, series.values
                    ):
                        writer.writerow(
                            {
                                "environment": environment,
                                "environment_label": ENVIRONMENT_LABELS[environment],
                                "matchup": series.matchup,
                                "scenario": MATCHUP_LABELS[series.matchup],
                                "agent_role": series.agent_role,
                                "algorithm": series.algorithm,
                                "metric": series.metric,
                                "seed": int(seed),
                                "source_agent": (
                                    "" if int(source_agent) < 0 else int(source_agent)
                                ),
                                "value": f"{float(value):.12g}",
                            }
                        )


def dispersion_rows(
    datasets: dict[tuple[str, str], list[SeedRow]]
) -> list[dict[str, str | int | float]]:
    rows: list[dict[str, str | int | float]] = []
    for matchup in MATCHUPS:
        for environment in ENVIRONMENTS:
            data = values(datasets[(environment, matchup)], "dispersion_cv")
            rows.append(
                {
                    "environment": environment,
                    "environment_label": ENVIRONMENT_LABELS[environment],
                    "matchup": matchup,
                    "scenario": MATCHUP_LABELS[matchup],
                    "n_seeds": int(data.size),
                    "mean_cv": float(np.mean(data)),
                    "std_cv": float(np.std(data, ddof=1)),
                    "median_cv": float(np.median(data)),
                    "q25_cv": float(np.quantile(data, 0.25)),
                    "q75_cv": float(np.quantile(data, 0.75)),
                    "min_cv": float(np.min(data)),
                    "max_cv": float(np.max(data)),
                }
            )
    return rows


def write_dispersion_csv(path: Path, rows: list[dict[str, str | int | float]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_dispersion_tex(path: Path, rows: list[dict[str, str | int | float]]) -> None:
    lookup = {(row["matchup"], row["environment"]): row for row in rows}
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Price dispersion (CV) by algorithmic pairing and demand specification. Values are the mean and sample standard deviation across 50 independent training seeds.}",
        r"\label{tab:population-crossplay-dispersion}",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"& \multicolumn{2}{c}{Logit} & \multicolumn{2}{c}{Standard} & \multicolumn{2}{c}{Edgeworth} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
        r"Scenario & Mean CV & Std. CV & Mean CV & Std. CV & Mean CV & Std. CV \\",
        r"\midrule",
    ]
    for matchup in MATCHUPS:
        cells = [MATCHUP_LABELS[matchup]]
        for environment in ENVIRONMENTS:
            row = lookup[(matchup, environment)]
            cells.extend([f"{float(row['mean_cv']):.3f}", f"{float(row['std_cv']):.3f}"])
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def print_dispersion(rows: list[dict[str, str | int | float]]) -> None:
    lookup = {(row["matchup"], row["environment"]): row for row in rows}
    print("\nDispersion CV: mean (sample SD) across seeds")
    header = f"{'Scenario':<16}" + "".join(
        f"{ENVIRONMENT_LABELS[env]:>22}" for env in ENVIRONMENTS
    )
    print(header)
    for matchup in MATCHUPS:
        line = f"{MATCHUP_LABELS[matchup]:<16}"
        for environment in ENVIRONMENTS:
            row = lookup[(matchup, environment)]
            line += f"{float(row['mean_cv']):>10.3f} ({float(row['std_cv']):.3f})"
        print(line)


def main() -> None:
    args = parse_args()
    input_root = args.input_root.expanduser().resolve()
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else input_root / "boxplot_summary"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    datasets = load_all(input_root, args.expected_seeds)
    collusion = build_metric_series(datasets, "collusion")
    rpdi = build_metric_series(datasets, "rpdi")

    collusion_axis = plot_metric(
        collusion,
        "collusion",
        r"Collusion index $\Delta$",
        output_dir,
        args.dpi,
        args.collusion_ylim,
        args.collusion_ytick_step,
        args.showfliers,
    )
    rpdi_axis = plot_metric(
        rpdi,
        "rpdi",
        "RPDI",
        output_dir,
        args.dpi,
        args.rpdi_ylim,
        args.rpdi_ytick_step,
        args.showfliers,
    )
    for environment in ENVIRONMENTS:
        environment_name = ENVIRONMENT_OUTPUT_NAMES[environment]
        # Write both the descriptive filenames and the legacy filenames used by
        # existing Overleaf \input commands.  All aliases contain the same
        # explicit-\draw TikZ fragment (never ``boxplot prepared`` commands).
        delta_paths = (
            output_dir / f"{environment_name}_crossplay_delta_boxplots.tex",
            output_dir
            / f"collusion_index_population_crossplay_{environment_name}.tex",
        )
        rpdi_paths = (
            output_dir / f"{environment_name}_crossplay_rpdi_boxplots.tex",
            output_dir / f"rpdi_population_crossplay_{environment_name}.tex",
        )
        for path in delta_paths:
            write_metric_tikz(
                path,
                collusion[environment],
                environment,
                r"Collusion index $\Delta$",
                collusion_axis,
                args.showfliers,
            )
        for path in rpdi_paths:
            write_metric_tikz(
                path,
                rpdi[environment],
                environment,
                "RPDI",
                rpdi_axis,
                args.showfliers,
            )
    write_long_values(output_dir / "boxplot_values_long.csv", collusion, rpdi)

    dispersion = dispersion_rows(datasets)
    write_dispersion_csv(output_dir / "dispersion_cv_statistics.csv", dispersion)
    write_dispersion_tex(output_dir / "dispersion_cv_table.tex", dispersion)
    print_dispersion(dispersion)

    print(f"\n[DONE] Outputs written to: {output_dir}")
    print(f"Collusion shared y-axis: {collusion_axis[:2]}")
    print(f"RPDI shared y-axis: {rpdi_axis[:2]}")


if __name__ == "__main__":
    main()
