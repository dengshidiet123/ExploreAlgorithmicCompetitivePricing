#!/usr/bin/env python3
"""Plot robustness boxplots from PPO, DQN, PPO-DQN, and TQL summary CSVs.

For every available robustness family, the script creates one two-panel figure
matching the supplied paper style: RPDI on the left and Delta on the right.
Each figure is exported as a high-resolution PNG, an embeddable paired TikZ
fragment, and two single-panel fragments (_rpdi.tex and _collusion.tex).
TikZ fragments contain no document preamble: input them inside a paper figure.
In the paper preamble load pgfplots, the groupplots library, and the TikZ
calc/positioning libraries; use subcaption for subfigure layouts.
By default, each seed contributes one observation obtained by averaging
the two agents.  For PPO-DQN, ``--pd_mode separate`` instead draws PPO and DQN
as adjacent boxes at each parameter value.

The script accepts explicit CSV paths or discovers the usual filenames below
the local ``0_scripts/robustness_boxplots`` folder shown in the screenshots.
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


DEFAULT_ROOT = Path(
    "results/robustness"
)

PAIR_FOLDERS = {
    "PP": "PPO_robust_test",
    "DD": "DQN_robust_test",
    "PD": "PD_robust_test",
    "TT": "TQL_robust_test_1016",
}

SUMMARY_CANDIDATES = {
    "PP": ("ppo_test_metrics_summary.csv", "test_metrics_summary.csv"),
    "DD": ("dqn_test_metrics_summary.csv", "test_metrics_summary.csv"),
    "PD": ("pd_test_metrics_summary.csv", "test_metrics_summary.csv"),
    "TT": ("test_metrics_summary_tql_robustness.csv", "test_metrics_summary.csv"),
}


@dataclass(frozen=True)
class FamilySpec:
    key: str
    requested_test: str
    baseline: float
    values: tuple[float, ...]
    xlabel_png: str
    xlabel_tex: str
    filename: str


FAMILIES = {
    "PP": (
        FamilySpec("zeta", "xi", 0.1, (0.0, 0.1, 0.2, 0.3, 0.4),
                   r"$\zeta$", r"$\zeta$", "pp_zeta_boxplots"),
        FamilySpec("ppo_clip", "clip", 0.2, (0.1, 0.2, 0.3),
                   "PPO clip parameter", r"PPO clip parameter", "pp_clip_boxplots"),
        FamilySpec("ppo_lr", "lr", 0.0002, (0.0001, 0.0002, 0.0004),
                   "PPO learning rate", r"PPO learning rate", "pp_lr_boxplots"),
    ),
    "DD": (
        FamilySpec("zeta", "xi", 0.1, (0.0, 0.1, 0.2, 0.3, 0.4),
                   r"$\zeta$", r"$\zeta$", "dd_zeta_boxplots"),
        FamilySpec("dqn_lr", "lr", 0.001, (0.0005, 0.001, 0.002),
                   "DQN learning rate", r"DQN learning rate", "dd_lr_boxplots"),
    ),
    "PD": (
        FamilySpec("zeta", "xi", 0.1, (0.0, 0.1, 0.2, 0.3, 0.4),
                   r"$\zeta$", r"$\zeta$", "pd_zeta_boxplots"),
        FamilySpec("ppo_clip", "clip", 0.2, (0.1, 0.2, 0.3),
                   "PPO clip parameter", r"PPO clip parameter", "pd_clip_boxplots"),
        FamilySpec("ppo_lr", "ppo_lr", 0.0002, (0.0001, 0.0002, 0.0004),
                   "PPO learning rate", r"PPO learning rate", "pd_ppo_lr_boxplots"),
        FamilySpec("dqn_lr", "dqn_lr", 0.001, (0.0005, 0.001, 0.003),
                   "DQN learning rate", r"DQN learning rate", "pd_dqn_lr_boxplots"),
    ),
    "TT": (
        FamilySpec("zeta", "xi", 0.1, (0.0, 0.1, 0.2, 0.3, 0.4),
                   r"$\zeta$", r"$\zeta$", "tt_zeta_boxplots"),
        FamilySpec("beta", "beta", 4e-6, (2e-6, 3e-6, 4e-6, 5e-6, 6e-6),
                   r"$\beta$", r"$\beta$", "tt_beta_boxplots"),
    ),
}

PAIR_TITLES = {
    "PP": "PPO vs PPO",
    "DD": "DQN vs DQN",
    "PD": "PPO vs DQN",
    "TT": "TQL vs TQL",
}


@dataclass(frozen=True)
class Series:
    position: float
    label: str
    values: np.ndarray
    color: str
    algorithm: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create RPDI/Delta robustness boxplots as PNG and TikZ."
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--ppo_csv", type=Path, default=None)
    parser.add_argument("--dqn_csv", type=Path, default=None)
    parser.add_argument("--pd_csv", type=Path, default=None)
    parser.add_argument("--tql_csv", type=Path, default=None)
    family_choices = tuple(
        f"{pair.lower()}_{family.key}"
        for pair in ("PP", "DD", "PD", "TT")
        for family in FAMILIES[pair]
    )
    parser.add_argument(
        "--only", nargs="+", choices=family_choices,
        default=("tt_zeta", "tt_beta"),
        help=(
            "Generate only the selected family or families. By default, create "
            "the two remaining TQL-vs-TQL figures: tt_zeta and tt_beta."
        ),
    )
    parser.add_argument(
        "--output_dir", type=Path, default=None,
        help="Default: ROOT (the 0_scripts/robustness_boxplots folder).",
    )
    parser.add_argument("--expected_seeds", type=int, default=50)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument(
        "--pd_mode", choices=("mean", "separate"), default="mean",
        help="For PPO-DQN: one seed-level mean box or separate PPO/DQN boxes.",
    )
    parser.add_argument(
        "--show_fliers", action="store_true",
        help="Show Tukey outliers; hidden by default to match the reference figure.",
    )
    parser.add_argument(
        "--include_title", action="store_true",
        help="Add an in-figure title; omitted by default to match the paper figure.",
    )
    return parser.parse_args()


def resolve_summary(root: Path, explicit: Path | None, pair: str) -> Path:
    if explicit is not None:
        path = explicit.expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"{pair} summary not found: {path}")
        return path
    folder = root / PAIR_FOLDERS[pair]
    for filename in SUMMARY_CANDIDATES[pair]:
        candidate = folder / filename
        if candidate.is_file():
            return candidate.resolve()
    candidates = sorted(folder.glob("*metrics_summary*.csv")) if folder.is_dir() else []
    if len(candidates) == 1:
        return candidates[0].resolve()
    expected = ", ".join(SUMMARY_CANDIDATES[pair])
    raise FileNotFoundError(
        f"Could not resolve {pair} summary below {folder}. Expected {expected}; "
        f"or pass the explicit --{ {'PP':'ppo','DD':'dqn','PD':'pd','TT':'tql'}[pair] }_csv path."
    )


def load_rows(path: Path, pair: str) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        rows = [
            {str(key).strip(): (value or "").strip() for key, value in row.items()}
            for row in reader
        ]
    if not rows:
        raise ValueError(f"{pair}: empty summary CSV: {path}")
    required = {
        "seed", "requested_test", "collusion_agent0", "collusion_agent1",
        "rpdi_agent0", "rpdi_agent1",
    }
    missing = sorted(required - rows[0].keys())
    if missing:
        raise ValueError(f"{pair}: missing columns in {path}: {', '.join(missing)}")
    return rows


def finite(row: dict[str, str], field: str, context: str) -> float:
    try:
        value = float(row[field])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{context}: invalid or missing {field!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"{context}: non-finite {field}={value}")
    return value


def row_parameter(row: dict[str, str], family: FamilySpec, context: str) -> float:
    test = row["requested_test"].strip().lower()
    if test == "base":
        return family.baseline
    if family.key == "zeta":
        if test not in {"xi", "zeta"}:
            raise KeyError
        field = "zeta" if row.get("zeta", "") else "xi"
        return finite(row, field, context)
    if test != family.requested_test:
        raise KeyError
    return finite(row, family.key, context)


def select_family_rows(
    rows: Sequence[dict[str, str]], pair: str, family: FamilySpec,
    expected_seeds: int,
) -> dict[float, list[dict[str, str]]]:
    grouped: dict[float, list[dict[str, str]]] = {value: [] for value in family.values}
    for row in rows:
        context = f"{pair}/seed={row.get('seed', '?')}"
        try:
            value = row_parameter(row, family, context)
        except KeyError:
            continue
        target = next(
            (candidate for candidate in family.values
             if math.isclose(value, candidate, rel_tol=1e-9, abs_tol=1e-12)),
            None,
        )
        if target is None:
            raise ValueError(
                f"{context}: unexpected {family.key}={value}; "
                f"expected one of {family.values}"
            )
        grouped[target].append(row)

    for value, selected in grouped.items():
        seeds = [int(finite(row, "seed", f"{pair}/{family.key}={value}")) for row in selected]
        if len(seeds) != expected_seeds or len(set(seeds)) != expected_seeds:
            raise ValueError(
                f"{pair}/{family.key}={value:g}: expected {expected_seeds} unique "
                f"seeds, found {len(set(seeds))} unique rows ({len(seeds)} total)."
            )
    return grouped


def metric_value(row: dict[str, str], metric: str, agent: int | None) -> float:
    prefix = "collusion" if metric == "delta" else "rpdi"
    if agent is not None:
        return finite(row, f"{prefix}_agent{agent}", f"seed={row.get('seed')}")
    return 0.5 * (
        finite(row, f"{prefix}_agent0", f"seed={row.get('seed')}")
        + finite(row, f"{prefix}_agent1", f"seed={row.get('seed')}")
    )


def value_label(value: float) -> str:
    if value == 0:
        return "0"
    if abs(value) < 0.01:
        return f"{value:.4g}"
    return f"{value:g}"


def build_series(
    grouped: dict[float, list[dict[str, str]]], pair: str, metric: str,
    pd_mode: str,
) -> list[Series]:
    result: list[Series] = []
    for index, (parameter, rows) in enumerate(grouped.items(), start=1):
        if pair == "PD" and pd_mode == "separate":
            result.append(Series(
                position=index - 0.18,
                label=value_label(parameter),
                values=np.asarray([metric_value(row, metric, 0) for row in rows]),
                color="#D9EAF7",
                algorithm="PPO",
            ))
            result.append(Series(
                position=index + 0.18,
                label=value_label(parameter),
                values=np.asarray([metric_value(row, metric, 1) for row in rows]),
                color="#F3DFC2",
                algorithm="DQN",
            ))
        else:
            result.append(Series(
                position=float(index),
                label=value_label(parameter),
                values=np.asarray([metric_value(row, metric, None) for row in rows]),
                color="white",
                algorithm="Mean",
            ))
    return result


def tukey(values: np.ndarray) -> dict[str, float | list[float]]:
    values = np.sort(np.asarray(values, dtype=float))
    q1, median, q3 = np.percentile(values, [25, 50, 75], method="linear")
    iqr = q3 - q1
    low_limit, high_limit = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    inside = values[(values >= low_limit) & (values <= high_limit)]
    outliers = values[(values < inside[0]) | (values > inside[-1])]
    return {
        "q1": float(q1), "median": float(median), "q3": float(q3),
        "low": float(inside[0]), "high": float(inside[-1]),
        "outliers": [float(value) for value in outliers],
    }


def limits(series: Sequence[Series]) -> tuple[float, float, np.ndarray]:
    values = np.concatenate([item.values for item in series])
    raw_min, raw_max = float(values.min()), float(values.max())
    span = max(raw_max - raw_min, 0.1)
    margin = max(0.08 * span, 0.03)
    low, high = raw_min - margin, raw_max + margin
    step_candidates = np.asarray([0.05, 0.1, 0.2, 0.25, 0.5, 1.0])
    desired = max((high - low) / 4.0, 1e-12)
    step = float(step_candidates[np.searchsorted(step_candidates, desired, side="left")])
    low = math.floor(low / step) * step
    high = math.ceil(high / step) * step
    if math.isclose(low, high):
        high = low + step
    ticks = np.arange(low, high + 0.5 * step, step)
    return low, high, ticks


def configure_matplotlib() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 10,
        "axes.labelsize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
    })


def plot_panel(axis, series: Sequence[Series], ylabel: str, xlabel: str,
               show_fliers: bool, pd_separate: bool) -> None:
    low, high, ticks = limits(series)
    artists = axis.boxplot(
        [item.values for item in series],
        positions=[item.position for item in series],
        widths=0.30 if pd_separate else 0.45,
        whis=1.5,
        patch_artist=True,
        showfliers=show_fliers,
        boxprops={"edgecolor": "black", "linewidth": 0.9},
        whiskerprops={"color": "black", "linewidth": 0.9},
        capprops={"color": "black", "linewidth": 0.9},
        medianprops={"color": "red", "linewidth": 1.15},
        flierprops={"marker": "o", "markersize": 2.8,
                    "markerfacecolor": "white", "markeredgecolor": "black"},
    )
    for patch, item in zip(artists["boxes"], series):
        patch.set_facecolor(item.color)
    values = sorted({round(item.position) for item in series})
    labels = []
    for position in values:
        labels.append(next(item.label for item in series if round(item.position) == position))
    axis.set_xticks(values, labels, rotation=45, ha="right")
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    axis.set_ylim(low, high)
    axis.set_yticks(ticks)
    axis.grid(axis="y", color="0.78", linewidth=0.65)
    axis.set_axisbelow(True)
    # Keep the complete rectangular frame, but place ticks only at the bottom
    # and left.  This avoids the short protruding marks on the top/right frame.
    axis.tick_params(
        axis="both", which="both", direction="out", length=4, width=0.8,
        bottom=True, left=True, top=False, right=False,
    )
    for spine in axis.spines.values():
        spine.set_color("black")
        spine.set_linewidth(0.8)
    if pd_separate:
        from matplotlib.patches import Patch
        axis.legend(
            handles=[Patch(facecolor="#D9EAF7", edgecolor="0.25", label="PPO"),
                     Patch(facecolor="#F3DFC2", edgecolor="0.25", label="DQN")],
            loc="best", frameon=False, fontsize=8,
        )


def write_png(
    rpdi: Sequence[Series], delta: Sequence[Series], title: str,
    xlabel: str, output: Path, dpi: int, show_fliers: bool, pd_separate: bool,
    include_title: bool,
) -> None:
    configure_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.35))
    plot_panel(axes[0], rpdi, "RPDI", xlabel, show_fliers, pd_separate)
    plot_panel(axes[1], delta, r"$\Delta$", xlabel, show_fliers, pd_separate)
    if include_title:
        fig.suptitle(title, fontsize=11, fontweight="bold", y=1.01)
    fig.tight_layout(w_pad=2.3)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fmt(value: float) -> str:
    return f"{value:.12g}"


def tex_escape(text: str) -> str:
    replacements = {"&": r"\&", "%": r"\%", "#": r"\#", "_": r"\_"}
    return "".join(replacements.get(character, character) for character in text)


def tikz_panel(
    series: Sequence[Series], metric: str, xlabel_tex: str,
    show_fliers: bool, pd_separate: bool, group_name: str,
    grouped: bool = True,
) -> list[str]:
    low, high, ticks = limits(series)
    positions = sorted({round(item.position) for item in series})
    labels = [next(item.label for item in series if round(item.position) == p)
              for p in positions]
    lines = [
        r"\nextgroupplot[" if grouped else r"\begin{axis}[",
        f"name={{{group_name}}},",
        (r"width=0.42\linewidth,height=0.30\linewidth," if grouped
         else r"width=0.90\linewidth,height=0.64\linewidth,"),
        f"xmin=0.45,xmax={fmt(max(positions)+0.55)},",
        f"ymin={fmt(low)},ymax={fmt(high)},",
        "ytick={" + ",".join(fmt(v) for v in ticks) + "},",
        "xtick={" + ",".join(fmt(v) for v in positions) + "},",
        "xticklabels={" + ",".join("{" + tex_escape(v) + "}" for v in labels) + "},",
        r"x tick label style={rotate=45,anchor=east,font=\scriptsize},",
        r"tick pos=left,tick align=outside,tick style={black,line width=0.5pt},",
        r"ymajorgrids=true,grid style={gray!40,line width=0.35pt},",
        f"xlabel={{{xlabel_tex}}},",
        r"xlabel style={font=\small},",
        (r"ylabel={RPDI}," if metric == "rpdi" else r"ylabel={$\Delta$},"),
        r"ylabel style={font=\small},axis line style={black,line width=0.5pt},",
        r"]",
    ]
    half_width = 0.15 if pd_separate else 0.225
    cap = half_width * 0.52
    for item in series:
        stats = tukey(item.values)
        x = item.position
        fill = "blue!15" if item.algorithm == "PPO" else (
            "orange!20" if item.algorithm == "DQN" else "white"
        )
        lines.extend([
            f"% {metric}; {item.algorithm}; n={item.values.size}",
            f"\\draw[black,line width=0.55pt,fill={fill}] "
            f"(axis cs:{fmt(x-half_width)},{fmt(float(stats['q1']))}) rectangle "
            f"(axis cs:{fmt(x+half_width)},{fmt(float(stats['q3']))});",
            f"\\draw[red,line width=0.75pt] "
            f"(axis cs:{fmt(x-half_width)},{fmt(float(stats['median']))}) -- "
            f"(axis cs:{fmt(x+half_width)},{fmt(float(stats['median']))});",
            f"\\draw[black,line width=0.55pt] "
            f"(axis cs:{fmt(x)},{fmt(float(stats['low']))}) -- "
            f"(axis cs:{fmt(x)},{fmt(float(stats['q1']))});",
            f"\\draw[black,line width=0.55pt] "
            f"(axis cs:{fmt(x)},{fmt(float(stats['q3']))}) -- "
            f"(axis cs:{fmt(x)},{fmt(float(stats['high']))});",
            f"\\draw[black,line width=0.55pt] "
            f"(axis cs:{fmt(x-cap)},{fmt(float(stats['low']))}) -- "
            f"(axis cs:{fmt(x+cap)},{fmt(float(stats['low']))});",
            f"\\draw[black,line width=0.55pt] "
            f"(axis cs:{fmt(x-cap)},{fmt(float(stats['high']))}) -- "
            f"(axis cs:{fmt(x+cap)},{fmt(float(stats['high']))});",
        ])
        if show_fliers:
            for outlier in stats["outliers"]:
                lines.append(
                    f"\\draw[black,fill=white,line width=0.4pt] "
                    f"(axis cs:{fmt(x)},{fmt(float(outlier))}) circle[radius=0.8pt];"
                )
    return lines


def write_tikz_single(
    series: Sequence[Series], metric: str, xlabel_tex: str,
    output: Path, show_fliers: bool, pd_separate: bool,
) -> None:
    lines = [r"% Embeddable single-panel TikZ fragment; no document preamble.",
             r"\begin{tikzpicture}", r"\scriptsize"]
    lines.extend(tikz_panel(series, metric, xlabel_tex, show_fliers,
                            pd_separate, metric, grouped=False))
    if pd_separate:
        lines.extend([
            r"\addlegendimage{area legend,fill=blue!15,draw=black!70}",
            r"\addlegendentry{PPO}",
            r"\addlegendimage{area legend,fill=orange!20,draw=black!70}",
            r"\addlegendentry{DQN}",
        ])
    lines.extend([r"\end{axis}", r"\end{tikzpicture}", ""])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")


def write_tikz(
    rpdi: Sequence[Series], delta: Sequence[Series], title: str,
    xlabel_tex: str, output: Path, show_fliers: bool, pd_separate: bool,
    include_title: bool,
) -> None:
    lines = [
        r"% Embeddable paired TikZ fragment; no document preamble.",
        r"% Preamble: pgfplots; pgfplots library groupplots; TikZ libraries calc,positioning.",
        r"\begin{tikzpicture}",
        r"\begin{groupplot}[group style={group size=2 by 1,horizontal sep=0.10\linewidth}]",
    ]
    lines.extend(tikz_panel(rpdi, "rpdi", xlabel_tex, show_fliers, pd_separate, "rpdi"))
    lines.extend(tikz_panel(delta, "delta", xlabel_tex, show_fliers, pd_separate, "delta"))
    lines.append(r"\end{groupplot}")
    if include_title:
        lines.append(
            f"\\node[font=\\small\\bfseries] at "
            f"($(rpdi.north)!0.5!(delta.north)+(0,0.45cm)$) "
            f"{{{tex_escape(title)}}};"
        )
    if pd_separate:
        lines.extend([
            r"\matrix[draw=none,below=2mm of $(rpdi.south)!0.5!(delta.south)$,",
            r"column sep=3mm,font=\scriptsize] {",
            r"\filldraw[fill=blue!15,draw=black!70] (0,0) rectangle (0.28,0.16); & PPO &",
            r"\filldraw[fill=orange!20,draw=black!70] (0,0) rectangle (0.28,0.16); & DQN \\;",
            r"};",
        ])
    lines.extend([r"\end{tikzpicture}", ""])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")
    for metric, series, suffix in (("rpdi", rpdi, "rpdi"),
                                   ("delta", delta, "collusion")):
        write_tikz_single(series, metric, xlabel_tex,
                          output.with_name(f"{output.stem}_{suffix}.tex"),
                          show_fliers, pd_separate)


def main() -> None:
    args = parse_args()
    root = args.root.expanduser().resolve()
    output = (
        args.output_dir.expanduser().resolve()
        if args.output_dir else root
    )
    selected = [
        (pair, family)
        for pair in ("PP", "DD", "PD", "TT")
        for family in FAMILIES[pair]
        if args.only is None or f"{pair.lower()}_{family.key}" in args.only
    ]
    selected_pairs = tuple(dict.fromkeys(pair for pair, _ in selected))
    explicit = {
        "PP": args.ppo_csv,
        "DD": args.dqn_csv,
        "PD": args.pd_csv,
        "TT": args.tql_csv,
    }
    summaries = {
        pair: resolve_summary(root, explicit[pair], pair)
        for pair in selected_pairs
    }
    rows = {pair: load_rows(path, pair) for pair, path in summaries.items()}

    generated = 0
    for pair, family in selected:
        grouped = select_family_rows(rows[pair], pair, family, args.expected_seeds)
        pd_separate = pair == "PD" and args.pd_mode == "separate"
        rpdi = build_series(grouped, pair, "rpdi", args.pd_mode)
        delta = build_series(grouped, pair, "delta", args.pd_mode)
        title = f"{PAIR_TITLES[pair]} robustness: {family.key.replace('_', ' ')}"
        write_png(
            rpdi, delta, title, family.xlabel_png,
            output / f"{family.filename}.png", args.dpi,
            args.show_fliers, pd_separate, args.include_title,
        )
        write_tikz(
            rpdi, delta, title, family.xlabel_tex,
            output / f"{family.filename}.tex",
            args.show_fliers, pd_separate, args.include_title,
        )
        generated += 1
        print(f"[DONE] {pair}/{family.key}: {family.filename}.png + paired/single-panel .tex")
    print(f"[DONE] generated {generated} paired figures ({generated * 4} files) in {output}")


if __name__ == "__main__":
    main()
