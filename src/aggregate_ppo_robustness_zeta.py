#!/usr/bin/env python3
"""Aggregate PPO robustness-test ``test_metrics.csv`` files (zeta-compatible).

The script treats the headerless robustness ``run_list.csv`` as the source of
truth, recursively finds one ``test_metrics.csv`` for each listed run, checks
the configuration/seed, and writes one analysis-ready row per seed.

It supports both common layouts::

    INPUT_ROOT/RUN_NAME/test_metrics.csv
    INPUT_ROOT/RUN_NAME/RUN_NAME/test_metrics.csv

Only the Python standard library is required.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


RUN_LIST_COLUMNS = ("run_name", "test_kind", "requested_value", "seed", "tag")
RUN_NAME_RE = re.compile(r"^pp_cal_[a-z0-9]+_s(?P<seed>\d{2})$")

PREFERRED_METRIC_ORDER = (
    "seed",
    "diagnostic_seed",
    "test_seed",
    "env_type",
    "robustness_test",
    "zeta",
    "xi",
    "ppo_clip",
    "ppo_lr",
    "training_steps",
    "test_episodes",
    "test_timesteps",
    "representative_episode",
    "nash_price",
    "monopoly_price",
    "nash_profit",
    "monopoly_profit",
    "collusion_agent0",
    "collusion_agent1",
    "rpdi_agent0",
    "rpdi_agent1",
    "dispersion_cv",
)

NUMERIC_FIELDS = {
    "seed", "diagnostic_seed", "test_seed", "zeta", "xi", "ppo_clip", "ppo_lr",
    "training_steps", "test_episodes", "test_timesteps",
    "representative_episode", "nash_price", "monopoly_price", "nash_profit",
    "monopoly_profit", "collusion_agent0", "collusion_agent1",
    "rpdi_agent0", "rpdi_agent1", "dispersion_cv",
}


@dataclass(frozen=True)
class RunSpec:
    run_name: str
    test_kind: str
    requested_value: str
    seed: int
    tag: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Combine PPO robustness test_metrics.csv files into one CSV."
    )
    parser.add_argument(
        "--input_root", type=Path, default=Path("logs"),
        help="Directory recursively containing the per-run result folders.",
    )
    parser.add_argument(
        "--run_list", type=Path,
        default=Path("run_list_ppo_robustness_calvano.csv"),
        help="Headerless CSV: RUN_NAME,TEST_KIND,VALUE,SEED,TAG.",
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help="Output CSV. Default: INPUT_ROOT/test_metrics_summary.csv.",
    )
    parser.add_argument(
        "--expected_seeds", type=int, default=50,
        help="Expected seeds per condition; use 0 to disable this check.",
    )
    parser.add_argument(
        "--allow_missing", action="store_true",
        help="Write a partial summary if runs are missing or invalid.",
    )
    parser.add_argument(
        "--missing_report", type=Path, default=None,
        help="Optional path for missing/invalid-run details.",
    )
    return parser.parse_args()


def read_run_list(path: Path) -> list[RunSpec]:
    if not path.is_file():
        raise FileNotFoundError(f"Run list not found: {path}")

    runs: list[RunSpec] = []
    seen_names: set[str] = set()
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for line_number, raw in enumerate(csv.reader(handle), start=1):
            if not raw or all(not item.strip() for item in raw):
                continue
            row = [item.strip() for item in raw]
            if line_number == 1 and row[0].lower() in {"run_name", "job_name"}:
                continue
            if len(row) != 5:
                raise ValueError(
                    f"{path}:{line_number}: expected 5 columns, found {len(row)}"
                )
            run_name, test_kind, value, seed_text, tag = row
            if test_kind not in {"base", "zeta", "xi", "clip", "lr"}:
                raise ValueError(
                    f"{path}:{line_number}: unsupported test kind {test_kind!r}"
                )
            try:
                seed = int(seed_text)
            except ValueError as exc:
                raise ValueError(
                    f"{path}:{line_number}: invalid seed {seed_text!r}"
                ) from exc
            match = RUN_NAME_RE.fullmatch(run_name)
            if match is None:
                raise ValueError(
                    f"{path}:{line_number}: unexpected run name {run_name!r}"
                )
            if int(match.group("seed")) != seed:
                raise ValueError(
                    f"{path}:{line_number}: run-name seed and seed column disagree"
                )
            if run_name in seen_names:
                raise ValueError(f"Duplicate run name in {path}: {run_name}")
            seen_names.add(run_name)
            runs.append(RunSpec(run_name, test_kind, value, seed, tag))

    if not runs:
        raise ValueError(f"No runs found in {path}")
    return runs


def index_metric_files(input_root: Path, run_names: set[str]) -> dict[str, list[Path]]:
    """Map listed run names to recursively discovered test_metrics.csv files."""
    if not input_root.is_dir():
        raise NotADirectoryError(f"Input root not found: {input_root}")

    result: dict[str, list[Path]] = defaultdict(list)
    for path in input_root.rglob("test_metrics.csv"):
        if not path.is_file():
            continue
        # Search deepest first. This handles RUN/RUN/test_metrics.csv without
        # assuming how the cluster launcher configured OUTPUT_ROOT.
        matching_parts = [part for part in reversed(path.parent.parts) if part in run_names]
        if matching_parts:
            result[matching_parts[0]].append(path)
    return result


def choose_metric_file(run: RunSpec, candidates: list[Path]) -> Path:
    if not candidates:
        raise FileNotFoundError("test_metrics.csv not found")

    immediate = [path for path in candidates if path.parent.name == run.run_name]
    pool = immediate or candidates
    pool = sorted(pool, key=lambda path: (len(path.parts), str(path)))
    if len(pool) > 1:
        rendered = "; ".join(str(path) for path in pool)
        raise RuntimeError(f"multiple candidate files: {rendered}")
    return pool[0]


def read_single_metric_row(path: Path) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    if reader.fieldnames is None:
        raise ValueError("CSV has no header")
    if len(rows) != 1:
        raise ValueError(f"expected exactly 1 data row, found {len(rows)}")
    return {str(key).strip(): (value or "").strip() for key, value in rows[0].items()}


def as_float(value: str, field: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} is not numeric: {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"{field} is not finite: {value!r}")
    return number


def nearly_equal(left: str, right: str, tolerance: float = 1e-12) -> bool:
    return math.isclose(as_float(left, "left value"), as_float(right, "right value"),
                        rel_tol=1e-9, abs_tol=tolerance)


def condition_label(spec: RunSpec) -> str:
    if spec.test_kind == "base":
        return "base"
    return f"{spec.test_kind}={spec.requested_value}"


def equivalent_test_kind(csv_kind: str, requested_kind: str) -> bool:
    """Treat zeta and the older implementation name xi as aliases."""
    aliases = {"zeta": "price_bound", "xi": "price_bound"}
    return aliases.get(csv_kind, csv_kind) == aliases.get(requested_kind, requested_kind)


def mean_of(row: dict[str, str], field0: str, field1: str) -> str:
    left = as_float(row.get(field0, ""), field0)
    right = as_float(row.get(field1, ""), field1)
    return format((left + right) / 2.0, ".17g")


def validate_and_prepare(spec: RunSpec, source: Path, row: dict[str, str],
                         input_root: Path) -> dict[str, str]:
    required = {
        "seed", "env_type", "robustness_test", "ppo_clip", "ppo_lr",
        "collusion_agent0", "collusion_agent1", "rpdi_agent0", "rpdi_agent1",
        "dispersion_cv",
    }
    missing_fields = sorted(required - row.keys())
    if missing_fields:
        raise ValueError(f"missing fields: {', '.join(missing_fields)}")
    if "zeta" not in row and "xi" not in row:
        raise ValueError("missing price-bound field: expected 'zeta' or 'xi'")

    if int(as_float(row["seed"], "seed")) != spec.seed:
        raise ValueError(f"seed mismatch: run list={spec.seed}, CSV={row['seed']}")
    if row["env_type"].lower() != "calvano":
        raise ValueError(f"expected env_type=calvano, found {row['env_type']!r}")
    if not equivalent_test_kind(row["robustness_test"], spec.test_kind):
        raise ValueError(
            "robustness-test mismatch: "
            f"run list={spec.test_kind}, CSV={row['robustness_test']}"
        )

    price_bound_field = "zeta" if "zeta" in row else "xi"
    varied_field = {
        "zeta": price_bound_field,
        "xi": price_bound_field,
        "clip": "ppo_clip",
        "lr": "ppo_lr",
    }.get(spec.test_kind)
    if varied_field and not nearly_equal(row[varied_field], spec.requested_value):
        raise ValueError(
            f"{varied_field} mismatch: run list={spec.requested_value}, "
            f"CSV={row[varied_field]}"
        )

    for field in required & NUMERIC_FIELDS:
        as_float(row[field], field)
    as_float(row[price_bound_field], price_bound_field)

    prepared = {
        "run_name": spec.run_name,
        "condition": condition_label(spec),
        "condition_tag": spec.tag,
        "requested_test": spec.test_kind,
        "requested_value": spec.requested_value,
        "requested_seed": str(spec.seed),
        "source_file": os.path.relpath(source, input_root),
    }
    prepared.update(row)
    # Use the paper-facing parameter name in the combined file while retaining
    # any original xi column for traceability.
    prepared["zeta"] = row[price_bound_field]
    # In the experiment code, collusion_agent* is the normalized-profit Delta.
    prepared["delta_agent0"] = row["collusion_agent0"]
    prepared["delta_agent1"] = row["collusion_agent1"]
    prepared["delta_mean"] = mean_of(row, "collusion_agent0", "collusion_agent1")
    prepared["rpdi_mean"] = mean_of(row, "rpdi_agent0", "rpdi_agent1")
    return prepared


def output_fields(rows: list[dict[str, str]]) -> list[str]:
    metadata = [
        "run_name", "condition", "condition_tag", "requested_test",
        "requested_value", "requested_seed", "source_file",
    ]
    derived = ["delta_agent0", "delta_agent1", "delta_mean", "rpdi_mean"]
    discovered = {field for row in rows for field in row}
    ordered_metrics = [field for field in PREFERRED_METRIC_ORDER if field in discovered]
    used = set(metadata + ordered_metrics + derived)
    remainder = sorted(discovered - used)
    return metadata + ordered_metrics + derived + remainder


def write_csv(path: Path, rows: Iterable[dict[str, str]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def main() -> int:
    args = parse_args()
    input_root = args.input_root.expanduser().resolve()
    run_list = args.run_list.expanduser().resolve()
    output = (args.output or (input_root / "test_metrics_summary.csv")).expanduser().resolve()
    missing_report = (
        args.missing_report.expanduser().resolve()
        if args.missing_report
        else output.with_name("test_metrics_summary_missing.csv")
    )

    runs = read_run_list(run_list)
    index = index_metric_files(input_root, {run.run_name for run in runs})
    rows: list[dict[str, str]] = []
    problems: list[dict[str, str]] = []

    for spec in runs:
        try:
            source = choose_metric_file(spec, index.get(spec.run_name, []))
            metric_row = read_single_metric_row(source)
            rows.append(validate_and_prepare(spec, source, metric_row, input_root))
        except Exception as exc:  # keep a complete missing/invalid-run report
            problems.append({
                "run_name": spec.run_name,
                "condition": condition_label(spec),
                "seed": str(spec.seed),
                "problem": str(exc),
            })

    rows.sort(key=lambda row: (
        row["requested_test"], float(row["requested_value"]), int(row["requested_seed"])
    ))

    condition_counts = Counter(row["condition"] for row in rows)
    if args.expected_seeds:
        expected_conditions = {condition_label(run) for run in runs}
        for condition in sorted(expected_conditions):
            count = condition_counts.get(condition, 0)
            if count != args.expected_seeds:
                problems.append({
                    "run_name": "",
                    "condition": condition,
                    "seed": "",
                    "problem": (
                        f"condition contains {count} valid seeds; "
                        f"expected {args.expected_seeds}"
                    ),
                })

    if problems:
        write_csv(
            missing_report,
            problems,
            ["run_name", "condition", "seed", "problem"],
        )
        print(f"[CHECK] {len(problems)} issue(s): {missing_report}", file=sys.stderr)
        if not args.allow_missing:
            print(
                "[STOPPED] Summary not written. Resolve the listed issues or rerun "
                "with --allow_missing.",
                file=sys.stderr,
            )
            return 2
    elif missing_report.exists():
        missing_report.unlink()

    if not rows:
        print("[ERROR] No valid test_metrics.csv rows were found.", file=sys.stderr)
        return 2

    write_csv(output, rows, output_fields(rows))
    print(f"[OK] wrote {len(rows)} rows to {output}")
    for condition, count in sorted(condition_counts.items()):
        print(f"  {condition}: {count} seeds")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
