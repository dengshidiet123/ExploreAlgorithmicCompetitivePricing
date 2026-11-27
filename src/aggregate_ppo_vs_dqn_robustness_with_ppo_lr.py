#!/usr/bin/env python3
"""Aggregate PPO-vs-DQN Calvano robustness ``test_metrics.csv`` files.

The headerless run list is the source of truth. The script recursively finds
one result file per listed run, validates the seed and varied parameter, and
writes one analysis-ready row per seed. Agent 0 is PPO and agent 1 is DQN.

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


RUN_NAME_RE = re.compile(r"^pd_cal_[a-z0-9]+_s(?P<seed>\d{2})$")
ALLOWED_TESTS = {"base", "xi", "clip", "ppo_lr", "dqn_lr"}
BASELINE_PPO_LR = "0.0002"

PREFERRED_METRIC_ORDER = (
    "pairing", "seed", "diagnostic_seed", "test_seed", "env_type",
    "robustness_test", "zeta", "xi", "ppo_clip", "ppo_lr", "dqn_lr",
    "training_steps", "test_episodes", "test_timesteps",
    "representative_episode", "nash_price", "monopoly_price",
    "nash_profit", "monopoly_profit", "collusion_agent0",
    "collusion_agent1", "rpdi_agent0", "rpdi_agent1", "dispersion_cv",
)


@dataclass(frozen=True)
class RunSpec:
    run_name: str
    test_kind: str
    requested_value: str
    seed: int
    tag: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Combine PPO-vs-DQN robustness results into one CSV."
    )
    parser.add_argument(
        "--input_root", type=Path,
        default=Path("logs/ppo_vs_dqn_robustness_calvano"),
        help="Directory recursively containing per-run result folders.",
    )
    parser.add_argument(
        "--run_list", type=Path, action="append", default=None,
        help=(
            "Headerless CSV: RUN_NAME,TEST_KIND,VALUE,SEED,TAG. Repeat this "
            "option to combine the original and PPO-LR run lists. Default: "
            "run_list_ppo_vs_dqn.csv."
        ),
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help="Output CSV. Default: INPUT_ROOT/test_metrics_summary.csv.",
    )
    parser.add_argument("--expected_seeds", type=int, default=50)
    parser.add_argument(
        "--allow_missing", action="store_true",
        help="Write a partial summary even when runs are missing or invalid.",
    )
    parser.add_argument("--missing_report", type=Path, default=None)
    return parser.parse_args()


def read_run_list(path: Path) -> list[RunSpec]:
    if not path.is_file():
        raise FileNotFoundError(f"Run list not found: {path}")
    runs: list[RunSpec] = []
    seen: set[str] = set()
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
            if test_kind not in ALLOWED_TESTS:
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
                    f"{path}:{line_number}: unexpected PD run name {run_name!r}"
                )
            if int(match.group("seed")) != seed:
                raise ValueError(
                    f"{path}:{line_number}: run-name seed and seed column disagree"
                )
            if run_name in seen:
                raise ValueError(f"Duplicate run name in {path}: {run_name}")
            seen.add(run_name)
            runs.append(RunSpec(run_name, test_kind, value, seed, tag))
    if not runs:
        raise ValueError(f"No runs found in {path}")
    return runs


def index_metric_files(root: Path, run_names: set[str]) -> dict[str, list[Path]]:
    if not root.is_dir():
        raise NotADirectoryError(f"Input root not found: {root}")
    result: dict[str, list[Path]] = defaultdict(list)
    for path in root.rglob("test_metrics.csv"):
        if not path.is_file():
            continue
        matches = [part for part in reversed(path.parent.parts) if part in run_names]
        if matches:
            result[matches[0]].append(path)
    return result


def choose_metric_file(spec: RunSpec, candidates: list[Path]) -> Path:
    if not candidates:
        raise FileNotFoundError("test_metrics.csv not found")
    immediate = [path for path in candidates if path.parent.name == spec.run_name]
    pool = sorted(immediate or candidates, key=lambda path: (len(path.parts), str(path)))
    if len(pool) != 1:
        raise RuntimeError(
            "multiple candidate files: " + "; ".join(str(path) for path in pool)
        )
    return pool[0]


def read_single_row(path: Path) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    if reader.fieldnames is None:
        raise ValueError("CSV has no header")
    if len(rows) != 1:
        raise ValueError(f"expected exactly 1 data row, found {len(rows)}")
    return {str(key).strip(): (value or "").strip() for key, value in rows[0].items()}


def finite_float(value: str, field: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} is not numeric: {value!r}") from exc
    if not math.isfinite(result):
        raise ValueError(f"{field} is not finite: {value!r}")
    return result


def equal_number(left: str, right: str) -> bool:
    return math.isclose(
        finite_float(left, "CSV value"), finite_float(right, "run-list value"),
        rel_tol=1e-9, abs_tol=1e-12,
    )


def condition_label(spec: RunSpec) -> str:
    if spec.test_kind == "base":
        return "base"
    if spec.test_kind == "xi":
        return f"zeta={spec.requested_value}"
    return f"{spec.test_kind}={spec.requested_value}"


def mean_pair(row: dict[str, str], field0: str, field1: str) -> str:
    value = (finite_float(row[field0], field0) + finite_float(row[field1], field1)) / 2
    return format(value, ".17g")


def validate_and_prepare(
    spec: RunSpec, source: Path, row: dict[str, str], input_root: Path
) -> dict[str, str]:
    # The original 450 runs used a fixed PPO LR of 2e-4 and therefore did not
    # record a ppo_lr column. Add that known baseline before validation so the
    # old and supplemental results have one consistent output schema.
    row = dict(row)
    if not row.get("ppo_lr", "").strip():
        if spec.test_kind == "ppo_lr":
            raise ValueError("missing fields: ppo_lr")
        row["ppo_lr"] = BASELINE_PPO_LR

    required = {
        "seed", "env_type", "robustness_test", "xi", "ppo_clip", "ppo_lr",
        "dqn_lr",
        "collusion_agent0", "collusion_agent1", "rpdi_agent0", "rpdi_agent1",
        "dispersion_cv",
    }
    missing = sorted(required - row.keys())
    if missing:
        raise ValueError(f"missing fields: {', '.join(missing)}")
    if int(finite_float(row["seed"], "seed")) != spec.seed:
        raise ValueError(f"seed mismatch: run list={spec.seed}, CSV={row['seed']}")
    if row["env_type"].lower() != "calvano":
        raise ValueError(f"expected env_type=calvano, found {row['env_type']!r}")
    if row["robustness_test"] != spec.test_kind:
        raise ValueError(
            f"test-kind mismatch: run list={spec.test_kind}, "
            f"CSV={row['robustness_test']}"
        )
    if "pairing" in row and row["pairing"] != "ppo_agent0_vs_dqn_agent1":
        raise ValueError(f"unexpected pairing: {row['pairing']!r}")

    varied_field = {
        "xi": "xi",
        "clip": "ppo_clip",
        "ppo_lr": "ppo_lr",
        "dqn_lr": "dqn_lr",
    }.get(spec.test_kind)
    if varied_field and not equal_number(row[varied_field], spec.requested_value):
        raise ValueError(
            f"{varied_field} mismatch: run list={spec.requested_value}, "
            f"CSV={row[varied_field]}"
        )
    for field in required - {"env_type", "robustness_test"}:
        finite_float(row[field], field)

    prepared = {
        "algorithm_pairing": "PPO-DQN",
        "agent0_algorithm": "PPO",
        "agent1_algorithm": "DQN",
        "run_name": spec.run_name,
        "condition": condition_label(spec),
        "condition_tag": spec.tag,
        "requested_test": spec.test_kind,
        "requested_value": spec.requested_value,
        "requested_seed": str(spec.seed),
        "source_file": os.path.relpath(source, input_root),
    }
    prepared.update(row)
    prepared["zeta"] = row["xi"]
    prepared["delta_agent0"] = row["collusion_agent0"]
    prepared["delta_agent1"] = row["collusion_agent1"]
    prepared["delta_ppo"] = row["collusion_agent0"]
    prepared["delta_dqn"] = row["collusion_agent1"]
    prepared["rpdi_ppo"] = row["rpdi_agent0"]
    prepared["rpdi_dqn"] = row["rpdi_agent1"]
    prepared["delta_mean"] = mean_pair(row, "collusion_agent0", "collusion_agent1")
    prepared["rpdi_mean"] = mean_pair(row, "rpdi_agent0", "rpdi_agent1")
    return prepared


def field_order(rows: list[dict[str, str]]) -> list[str]:
    metadata = [
        "algorithm_pairing", "agent0_algorithm", "agent1_algorithm", "run_name",
        "condition", "condition_tag", "requested_test", "requested_value",
        "requested_seed", "source_file",
    ]
    derived = [
        "delta_agent0", "delta_agent1", "delta_ppo", "delta_dqn",
        "rpdi_ppo", "rpdi_dqn", "delta_mean", "rpdi_mean",
    ]
    discovered = {key for row in rows for key in row}
    metrics = [key for key in PREFERRED_METRIC_ORDER if key in discovered]
    used = set(metadata + metrics + derived)
    return metadata + metrics + derived + sorted(discovered - used)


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
    run_lists = [
        path.expanduser().resolve()
        for path in (args.run_list or [Path("run_list_ppo_vs_dqn.csv")])
    ]
    output = (args.output or input_root / "test_metrics_summary.csv").expanduser().resolve()
    missing_report = (
        args.missing_report.expanduser().resolve()
        if args.missing_report
        else output.with_name("test_metrics_summary_missing.csv")
    )

    runs: list[RunSpec] = []
    run_name_sources: dict[str, Path] = {}
    for run_list in run_lists:
        for run in read_run_list(run_list):
            if run.run_name in run_name_sources:
                raise ValueError(
                    f"Duplicate run name across run lists: {run.run_name} "
                    f"({run_name_sources[run.run_name]} and {run_list})"
                )
            run_name_sources[run.run_name] = run_list
            runs.append(run)
    index = index_metric_files(input_root, {run.run_name for run in runs})
    rows: list[dict[str, str]] = []
    problems: list[dict[str, str]] = []
    for spec in runs:
        try:
            source = choose_metric_file(spec, index.get(spec.run_name, []))
            rows.append(
                validate_and_prepare(spec, source, read_single_row(source), input_root)
            )
        except Exception as exc:
            problems.append({
                "run_name": spec.run_name,
                "condition": condition_label(spec),
                "seed": str(spec.seed),
                "problem": str(exc),
            })

    rows.sort(key=lambda row: (
        row["requested_test"], float(row["requested_value"]), int(row["requested_seed"])
    ))
    counts = Counter(row["condition"] for row in rows)
    if args.expected_seeds:
        for condition in sorted({condition_label(run) for run in runs}):
            count = counts.get(condition, 0)
            if count != args.expected_seeds:
                problems.append({
                    "run_name": "", "condition": condition, "seed": "",
                    "problem": f"condition contains {count} valid seeds; expected {args.expected_seeds}",
                })

    if problems:
        write_csv(missing_report, problems, ["run_name", "condition", "seed", "problem"])
        print(f"[CHECK] {len(problems)} issue(s): {missing_report}", file=sys.stderr)
        if not args.allow_missing:
            print(
                "[STOPPED] Summary not written. Resolve the listed issues or rerun "
                "with --allow_missing.", file=sys.stderr,
            )
            return 2
    elif missing_report.exists():
        missing_report.unlink()

    if not rows:
        print("[ERROR] No valid test_metrics.csv rows were found.", file=sys.stderr)
        return 2
    write_csv(output, rows, field_order(rows))
    print(f"[OK] wrote {len(rows)} rows to {output}")
    for condition, count in sorted(counts.items()):
        print(f"  {condition}: {count} seeds")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
