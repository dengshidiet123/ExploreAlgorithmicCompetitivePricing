#!/usr/bin/env python3
"""Aggregate one nested test_metrics.csv from each seed directory.

Expected layout (the nested run-directory name may vary):

    ROOT/
      md_edge_1/<run-directory>/test_metrics.csv
      md_edge_2/<run-directory>/test_metrics.csv
      ...
      md_edge_50/<run-directory>/test_metrics.csv

The output contains one row per seed, preserves the source column order, and
is sorted numerically by the ``seed`` column.  By default the script is strict:
it will not write a potentially misleading summary if a seed is missing,
duplicated, malformed, or inconsistent with its directory name.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class Issue:
    seed: int | None
    seed_directory: str
    issue: str
    path: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Collect the nested test_metrics.csv files from seed directories "
            "into one test_metrics_summary.csv."
        )
    )
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Directory containing md_edge_1, ..., md_edge_50.",
    )
    parser.add_argument(
        "--seed_prefix",
        default="md_cal_",
        help="Seed-directory prefix (default: md_edge_).",
    )
    parser.add_argument(
        "--expected_seeds",
        type=int,
        default=50,
        help="Expected consecutive seeds starting at 1 (default: 50).",
    )
    parser.add_argument(
        "--metrics_name",
        default="test_metrics.csv",
        help="Filename to find recursively in every seed directory.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output CSV. Default: ROOT/test_metrics_summary.csv.",
    )
    parser.add_argument(
        "--issues_output",
        type=Path,
        default=None,
        help="Issue report. Default: ROOT/test_metrics_summary_issues.csv.",
    )
    parser.add_argument(
        "--allow_incomplete",
        action="store_true",
        help="Write available valid rows even if validation issues exist.",
    )
    return parser.parse_args()


def seed_from_text(value: str) -> int:
    """Accept integer-looking values such as '1' or '1.0'."""
    number = float(value.strip())
    if not number.is_integer():
        raise ValueError(f"not an integer seed: {value!r}")
    return int(number)


def read_single_row(path: Path) -> tuple[list[str], dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("CSV has no header")
        fieldnames = [name.strip() for name in reader.fieldnames]
        if not fieldnames or any(not name for name in fieldnames):
            raise ValueError("CSV contains an empty column name")
        if len(fieldnames) != len(set(fieldnames)):
            raise ValueError("CSV contains duplicate column names")

        rows = list(reader)
        if len(rows) != 1:
            raise ValueError(f"expected exactly 1 data row, found {len(rows)}")

        raw_row = rows[0]
        if None in raw_row:
            raise ValueError("data row has more values than the header")
        row = {name: (raw_row.get(original) or "").strip()
               for original, name in zip(reader.fieldnames, fieldnames)}
        return fieldnames, row


def atomic_write_csv(
    path: Path,
    fieldnames: list[str],
    rows: Iterable[dict[str, str]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="raise")
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary_name, path)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def write_issues(path: Path, issues: list[Issue]) -> None:
    rows = [
        {
            "seed": "" if item.seed is None else str(item.seed),
            "seed_directory": item.seed_directory,
            "issue": item.issue,
            "path": item.path,
        }
        for item in issues
    ]
    atomic_write_csv(path, ["seed", "seed_directory", "issue", "path"], rows)


def main() -> int:
    args = parse_args()
    root = args.root.expanduser().resolve()
    output = (
        args.output.expanduser().resolve()
        if args.output is not None
        else root / "test_metrics_summary.csv"
    )
    issues_output = (
        args.issues_output.expanduser().resolve()
        if args.issues_output is not None
        else root / "test_metrics_summary_issues.csv"
    )

    if not root.is_dir():
        print(f"[ERROR] Root directory does not exist: {root}", file=sys.stderr)
        return 2
    if args.expected_seeds <= 0:
        print("[ERROR] --expected_seeds must be positive", file=sys.stderr)
        return 2
    if not args.seed_prefix:
        print("[ERROR] --seed_prefix cannot be empty", file=sys.stderr)
        return 2

    directory_pattern = re.compile(rf"^{re.escape(args.seed_prefix)}(\d+)$")
    discovered: dict[int, Path] = {}
    issues: list[Issue] = []

    for child in sorted(root.iterdir(), key=lambda p: p.name):
        if not child.is_dir():
            continue
        match = directory_pattern.fullmatch(child.name)
        if match is None:
            continue
        seed = int(match.group(1))
        if seed in discovered:
            issues.append(
                Issue(seed, child.name, "duplicate seed directory", str(child))
            )
        else:
            discovered[seed] = child

    expected = set(range(1, args.expected_seeds + 1))
    for seed in sorted(expected - set(discovered)):
        issues.append(
            Issue(seed, f"{args.seed_prefix}{seed}", "missing seed directory")
        )
    for seed in sorted(set(discovered) - expected):
        child = discovered[seed]
        issues.append(
            Issue(seed, child.name, "unexpected seed directory", str(child))
        )

    reference_header: list[str] | None = None
    collected: list[tuple[int, dict[str, str]]] = []

    for seed in sorted(expected & set(discovered)):
        seed_directory = discovered[seed]
        candidates = sorted(
            path for path in seed_directory.rglob(args.metrics_name) if path.is_file()
        )
        if not candidates:
            issues.append(
                Issue(seed, seed_directory.name, f"missing {args.metrics_name}")
            )
            continue
        if len(candidates) > 1:
            issues.append(
                Issue(
                    seed,
                    seed_directory.name,
                    f"found {len(candidates)} copies of {args.metrics_name}; expected 1",
                    " | ".join(str(path) for path in candidates),
                )
            )
            continue

        metrics_path = candidates[0]
        try:
            header, row = read_single_row(metrics_path)
        except (OSError, UnicodeError, csv.Error, ValueError) as exc:
            issues.append(
                Issue(seed, seed_directory.name, f"invalid CSV: {exc}", str(metrics_path))
            )
            continue

        if "seed" not in header:
            issues.append(
                Issue(seed, seed_directory.name, "CSV has no 'seed' column", str(metrics_path))
            )
            continue
        try:
            csv_seed = seed_from_text(row["seed"])
        except (TypeError, ValueError) as exc:
            issues.append(
                Issue(seed, seed_directory.name, f"invalid seed value: {exc}", str(metrics_path))
            )
            continue
        if csv_seed != seed:
            issues.append(
                Issue(
                    seed,
                    seed_directory.name,
                    f"seed mismatch: directory={seed}, CSV={csv_seed}",
                    str(metrics_path),
                )
            )
            continue

        if reference_header is None:
            reference_header = header
        elif header != reference_header:
            issues.append(
                Issue(
                    seed,
                    seed_directory.name,
                    "header differs from the first valid CSV",
                    str(metrics_path),
                )
            )
            continue

        collected.append((seed, row))

    if issues:
        write_issues(issues_output, issues)
        print(f"[CHECK] {len(issues)} issue(s): {issues_output}", file=sys.stderr)
        if not args.allow_incomplete:
            print(
                "[STOPPED] Summary not written. Fix the reported issues or "
                "rerun with --allow_incomplete.",
                file=sys.stderr,
            )
            return 1

    if not collected or reference_header is None:
        print("[ERROR] No valid test_metrics rows were found.", file=sys.stderr)
        return 1

    collected.sort(key=lambda item: item[0])
    atomic_write_csv(output, reference_header, (row for _, row in collected))

    print(f"[DONE] Wrote {len(collected)} row(s) to: {output}")
    if issues:
        print(f"[WARNING] The summary is incomplete; see: {issues_output}")
    else:
        try:
            issues_output.unlink()
        except FileNotFoundError:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
