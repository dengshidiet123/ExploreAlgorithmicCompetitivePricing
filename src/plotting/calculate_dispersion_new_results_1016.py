#!/usr/bin/env python3
"""从新版 *_test_metrics_summary.csv 计算 dispersion 汇总表。

新版输入结构：每个“算法组合 × 环境”对应一个 CSV，CSV 内含全部 seed：

    D_cal_test_metrics_summary.csv
    D_sim_test_metrics_summary.csv
    D_edge_test_metrics_summary.csv
    MD_cal_test_metrics_summary.csv
    ...

同质 agent 组合使用单字母：T、D、P；异质组合使用两个字母：
TD、TP、MT、MD、MP、PD。每个 CSV 默认应有 50 个不同 seed。

运行示例：

    python calculate_dispersion_new_results.py \
        --root "D:/revision_price_rllib/command_files/0_scripts/old_code_metrics_summary"

输出：
  dispersion_all_seeds.csv  所有输入行及来源信息（--mode both/aggregate）
  dispersion_summary.csv    每个组合和环境的长表统计
  dispersion_table.csv      按论文表格顺序排列的宽表
  dispersion_table.tex      可粘贴到 LaTeX 的表格

脚本会把每一行的 dispersion_cv 重新计算为
abs(mean_price_agent0 - mean_price_agent1) / mean(mean_price_agent0,
mean_price_agent1)，原子写回原 CSV，然后使用新值进行汇总统计。
本脚本不会乘 sqrt(2)。
"""

import argparse
import csv
import math
import statistics
import sys
from pathlib import Path


# (文件名前缀, 内部排序键, 表格名称, CSV pairing, agent0, agent1)
CASES = [
    ("T", "tt", "TQL vs TQL", "TQL_vs_TQL", "TQL", "TQL"),
    ("D", "dd", "DQN vs DQN", "DQN_vs_DQN", "DQN", "DQN"),
    ("P", "pp", "PPO vs PPO", "PPO_vs_PPO", "PPO", "PPO"),
    ("TD", "td", "TQL vs DQN", "TQL_vs_DQN", "TQL", "DQN"),
    ("TP", "tp", "TQL vs PPO", "TQL_vs_PPO", "TQL", "PPO"),
    ("MT", "mt", "MBR vs TQL", "MBR_vs_TQL", "MBR", "TQL"),
    ("MD", "md", "MBR vs DQN", "MBR_vs_DQN", "MBR", "DQN"),
    ("MP", "mp", "MBR vs PPO", "MBR_vs_PPO", "MBR", "PPO"),
    ("PD", "pd", "PPO vs DQN", "PPO_vs_DQN", "PPO", "DQN"),
]

# (文件名环境代码, CSV env_type, 表格列标题)
ENVS = [
    ("cal", "calvano", "Logit"),
    ("sim", "simple", "Standard"),
    ("edge", "edgeworth", "Edgeworth"),
]

SOURCE_COLUMNS = [
    "source_case",
    "source_pair",
    "source_algorithm0",
    "source_algorithm1",
    "source_environment",
    "source_metrics_path",
]


def integer(value, label):
    """接受 1 或 1.0，但拒绝把 1.5 静默截断为 1。"""
    try:
        number = float(value)
        if not math.isfinite(number) or not number.is_integer():
            raise ValueError()
        return int(number)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{label}: 应为整数，实际为 {value!r}") from None


def finite_float(value, label):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{label}: 不是数字，实际为 {value!r}") from None
    if not math.isfinite(number):
        raise ValueError(f"{label}: 必须是有限数，实际为 {value!r}")
    return number


def warn(message):
    print(f"WARNING: {message}", file=sys.stderr)


def read_case(
    root,
    file_prefix,
    pair_key,
    pair_label,
    expected_pairing,
    algorithm0,
    algorithm1,
    env_code,
    env_name,
    args,
):
    """读取一个包含全部 seed 的新版 summary CSV。"""
    path = root / f"{file_prefix}_{env_code}_test_metrics_summary.csv"
    source_case = f"{file_prefix}_{env_code}"
    relative = path.relative_to(root).as_posix()

    if not path.is_file():
        message = f"缺少输入文件：{relative}"
        if not args.allow_incomplete:
            raise ValueError(message)
        warn(message + "（允许不完整数据）")
        return [], [], source_case, pair_key

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        header = reader.fieldnames
        if not header or len(header) != len(set(header)):
            raise ValueError(f"{relative}: 空表头或重复列名")
        if set(header) & set(SOURCE_COLUMNS):
            raise ValueError(f"{relative}: 原始列名与脚本来源列冲突")

        required = {
            "seed",
            "env_type",
            "pairing",
            "agent0_algorithm",
            "agent1_algorithm",
            "dispersion_cv",
        }
        if args.evaluation_points:
            required.add("evaluation_points")
        required.update({"mean_price_agent0", "mean_price_agent1"})
        missing = required - set(header)
        if missing:
            raise ValueError(f"{relative}: 缺少列 {sorted(missing)}")

        data = list(reader)

    rows = []
    seen = {}
    for line_number, row in enumerate(data, start=2):
        label = f"{relative}:{line_number}"
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"{label}: 数据列数量与表头不符")

        seed = integer(row["seed"], f"{label}: seed")
        if seed in seen:
            raise ValueError(
                f"{relative}: seed {seed} 重复（第 {seen[seed]}、{line_number} 行）"
            )
        seen[seed] = line_number

        actual_env = row["env_type"].strip().lower()
        if actual_env not in {env_code, env_name}:
            raise ValueError(
                f"{label}: env_type={actual_env!r}，预期 {env_name!r}"
            )

        actual_pairing = row["pairing"].strip()
        if actual_pairing != expected_pairing:
            raise ValueError(
                f"{label}: pairing={actual_pairing!r}，预期 {expected_pairing!r}"
            )

        actual_algorithm0 = row["agent0_algorithm"].strip().upper()
        actual_algorithm1 = row["agent1_algorithm"].strip().upper()
        if (actual_algorithm0, actual_algorithm1) != (algorithm0, algorithm1):
            raise ValueError(
                f"{label}: agent 算法为 "
                f"({actual_algorithm0!r}, {actual_algorithm1!r})，预期 "
                f"({algorithm0!r}, {algorithm1!r})"
            )

        if args.evaluation_points:
            points = integer(
                row["evaluation_points"], f"{label}: evaluation_points"
            )
            if points != args.evaluation_points:
                raise ValueError(
                    f"{label}: evaluation_points={points}，"
                    f"预期 {args.evaluation_points}"
                )

        # 始终按统一公式重新计算，并替换输入 CSV 中的旧 dispersion_cv。
        price0 = finite_float(
            row["mean_price_agent0"], f"{label}: mean_price_agent0"
        )
        price1 = finite_float(
            row["mean_price_agent1"], f"{label}: mean_price_agent1"
        )
        mean_price = (price0 + price1) / 2
        if mean_price <= 0:
            raise ValueError(f"{label}: 两个 agent 的平均价格必须大于 0")
        cv = abs(price0 - price1) / mean_price
        row["dispersion_cv"] = format(cv, ".17g")

        enriched = dict(row)
        enriched.update(
            source_case=source_case,
            source_pair=pair_label,
            source_algorithm0=algorithm0,
            source_algorithm1=algorithm1,
            source_environment=env_name,
            source_metrics_path=relative,
        )
        rows.append((seed, cv, enriched))

    rows.sort(key=lambda item: item[0])
    if len(rows) != args.expected_seeds:
        message = (
            f"{source_case}: 找到 {len(rows)} 个不同 seed，"
            f"预期 {args.expected_seeds}"
        )
        if not args.allow_incomplete or len(rows) > args.expected_seeds:
            raise ValueError(message)
        warn(message + "（允许不完整数据）")

    # 只有整张输入表通过校验后才原子写回，避免留下部分更新的文件。
    write_csv(path, header, data)

    return rows, list(header) + SOURCE_COLUMNS, source_case, pair_key


def write_csv(path, fields, rows):
    """先完整写入临时文件，再原子替换目标 CSV。"""
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def moments(values, ddof):
    if not values:
        return "", ""
    mean = statistics.mean(values)
    if len(values) <= ddof:
        return mean, ""
    standard_deviation = (
        statistics.stdev(values) if ddof else statistics.pstdev(values)
    )
    return mean, standard_deviation


def write_all_seeds(root, cases):
    fields = []
    rows = []
    for case in cases:
        for field in case[7]:
            if field not in fields:
                fields.append(field)
        rows.extend(item[2] for item in case[6])
    if fields:
        write_csv(root / "dispersion_all_seeds.csv", fields, rows)


def write_tables(root, cases, args):
    long_rows = []
    lookup = {}

    for (
        file_prefix,
        pair_key,
        pair_label,
        _expected_pairing,
        _algorithm0,
        _algorithm1,
        rows,
        _fields,
        env_code,
        env_name,
        demand_label,
    ) in cases:
        mean, standard_deviation = moments(
            [item[1] for item in rows], args.ddof
        )
        item = {
            "case": f"{file_prefix}_{env_code}",
            "scenario": pair_label,
            "environment": env_name,
            "demand_specification": demand_label,
            "n_seeds": len(rows),
            "expected_seeds": args.expected_seeds,
            "complete": len(rows) == args.expected_seeds,
            "mean_cv": mean,
            "std_cv": standard_deviation,
            "ddof": args.ddof,
            "required_evaluation_points": (
                args.evaluation_points or "unchecked"
            ),
        }
        long_rows.append(item)
        lookup[(pair_key, env_code)] = item

    write_csv(root / "dispersion_summary.csv", list(long_rows[0]), long_rows)

    fields = ["Scenario"]
    for _env_code, _env_name, demand_label in ENVS:
        fields.extend(
            [f"{demand_label} Mean CV", f"{demand_label} Std. CV"]
        )

    wide_rows = []
    tex_rows = []
    for _prefix, pair_key, pair_label, *_rest in CASES:
        row = {"Scenario": pair_label}
        tex_values = [pair_label]
        for env_code, _env_name, demand_label in ENVS:
            item = lookup[(pair_key, env_code)]
            for key, heading in (("mean_cv", "Mean CV"), ("std_cv", "Std. CV")):
                value = item[key]
                row[f"{demand_label} {heading}"] = value
                tex_values.append(
                    "--" if value == "" else f"{value:.{args.decimals}f}"
                )
        wide_rows.append(row)
        tex_rows.append(" & ".join(tex_values) + r" \\")

    write_csv(root / "dispersion_table.csv", fields, wide_rows)

    points_text = (
        f"{args.evaluation_points:,} evaluation points"
        if args.evaluation_points
        else "the evaluation sample"
    )
    lines = [
        r"\DIFadd{\begin{table}[htbp]",
        r"    \centering",
        r"    \caption{Price dispersion (\gls{acr:cv}) by algorithmic pairing and demand specification.",
        (
            "    The \\gls{acr:cv} measures the relative absolute difference "
            "between the agents' mean prices across "
            f"{points_text}. Lower values signify strategic symmetry, while larger "
            "values indicate systematic pricing asymmetry. We report the mean and "
            f"standard deviation across {args.expected_seeds} independent random seeds.}}"
        ),
        r"    \label{tab:cv_demand_algorithms}",
        r"    \begin{tabular}{lcccccc}",
        r"        \toprule",
        r"        & \multicolumn{2}{c}{Logit} & \multicolumn{2}{c}{Standard} & \multicolumn{2}{c}{Edgeworth} \\",
        r"        \cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7}",
        r"        Scenario ",
        r"        & Mean CV & Std.\ CV ",
        r"        & Mean CV & Std.\ CV ",
        r"        & Mean CV & Std.\ CV \\",
        r"        \midrule",
        *("        " + row for row in tex_rows),
        r"        \bottomrule",
        r"    \end{tabular}",
        r"\end{table}",
        r"}",
    ]
    (root / "dispersion_table.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def default_root_for(script_path):
    location = script_path.resolve().parent
    if location.name == "old_code_metrics_summary":
        return location
    candidate = location / "old_code_metrics_summary"
    return candidate if candidate.is_dir() else location


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--root",
        type=Path,
        default="results/main",
        help="包含 *_test_metrics_summary.csv 的目录",
    )
    parser.add_argument(
        "--mode", choices=["both", "aggregate", "table"], default="both"
    )
    parser.add_argument("--expected-seeds", type=int, default=50)
    parser.add_argument("--ddof", type=int, choices=[0, 1], default=1)
    parser.add_argument(
        "--decimals", type=int, default=3, help="LaTeX 显示小数位数；CSV 不舍入"
    )
    parser.add_argument(
        "--evaluation-points",
        type=int,
        default=1000,
        help="预期 evaluation_points；0 表示不校验",
    )
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="允许缺少文件或少于预期 seed；缺失统计留空",
    )
    args = parser.parse_args(argv)

    if (
        args.expected_seeds < 1
        or args.evaluation_points < 0
        or not 0 <= args.decimals <= 15
    ):
        parser.error(
            "expected-seeds 必须 >=1，evaluation-points 必须 >=0，"
            "decimals 必须在 0..15"
        )

    root = args.root.expanduser().resolve()
    if not root.is_dir():
        parser.error(f"目录不存在：{root}")

    try:
        cases = []
        # 全部输入先完成校验，再写任何输出文件。
        for (
            file_prefix,
            pair_key,
            pair_label,
            expected_pairing,
            algorithm0,
            algorithm1,
        ) in CASES:
            for env_code, env_name, demand_label in ENVS:
                rows, fields, _source_case, _returned_pair_key = read_case(
                    root,
                    file_prefix,
                    pair_key,
                    pair_label,
                    expected_pairing,
                    algorithm0,
                    algorithm1,
                    env_code,
                    env_name,
                    args,
                )
                cases.append(
                    (
                        file_prefix,
                        pair_key,
                        pair_label,
                        expected_pairing,
                        algorithm0,
                        algorithm1,
                        rows,
                        fields,
                        env_code,
                        env_name,
                        demand_label,
                    )
                )

        if not any(case[6] for case in cases):
            raise ValueError(
                "未找到任何有效的 *_test_metrics_summary.csv；请检查 --root 路径"
            )

        if args.mode in {"both", "aggregate"}:
            write_all_seeds(root, cases)
        if args.mode in {"both", "table"}:
            write_tables(root, cases, args)

        total_rows = sum(len(case[6]) for case in cases)
        print(f"完成：读取 {total_rows} 个 seed 结果；目录 {root}")
        print(
            f"模式={args.mode}；Std. CV 的 ddof={args.ddof}；"
            "CV 未进行 sqrt(2) 缩放"
        )
        return 0
    except (ValueError, OSError, csv.Error) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
