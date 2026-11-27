#!/usr/bin/env python3
"""Frozen TQL-vs-DQN population cross-play in the Calvano environment.

The TQL population is loaded from runs named ``tt_cal_base_sXX``.  Each run
contains ``tt_cal_base_sXX/seed_<n>/final_policy_weights.pkl`` (an additional
outer directory with the same run name is also supported).  The ``sXX`` suffix
is the population seed ID, independently of the inner seed-directory label.
Both saved agents are used, giving 100 TQL policies for 50 runs.  The DQN
population is likewise loaded from ``dd_cal_base_sXX`` runs under
``--dqn_input_root``; its checkpoint is directly inside the run directory.

TQL is always agent 0 and DQN is always agent 1.  All policies are frozen:
TQL uses deterministic ``argmax`` actions and DQN uses ``explore=False``.
"""

from __future__ import annotations

import argparse
import pickle
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import ray

import population_crossplay_evaluation as core


TQL_EXPERIMENT_RE = re.compile(
    r"^tt_cal_base_s(?P<seed>\d+)$", re.IGNORECASE
)
DQN_EXPERIMENT_RE = re.compile(
    r"^dd_cal_base_s(?P<seed>\d+)$", re.IGNORECASE
)
SEED_DIR_RE = re.compile(r"^seed_(?P<seed>-?\d+)$", re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Frozen TQL-vs-DQN population cross-play in Calvano."
    )
    parser.add_argument(
        "--input_root",
        type=Path,
        default=Path("logs"),
        help=(
            "Legacy fallback root. It is used for TQL or DQN only when the "
            "corresponding dedicated input-root option is omitted."
        ),
    )
    parser.add_argument(
        "--tql_input_root",
        type=Path,
        default=None,
        help=(
            "Root containing tt_cal_base_sXX TQL runs (for example "
            "logs_tt_cal_1016). Keeping it separate prevents old TQL runs "
            "under --input_root from being selected."
        ),
    )
    parser.add_argument(
        "--dqn_input_root",
        type=Path,
        default=None,
        help=(
            "Root containing dd_cal_base_sXX DQN runs (for example "
            "logs_dd_cal_1016)."
        ),
    )
    parser.add_argument(
        "--output_root", type=Path, default=Path("results/population_crossplay_1016")
    )
    parser.add_argument(
        "--matchup",
        choices=["td"],
        default="td",
        help="Only td (TQL agent0 vs DQN agent1) is supported.",
    )
    parser.add_argument(
        "--environment", choices=["calvano"], default="calvano"
    )
    parser.add_argument("--expected_seeds", type=int, default=50)
    parser.add_argument("--m", type=int, default=15)
    parser.add_argument("--k", type=int, default=1)
    parser.add_argument("--max_steps", type=int, default=1000)
    parser.add_argument("--test_episodes", type=int, default=10)
    parser.add_argument("--test_timesteps", type=int, default=10_000)
    parser.add_argument("--test_seed", type=int, default=99999)
    parser.add_argument("--checkpoint_every", type=int, default=10)
    parser.add_argument("--shard_count", type=int, default=1)
    parser.add_argument("--shard_index", type=int, default=0)
    parser.add_argument(
        "--aggregate_only",
        action="store_true",
        help="Combine completed shard outputs without running new rollouts.",
    )
    args = parser.parse_args()
    if args.expected_seeds <= 0:
        parser.error("--expected_seeds must be positive")
    if args.m <= 1:
        parser.error("--m must be greater than one")
    if args.max_steps != 1000:
        parser.error("the unified evaluation protocol requires --max_steps 1000")
    if args.test_episodes * args.max_steps != args.test_timesteps:
        parser.error("test_episodes * max_steps must equal test_timesteps")
    if args.shard_count <= 0 or not 0 <= args.shard_index < args.shard_count:
        parser.error("require shard_count > 0 and 0 <= shard_index < shard_count")
    if args.checkpoint_every <= 0:
        parser.error("--checkpoint_every must be positive")
    return args


def discover_tql_populations(
    args: argparse.Namespace,
) -> dict[tuple[str, str], list[core.PolicyRecord]]:
    groups: dict[tuple[str, str], list[core.PolicyRecord]] = defaultdict(list)
    search_root = args.tql_input_root or args.input_root
    for checkpoint in search_root.rglob("final_policy_weights.pkl"):
        seed_match = SEED_DIR_RE.fullmatch(checkpoint.parent.name)
        experiment_match = TQL_EXPERIMENT_RE.match(checkpoint.parent.parent.name)
        if seed_match is None or experiment_match is None:
            continue
        run_seed = int(experiment_match.group("seed"))
        env_type = "calvano"
        seed = run_seed
        for source_agent in (0, 1):
            groups[(env_type, "TQL")].append(
                core.PolicyRecord(
                    policy_id=f"tql_seed{seed}_agent{source_agent}",
                    env_type=env_type,
                    algorithm="TQL",
                    seed=seed,
                    source_agent=source_agent,
                    checkpoint=checkpoint.resolve(),
                )
            )

    for key, policies in groups.items():
        policies.sort(key=lambda record: (record.seed, record.source_agent))
        seeds = [record.seed for record in policies if record.source_agent == 0]
        if len(seeds) != len(set(seeds)):
            paths_by_seed: dict[int, list[Path]] = defaultdict(list)
            for record in policies:
                if record.source_agent == 0:
                    paths_by_seed[record.seed].append(record.checkpoint)
            conflicts = {
                seed: sorted({str(path) for path in paths})
                for seed, paths in paths_by_seed.items()
                if len(set(paths)) > 1
            }
            details = "\n".join(
                f"  seed {seed}:\n    " + "\n    ".join(paths)
                for seed, paths in sorted(conflicts.items())
            )
            raise RuntimeError(
                f"Duplicate TQL seed checkpoints found for {key} under "
                f"{search_root}. Pass --tql_input_root pointing to one result "
                f"collection. Conflicts:\n{details}"
            )
        if len(seeds) != args.expected_seeds:
            raise RuntimeError(
                f"{key} has {len(seeds)} seeds; expected {args.expected_seeds}."
            )
    if not groups:
        raise RuntimeError(
            f"No Calvano TQL checkpoints were found under {search_root}. Expected "
            "tt_cal_base_sXX/seed_<n>/final_policy_weights.pkl (optionally below "
            "an outer directory with the same run name)."
        )
    return dict(sorted(groups.items()))


def discover_required_populations(
    args: argparse.Namespace,
) -> dict[tuple[str, str], list[core.PolicyRecord]]:
    populations = discover_tql_populations(args)
    populations.update(discover_dqn_populations(args))
    return populations


def discover_dqn_populations(
    args: argparse.Namespace,
) -> dict[tuple[str, str], list[core.PolicyRecord]]:
    search_root = args.dqn_input_root or args.input_root
    policies: list[core.PolicyRecord] = []
    for checkpoint in search_root.rglob("final_policy_weights.pkl"):
        experiment_match = DQN_EXPERIMENT_RE.fullmatch(checkpoint.parent.name)
        if experiment_match is None:
            continue
        seed = int(experiment_match.group("seed"))
        for source_agent in (0, 1):
            policies.append(
                core.PolicyRecord(
                    policy_id=f"dqn_seed{seed}_agent{source_agent}",
                    env_type="calvano",
                    algorithm="DQN",
                    seed=seed,
                    source_agent=source_agent,
                    checkpoint=checkpoint.resolve(),
                )
            )

    policies.sort(key=lambda record: (record.seed, record.source_agent))
    seeds = [record.seed for record in policies if record.source_agent == 0]
    if len(seeds) != len(set(seeds)):
        paths_by_seed: dict[int, list[Path]] = defaultdict(list)
        for record in policies:
            if record.source_agent == 0:
                paths_by_seed[record.seed].append(record.checkpoint)
        conflicts = {
            seed: sorted({str(path) for path in paths})
            for seed, paths in paths_by_seed.items()
            if len(set(paths)) > 1
        }
        details = "\n".join(
            f"  seed {seed}:\n    " + "\n    ".join(paths)
            for seed, paths in sorted(conflicts.items())
        )
        raise RuntimeError(
            f"Duplicate DQN seed checkpoints found under {search_root}. "
            f"Conflicts:\n{details}"
        )
    if len(seeds) != args.expected_seeds:
        raise RuntimeError(
            f"('calvano', 'DQN') has {len(seeds)} seeds; "
            f"expected {args.expected_seeds}."
        )
    if not policies:
        raise RuntimeError(
            f"No Calvano DQN checkpoints were found under {search_root}. Expected "
            "dd_cal_base_sXX/final_policy_weights.pkl (optionally below an "
            "outer directory with the same run name)."
        )
    return {("calvano", "DQN"): policies}


def load_tql_q_tables(
    policies: list[core.PolicyRecord], expected_actions: int
) -> dict[str, np.ndarray]:
    cache: dict[Path, dict] = {}
    output: dict[str, np.ndarray] = {}
    for record in policies:
        if record.checkpoint not in cache:
            with record.checkpoint.open("rb") as handle:
                payload = pickle.load(handle)
            if not isinstance(payload, dict) or not {"agent0", "agent1"} <= payload.keys():
                raise ValueError(f"Unexpected TQL checkpoint: {record.checkpoint}")
            cache[record.checkpoint] = payload
        agent_payload = cache[record.checkpoint][f"agent{record.source_agent}"]
        if not isinstance(agent_payload, dict) or "q_table" not in agent_payload:
            raise ValueError(
                f"Missing agent{record.source_agent}.q_table in {record.checkpoint}"
            )
        q_table = np.asarray(agent_payload["q_table"], dtype=float)
        if q_table.ndim < 2 or q_table.shape[-1] != expected_actions:
            raise ValueError(
                f"Unexpected q_table shape {q_table.shape} in {record.checkpoint}; "
                f"last dimension must equal m={expected_actions}."
            )
        output[record.policy_id] = q_table
    return output


def q_action(q_table: np.ndarray, observation, policy_id: str) -> int:
    state = np.asarray(observation, dtype=np.int64).reshape(-1)
    index = tuple(int(value) for value in state) + (slice(None),)
    try:
        q_row = np.asarray(q_table[index], dtype=float)
    except (IndexError, TypeError) as exc:
        raise RuntimeError(
            f"TQL state {tuple(state)} is incompatible with {policy_id} "
            f"q_table shape {q_table.shape}."
        ) from exc
    if q_row.ndim != 1 or q_row.size != q_table.shape[-1]:
        raise RuntimeError(
            f"TQL lookup for {policy_id} returned shape {q_row.shape}, expected "
            f"({q_table.shape[-1]},)."
        )
    return int(np.argmax(q_row))


def _update_refs(refs: dict[str, float | None], info0: dict) -> None:
    candidates = {
        "nash_price": info0.get("nash"),
        "monopoly_price": info0.get("monopoly"),
        "nash_profit": info0.get("nash_profit"),
        "monopoly_profit": info0.get("monopoly_profit"),
        "low_p": info0.get("low_price"),
        "high_p": info0.get("high_price"),
        "low_r": info0.get("low_profit", 0.0),
        "high_r": info0.get("high_profit"),
    }
    for key, value in candidates.items():
        if refs[key] is None and value is not None:
            refs[key] = float(value)


def run_pair(
    args: argparse.Namespace,
    env_type: str,
    tql_policy_id0: str,
    q_table0: np.ndarray,
    *,
    tql_policy_id1: str | None = None,
    q_table1: np.ndarray | None = None,
    rl_policy1=None,
) -> tuple[dict[str, float], dict[str, float | None], np.ndarray, np.ndarray]:
    if (q_table1 is None) == (rl_policy1 is None):
        raise ValueError("Provide exactly one of q_table1 or rl_policy1")

    refs: dict[str, float | None] = {
        key: None
        for key in (
            "nash_price",
            "monopoly_price",
            "nash_profit",
            "monopoly_profit",
            "low_p",
            "high_p",
            "low_r",
            "high_r",
        )
    }
    episode_metrics: list[dict[str, float]] = []
    joint_counts = np.zeros((args.m, args.m), dtype=np.int64)
    environment = core.BertrandEnvironment_All(
        core.make_env_config(args, env_type, args.test_seed)
    )
    price_grid = np.asarray(environment.action_price_space, dtype=float)
    preprocessor1 = None
    if rl_policy1 is not None:
        preprocessor1 = core.get_preprocessor(environment.observation_space["agent1"])(
            environment.observation_space["agent1"]
        )

    total_timesteps = 0
    try:
        for episode in range(args.test_episodes):
            reset_result = environment.reset(seed=args.test_seed + episode)
            observation = reset_result[0] if isinstance(reset_result, tuple) else reset_result
            prices0: list[float] = []
            prices1: list[float] = []
            profits0: list[float] = []
            profits1: list[float] = []
            done = False
            while not done:
                action0 = q_action(q_table0, observation["agent0"], tql_policy_id0)
                if q_table1 is not None:
                    action1 = q_action(
                        q_table1,
                        observation["agent1"],
                        tql_policy_id1 or "TQL-agent1",
                    )
                else:
                    action1 = int(
                        rl_policy1.compute_single_action(
                            preprocessor1.transform(observation["agent1"]), explore=False
                        )[0]
                    )
                observation, rewards, terminated, truncated, info = environment.step(
                    {"agent0": action0, "agent1": action1}
                )
                info0, info1 = info["agent0"], info["agent1"]
                _update_refs(refs, info0)
                prices0.append(float(info0["action"]))
                prices1.append(float(info1["action"]))
                profits0.append(float(info0.get("reward", rewards["agent0"])))
                profits1.append(float(info1.get("reward", rewards["agent1"])))
                joint_counts[action0, action1] += 1
                total_timesteps += 1
                done = bool(
                    terminated.get("__all__", False)
                    or truncated.get("__all__", False)
                )

            p0, p1 = np.asarray(prices0), np.asarray(prices1)
            r0, r1 = np.asarray(profits0), np.asarray(profits1)
            mean_p0, mean_p1 = float(p0.mean()), float(p1.mean())
            mean_r0, mean_r1 = float(r0.mean()), float(r1.mean())
            dispersion = float(
                np.mean(
                    (np.abs(p0 - p1) / np.sqrt(2.0))
                    / (0.5 * (p0 + p1) + 1e-6)
                )
            )
            episode_metrics.append(
                {
                    "mean_price_agent0": mean_p0,
                    "mean_price_agent1": mean_p1,
                    "mean_profit_agent0": mean_r0,
                    "mean_profit_agent1": mean_r1,
                    "collusion_agent0": core.normalized(
                        mean_r0, refs["nash_profit"], refs["monopoly_profit"]
                    ),
                    "collusion_agent1": core.normalized(
                        mean_r1, refs["nash_profit"], refs["monopoly_profit"]
                    ),
                    "rpdi_agent0": core.normalized(
                        mean_p0, refs["nash_price"], refs["monopoly_price"]
                    ),
                    "rpdi_agent1": core.normalized(
                        mean_p1, refs["nash_price"], refs["monopoly_price"]
                    ),
                    "dispersion_cv": dispersion,
                }
            )
    finally:
        environment.close()

    if total_timesteps != args.test_timesteps:
        raise RuntimeError(
            f"Pair produced {total_timesteps} timesteps; expected {args.test_timesteps}."
        )
    metrics = {
        key: float(np.mean([episode[key] for episode in episode_metrics]))
        for key in core.METRICS
    }
    return metrics, refs, joint_counts, price_grid


def evaluate_tql_population(
    args: argparse.Namespace,
    env_type: str,
    policies: list[core.PolicyRecord],
) -> None:
    output_dir = args.output_root / f"{env_type}_TQL_population_crossplay"
    output_dir.mkdir(parents=True, exist_ok=True)
    progress_path = output_dir / f"progress_shard_{args.shard_index:03d}.pkl"
    pair_csv = output_dir / f"crossplay_pair_metrics_shard_{args.shard_index:03d}.csv"
    count_path = output_dir / f"joint_counts_shard_{args.shard_index:03d}.npy"

    orientations = core.balanced_orientations(policies)
    expected_degree = len(policies) - 2
    print(
        f"[{env_type}/TQL] policies={len(policies)}, pairs={len(orientations)}, "
        f"seat0=seat1={expected_degree // 2} per policy"
    )
    shard_pairs = [
        pair
        for index, pair in enumerate(orientations)
        if index % args.shard_count == args.shard_index
    ]
    rows: list[dict] = []
    counts = np.zeros((args.m, args.m), dtype=np.int64)
    if progress_path.exists():
        with progress_path.open("rb") as handle:
            progress = pickle.load(handle)
        if progress.get("shard_count", args.shard_count) != args.shard_count:
            raise RuntimeError(f"Shard-count mismatch in {progress_path}")
        rows = progress.get("rows", [])
        counts = np.asarray(progress.get("joint_counts", counts), dtype=np.int64)
    completed = {row["pair_id"] for row in rows}
    q_tables = load_tql_q_tables(policies, args.m)
    pending = 0
    price_grid = None
    for index0, index1 in shard_pairs:
        record0, record1 = policies[index0], policies[index1]
        pair_id = f"{record0.policy_id}__vs__{record1.policy_id}"
        if pair_id in completed:
            continue
        metrics, refs, pair_counts, price_grid = run_pair(
            args,
            env_type,
            record0.policy_id,
            q_tables[record0.policy_id],
            tql_policy_id1=record1.policy_id,
            q_table1=q_tables[record1.policy_id],
        )
        rows.append(
            {
                "pair_id": pair_id,
                "env_type": env_type,
                "algorithm": "TQL",
                "policy_id_agent0": record0.policy_id,
                "policy_id_agent1": record1.policy_id,
                "seed_agent0": record0.seed,
                "seed_agent1": record1.seed,
                "source_agent_agent0": record0.source_agent,
                "source_agent_agent1": record1.source_agent,
                "test_seed": args.test_seed,
                "test_episodes": args.test_episodes,
                "test_timesteps": args.test_timesteps,
                "nash_price": refs["nash_price"],
                "monopoly_price": refs["monopoly_price"],
                "nash_profit": refs["nash_profit"],
                "monopoly_profit": refs["monopoly_profit"],
                **metrics,
            }
        )
        counts += pair_counts
        completed.add(pair_id)
        pending += 1
        if pending >= args.checkpoint_every:
            core.atomic_pickle(
                progress_path,
                {
                    "shard_count": args.shard_count,
                    "rows": rows,
                    "joint_counts": counts,
                },
            )
            core.write_csv_atomic(pair_csv, rows)
            np.save(count_path, counts)
            pending = 0
            print(f"  shard {args.shard_index}: {len(rows)}/{len(shard_pairs)} pairs")

    core.atomic_pickle(
        progress_path,
        {"shard_count": args.shard_count, "rows": rows, "joint_counts": counts},
    )
    core.write_csv_atomic(pair_csv, rows)
    np.save(count_path, counts)


def mixed_output_dir(args: argparse.Namespace, env_type: str, opponent: str) -> Path:
    return args.output_root / f"{env_type}_TQL_{opponent}_population_crossplay"


def evaluate_tql_vs_rl(
    args: argparse.Namespace,
    env_type: str,
    opponent: str,
    tql_policies: list[core.PolicyRecord],
    rl_policies: list[core.PolicyRecord],
) -> None:
    output_dir = mixed_output_dir(args, env_type, opponent)
    output_dir.mkdir(parents=True, exist_ok=True)
    progress_path = output_dir / f"progress_shard_{args.shard_index:03d}.pkl"
    pair_csv = output_dir / f"crossplay_pair_metrics_shard_{args.shard_index:03d}.csv"
    count_path = output_dir / f"joint_counts_shard_{args.shard_index:03d}.npy"

    all_pairs = [
        (tql_index, rl_index)
        for tql_index in range(len(tql_policies))
        for rl_index in range(len(rl_policies))
    ]
    shard_pairs = [
        pair
        for index, pair in enumerate(all_pairs)
        if index % args.shard_count == args.shard_index
    ]
    print(
        f"[{env_type}/TQL-{opponent}] TQL={len(tql_policies)}, "
        f"{opponent}={len(rl_policies)}, pairs={len(all_pairs)}"
    )
    rows: list[dict] = []
    counts = np.zeros((args.m, args.m), dtype=np.int64)
    if progress_path.exists():
        with progress_path.open("rb") as handle:
            progress = pickle.load(handle)
        if progress.get("shard_count", args.shard_count) != args.shard_count:
            raise RuntimeError(f"Shard-count mismatch in {progress_path}")
        rows = progress.get("rows", [])
        counts = np.asarray(progress.get("joint_counts", counts), dtype=np.int64)
    completed = {row["pair_id"] for row in rows}

    q_tables = load_tql_q_tables(tql_policies, args.m)
    rl_weights = core.load_population_weights(rl_policies)
    algorithm = core.build_test_algorithm(args, env_type, opponent)
    rl_policy1 = algorithm.get_policy("agent1")
    pending = 0
    try:
        for tql_index, rl_index in shard_pairs:
            tql_record = tql_policies[tql_index]
            rl_record = rl_policies[rl_index]
            pair_id = f"{tql_record.policy_id}__vs__{rl_record.policy_id}"
            if pair_id in completed:
                continue
            rl_policy1.set_weights(rl_weights[rl_record.policy_id])
            metrics, refs, pair_counts, _ = run_pair(
                args,
                env_type,
                tql_record.policy_id,
                q_tables[tql_record.policy_id],
                rl_policy1=rl_policy1,
            )
            rows.append(
                {
                    "pair_id": pair_id,
                    "env_type": env_type,
                    "matchup": f"TQL_{opponent}",
                    "algorithm_agent0": "TQL",
                    "algorithm_agent1": opponent,
                    "policy_id_agent0": tql_record.policy_id,
                    "policy_id_agent1": rl_record.policy_id,
                    "seed_agent0": tql_record.seed,
                    "seed_agent1": rl_record.seed,
                    "source_agent_agent0": tql_record.source_agent,
                    "source_agent_agent1": rl_record.source_agent,
                    "test_seed": args.test_seed,
                    "test_episodes": args.test_episodes,
                    "test_timesteps": args.test_timesteps,
                    "nash_price": refs["nash_price"],
                    "monopoly_price": refs["monopoly_price"],
                    "nash_profit": refs["nash_profit"],
                    "monopoly_profit": refs["monopoly_profit"],
                    **metrics,
                }
            )
            counts += pair_counts
            completed.add(pair_id)
            pending += 1
            if pending >= args.checkpoint_every:
                core.atomic_pickle(
                    progress_path,
                    {
                        "shard_count": args.shard_count,
                        "rows": rows,
                        "joint_counts": counts,
                    },
                )
                core.write_csv_atomic(pair_csv, rows)
                np.save(count_path, counts)
                pending = 0
                print(f"  shard {args.shard_index}: {len(rows)}/{len(shard_pairs)} pairs")
    finally:
        algorithm.stop()

    core.atomic_pickle(
        progress_path,
        {"shard_count": args.shard_count, "rows": rows, "joint_counts": counts},
    )
    core.write_csv_atomic(pair_csv, rows)
    np.save(count_path, counts)


def aggregate_tql_vs_rl(
    args: argparse.Namespace,
    env_type: str,
    opponent: str,
    tql_policies: list[core.PolicyRecord],
    rl_policies: list[core.PolicyRecord],
) -> None:
    output_dir = mixed_output_dir(args, env_type, opponent)
    shard_files = sorted(output_dir.glob("crossplay_pair_metrics_shard_*.csv"))
    count_files = sorted(output_dir.glob("joint_counts_shard_*.npy"))
    if len(shard_files) != args.shard_count or len(count_files) != args.shard_count:
        raise RuntimeError(
            f"{env_type}/TQL-{opponent}: expected {args.shard_count} shards; "
            f"found {len(shard_files)}/{len(count_files)}."
        )
    pair_rows = [row for path in shard_files for row in core.read_csv(path)]
    expected_pairs = len(tql_policies) * len(rl_policies)
    if len(pair_rows) != expected_pairs:
        raise RuntimeError(
            f"{env_type}/TQL-{opponent}: found {len(pair_rows)} pairs; "
            f"expected {expected_pairs}."
        )
    pair_rows.sort(key=lambda row: row["pair_id"])
    core.write_csv_atomic(output_dir / "crossplay_pair_metrics.csv", pair_rows)

    metadata = {
        record.policy_id: record for record in (*tql_policies, *rl_policies)
    }
    policy_values = defaultdict(lambda: defaultdict(list))
    for row in pair_rows:
        for seat in (0, 1):
            policy_id = row[f"policy_id_agent{seat}"]
            for metric in ("mean_price", "mean_profit", "collusion", "rpdi"):
                policy_values[policy_id][metric].append(
                    float(row[f"{metric}_agent{seat}"])
                )
            policy_values[policy_id]["dispersion_cv"].append(
                float(row["dispersion_cv"])
            )

    policy_rows: list[dict] = []
    for policy_id in sorted(policy_values):
        record = metadata[policy_id]
        data = policy_values[policy_id]
        row = {
            "policy_id": policy_id,
            "env_type": env_type,
            "algorithm": record.algorithm,
            "seed": record.seed,
            "source_agent": record.source_agent,
            "num_opponents": len(data["collusion"]),
        }
        for metric in (
            "mean_price",
            "mean_profit",
            "collusion",
            "rpdi",
            "dispersion_cv",
        ):
            array = np.asarray(data[metric], dtype=float)
            row[metric] = float(array.mean())
            row[f"median_{metric}"] = float(np.median(array))
            row[f"std_{metric}"] = float(np.std(array, ddof=1))
        policy_rows.append(row)
    core.write_csv_atomic(output_dir / "crossplay_policy_metrics.csv", policy_rows)

    algorithm_seed: dict[tuple[str, int], dict[int, dict]] = defaultdict(dict)
    for row in policy_rows:
        algorithm_seed[(str(row["algorithm"]), int(row["seed"]))][
            int(row["source_agent"])
        ] = row
    tql_seeds = {seed for algorithm, seed in algorithm_seed if algorithm == "TQL"}
    opponent_seeds = {
        seed for algorithm, seed in algorithm_seed if algorithm == opponent
    }
    if tql_seeds != opponent_seeds:
        raise RuntimeError(
            f"TQL and {opponent} seed sets differ; cannot form aligned seed rows."
        )

    seed_rows: list[dict] = []
    metric_names = ("mean_price", "mean_profit", "collusion", "rpdi", "dispersion_cv")
    for seed in sorted(tql_seeds):
        tql = [algorithm_seed[("TQL", seed)][agent] for agent in (0, 1)]
        other = [algorithm_seed[(opponent, seed)][agent] for agent in (0, 1)]
        tql_mean = {
            metric: float(np.mean([row[metric] for row in tql]))
            for metric in metric_names
        }
        other_mean = {
            metric: float(np.mean([row[metric] for row in other]))
            for metric in metric_names
        }
        seed_rows.append(
            {
                "seed": seed,
                "env_type": env_type,
                "matchup": f"TQL_{opponent}",
                "agent0_algorithm": "TQL",
                "agent1_algorithm": opponent,
                "test_seed": args.test_seed,
                "test_opponents_per_policy": tql[0]["num_opponents"],
                "test_episodes_per_pairing": args.test_episodes,
                "test_timesteps_per_pairing": args.test_timesteps,
                "nash_price": float(pair_rows[0]["nash_price"]),
                "monopoly_price": float(pair_rows[0]["monopoly_price"]),
                "nash_profit": float(pair_rows[0]["nash_profit"]),
                "monopoly_profit": float(pair_rows[0]["monopoly_profit"]),
                "mean_price_agent0": tql_mean["mean_price"],
                "mean_price_agent1": other_mean["mean_price"],
                "mean_profit_agent0": tql_mean["mean_profit"],
                "mean_profit_agent1": other_mean["mean_profit"],
                "collusion_agent0": tql_mean["collusion"],
                "collusion_agent1": other_mean["collusion"],
                "rpdi_agent0": tql_mean["rpdi"],
                "rpdi_agent1": other_mean["rpdi"],
                "dispersion_cv": float(
                    np.mean([tql_mean["dispersion_cv"], other_mean["dispersion_cv"]])
                ),
            }
        )
    core.write_csv_atomic(output_dir / "test_metrics.csv", seed_rows)

    summary = {
        "env_type": env_type,
        "matchup": f"TQL_{opponent}",
        "num_training_seeds_per_algorithm": len(seed_rows),
        "num_tql_policies": len(tql_policies),
        f"num_{opponent.lower()}_policies": len(rl_policies),
        "num_pairings": len(pair_rows),
        "test_timesteps_per_pairing": args.test_timesteps,
        "total_test_timesteps": len(pair_rows) * args.test_timesteps,
    }
    for metric in core.METRICS:
        array = np.asarray([float(row[metric]) for row in pair_rows], dtype=float)
        summary[metric] = float(array.mean())
        summary[f"std_{metric}"] = float(np.std(array, ddof=1))
    core.write_csv_atomic(output_dir / "crossplay_population_summary.csv", [summary])

    counts = sum(
        (np.load(path) for path in count_files),
        np.zeros((args.m, args.m), dtype=np.int64),
    )
    environment = core.BertrandEnvironment_All(
        core.make_env_config(args, env_type, args.test_seed)
    )
    try:
        price_grid = np.asarray(environment.action_price_space, dtype=float)
    finally:
        environment.close()
    total = int(counts.sum())
    distribution = [
        {
            "env_type": env_type,
            "matchup": f"TQL_{opponent}",
            "action_index_agent0": action0,
            "action_index_agent1": action1,
            "price_agent0": float(price_grid[action0]),
            "price_agent1": float(price_grid[action1]),
            "count": int(counts[action0, action1]),
            "probability": float(counts[action0, action1] / total),
        }
        for action0 in range(args.m)
        for action1 in range(args.m)
    ]
    core.write_csv_atomic(
        output_dir / "crossplay_joint_price_distribution.csv", distribution
    )
    print(
        f"[AGGREGATED] {output_dir}: {len(pair_rows)} pairs, "
        f"{len(seed_rows)} seeds"
    )


def requested_jobs(
    args: argparse.Namespace,
    populations: dict[tuple[str, str], list[core.PolicyRecord]],
) -> list[tuple[str, str, str | None]]:
    required = (("calvano", "TQL"), ("calvano", "DQN"))
    missing = [key for key in required if key not in populations]
    if missing:
        raise RuntimeError(f"Missing required populations: {missing}")
    return [("mixed", "calvano", "DQN")]


def main() -> None:
    args = parse_args()
    args.input_root = args.input_root.expanduser().resolve()
    if args.tql_input_root is not None:
        args.tql_input_root = args.tql_input_root.expanduser().resolve()
    if args.dqn_input_root is not None:
        args.dqn_input_root = args.dqn_input_root.expanduser().resolve()
    args.output_root = args.output_root.expanduser().resolve()
    needs_fallback_root = (
        args.tql_input_root is None or args.dqn_input_root is None
    )
    if needs_fallback_root and not args.input_root.is_dir():
        raise FileNotFoundError(f"Input root does not exist: {args.input_root}")
    if args.tql_input_root is not None and not args.tql_input_root.is_dir():
        raise FileNotFoundError(
            f"TQL input root does not exist: {args.tql_input_root}"
        )
    if args.dqn_input_root is not None and not args.dqn_input_root.is_dir():
        raise FileNotFoundError(
            f"DQN input root does not exist: {args.dqn_input_root}"
        )
    args.output_root.mkdir(parents=True, exist_ok=True)

    populations = discover_required_populations(args)
    jobs = requested_jobs(args, populations)
    needs_rl = any(kind == "mixed" for kind, _, _ in jobs)

    if not args.aggregate_only:
        if needs_rl:
            if not ray.is_initialized():
                ray.init(ignore_reinit_error=True, include_dashboard=False)
            core.register_env(
                "bertrand", lambda config: core.BertrandEnvironment_All(config)
            )
        try:
            for kind, env_type, opponent in jobs:
                tql_policies = populations[(env_type, "TQL")]
                if kind == "homogeneous":
                    evaluate_tql_population(args, env_type, tql_policies)
                else:
                    assert opponent is not None
                    evaluate_tql_vs_rl(
                        args,
                        env_type,
                        opponent,
                        tql_policies,
                        populations[(env_type, opponent)],
                    )
        finally:
            if needs_rl:
                ray.shutdown()

    if args.aggregate_only or args.shard_count == 1:
        for kind, env_type, opponent in jobs:
            tql_policies = populations[(env_type, "TQL")]
            if kind == "homogeneous":
                core.aggregate_population(
                    args, (env_type, "TQL"), tql_policies
                )
            else:
                assert opponent is not None
                aggregate_tql_vs_rl(
                    args,
                    env_type,
                    opponent,
                    tql_policies,
                    populations[(env_type, opponent)],
                )
    else:
        print(
            "[SHARD COMPLETE] Run every shard, then call this script with "
            "--aggregate_only and the same --shard_count."
        )


if __name__ == "__main__":
    main()
