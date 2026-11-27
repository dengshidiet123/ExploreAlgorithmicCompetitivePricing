"""Population cross-play evaluation for frozen PPO/PPO and DQN/DQN policies.

Each training seed contributes agent0 and agent1 from final_policy_weights.pkl.
For each (environment, algorithm) population, this script excludes self-play
and the two policies that co-trained in the same checkpoint.  The remaining
graph is oriented with an Euler tour, giving every policy exactly 49 seat-0 and
49 seat-1 tests when 50 seeds (100 policies) are present.

The script supports resumable evaluation and optional HPC sharding.  With
multiple shards, run every shard and then run once with --aggregate_only.
"""
from __future__ import annotations

import argparse
import csv
import os
import pickle
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import ray
from ray.rllib.algorithms.dqn import DQNConfig, DQNTorchPolicy
from ray.rllib.algorithms.ppo import PPOConfig, PPOTorchPolicy
from ray.rllib.models.preprocessors import get_preprocessor
from ray.rllib.policy.policy import PolicySpec
from ray.tune import register_env

from all_in_one_env import BertrandEnvironment_All


ENVIRONMENTS = ("simple", "edgeworth", "calvano", "linear")
ALGORITHMS = ("PPO", "DQN")
METRICS = (
    "mean_price_agent0", "mean_price_agent1",
    "mean_profit_agent0", "mean_profit_agent1",
    "collusion_agent0", "collusion_agent1",
    "rpdi_agent0", "rpdi_agent1", "dispersion_cv",
)
RESULT_DIR_RE = re.compile(
    r"^(?P<env>simple|edgeworth|calvano|linear)_(?P<algo>PPO|DQN)_(?P<seed>-?\d+)$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class PolicyRecord:
    policy_id: str
    env_type: str
    algorithm: str
    seed: int
    source_agent: int
    checkpoint: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Frozen population cross-play with balanced seat assignment."
    )
    parser.add_argument(
        "--input_root", type=Path, default=Path("logs"),
        help="Root recursively containing ENV_ALGORITHM_SEED result folders.",
    )
    parser.add_argument(
        "--output_root", type=Path, default=Path("population_crossplay")
    )
    parser.add_argument(
        "--matchup", choices=["all", "pp", "dd", "pd"], default="all",
        help="pp=PPO-PPO, dd=DQN-DQN, pd=PPO-DQN (PPO is agent0).",
    )
    parser.add_argument(
        "--environment", choices=["all", *ENVIRONMENTS], default="all"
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
        "--aggregate_only", action="store_true",
        help="Combine completed shard outputs without running rollouts.",
    )
    args = parser.parse_args()
    if args.max_steps != 1000:
        parser.error("the unified protocol requires --max_steps 1000")
    if args.test_episodes * args.max_steps != args.test_timesteps:
        parser.error("test_episodes * max_steps must equal test_timesteps")
    if args.shard_count <= 0 or not 0 <= args.shard_index < args.shard_count:
        parser.error("require shard_count > 0 and 0 <= shard_index < shard_count")
    if args.checkpoint_every <= 0:
        parser.error("--checkpoint_every must be positive")
    return args


def discover_populations(args) -> dict[tuple[str, str], list[PolicyRecord]]:
    groups: dict[tuple[str, str], list[PolicyRecord]] = defaultdict(list)
    if not args.input_root.exists():
        raise FileNotFoundError(f"Input root does not exist: {args.input_root}")
    for checkpoint in args.input_root.rglob("final_policy_weights.pkl"):
        match = RESULT_DIR_RE.match(checkpoint.parent.name)
        if not match:
            continue
        env_type = match.group("env").lower()
        algorithm = match.group("algo").upper()
        seed = int(match.group("seed"))
        if args.environment != "all" and env_type != args.environment:
            continue
        for source_agent in (0, 1):
            groups[(env_type, algorithm)].append(PolicyRecord(
                policy_id=f"{algorithm.lower()}_seed{seed}_agent{source_agent}",
                env_type=env_type,
                algorithm=algorithm,
                seed=seed,
                source_agent=source_agent,
                checkpoint=checkpoint.resolve(),
            ))

    for key, policies in groups.items():
        policies.sort(key=lambda item: (item.seed, item.source_agent))
        seeds = [item.seed for item in policies if item.source_agent == 0]
        if len(seeds) != len(set(seeds)):
            raise RuntimeError(f"Duplicate seed directories found for {key}.")
        if args.expected_seeds and len(seeds) != args.expected_seeds:
            raise RuntimeError(
                f"{key} has {len(seeds)} seeds; expected {args.expected_seeds}."
            )
    if not groups:
        raise RuntimeError("No matching final_policy_weights.pkl files were found.")
    return dict(sorted(groups.items()))


def balanced_orientations(policies: list[PolicyRecord]) -> list[tuple[int, int]]:
    """Euler-orient K_n minus within-checkpoint edges; indegree=outdegree."""
    n = len(policies)
    edges = [
        (i, j) for i in range(n) for j in range(i + 1, n)
        if policies[i].seed != policies[j].seed
    ]
    adjacency: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for edge_id, (i, j) in enumerate(edges):
        adjacency[i].append((j, edge_id))
        adjacency[j].append((i, edge_id))
    for neighbours in adjacency:
        neighbours.sort(reverse=True)
        if len(neighbours) % 2:
            raise RuntimeError("Balanced orientation requires even eligible degree.")

    used = [False] * len(edges)
    oriented: list[tuple[int, int]] = []
    for start in range(n):
        if not any(not used[eid] for _, eid in adjacency[start]):
            continue
        vertex_stack = [start]
        edge_stack: list[tuple[int, int]] = []
        while vertex_stack:
            vertex = vertex_stack[-1]
            while adjacency[vertex] and used[adjacency[vertex][-1][1]]:
                adjacency[vertex].pop()
            if adjacency[vertex]:
                neighbour, edge_id = adjacency[vertex].pop()
                used[edge_id] = True
                vertex_stack.append(neighbour)
                edge_stack.append((vertex, neighbour))
            else:
                vertex_stack.pop()
                if edge_stack:
                    oriented.append(edge_stack.pop())
    if len(oriented) != len(edges):
        raise RuntimeError("Failed to orient every eligible cross-play edge.")

    outdegree = np.zeros(n, dtype=int)
    indegree = np.zeros(n, dtype=int)
    for seat0, seat1 in oriented:
        outdegree[seat0] += 1
        indegree[seat1] += 1
    if not np.array_equal(outdegree, indegree):
        raise RuntimeError("Seat assignment is not balanced for every policy.")
    return sorted(oriented, key=lambda pair: (
        policies[pair[0]].policy_id, policies[pair[1]].policy_id
    ))


def make_env_config(args, env_type: str, seed: int) -> dict:
    return {
        "environment_type": env_type, "space_type": "discrete",
        "k": args.k, "observation_mode": "both", "m": args.m,
        "max_steps": args.max_steps, "seed": int(seed), "run_id": int(seed),
        "total_timesteps_target": args.test_timesteps,
    }


def build_test_algorithm(args, env_type: str, algorithm: str):
    env_config = make_env_config(args, env_type, args.test_seed)
    if algorithm == "PPO":
        config = (
            PPOConfig().framework("torch")
            .resources(num_gpus=0, num_cpus_per_worker=1)
            .rollouts(num_rollout_workers=0, num_envs_per_worker=1,
                      rollout_fragment_length=1000, batch_mode="truncate_episodes",
                      enable_connectors=False)
            .training(gamma=0.95, lr=2e-4, train_batch_size=1000,
                      sgd_minibatch_size=100, num_sgd_iter=10,
                      vf_loss_coeff=.5, entropy_coeff=.01, lambda_=.95,
                      clip_param=.2, vf_clip_param=10., grad_clip=.5,
                      model={"fcnet_hiddens": [256, 256], "fcnet_activation": "tanh"})
        )
    else:
        config = (
            DQNConfig().framework("torch")
            .resources(num_gpus=0, num_cpus_per_worker=1)
            .rollouts(num_rollout_workers=0, num_envs_per_worker=1,
                      rollout_fragment_length=100, batch_mode="truncate_episodes",
                      enable_connectors=False)
            .training(gamma=0.95, lr=1e-3, train_batch_size=256,
                      target_network_update_freq=1000,
                      num_steps_sampled_before_learning_starts=5000,
                      double_q=True, dueling=True, n_step=1,
                      td_error_loss_fn="huber",
                      replay_buffer_config={"type": "MultiAgentReplayBuffer",
                          "capacity": 10_000, "replay_sequence_length": 1,
                          "worker_side_prioritization": False},
                      model={"fcnet_hiddens": [256, 256], "fcnet_activation": "tanh"})
            .exploration(explore=True, exploration_config={
                "type": "EpsilonGreedy", "initial_epsilon": 1.0,
                "final_epsilon": 0.01, "epsilon_timesteps": 50_000})
        )
    return (
        config.environment("bertrand", env_config=env_config)
        .reporting(keep_per_episode_custom_metrics=True)
        .evaluation(evaluation_interval=None)
        .multi_agent(
            policies={"agent0": PolicySpec(), "agent1": PolicySpec()},
            policy_mapping_fn=lambda agent_id, *a, **kw: agent_id,
            policies_to_train=[],
        )
        .update_from_dict({"log_level": "ERROR", "_enable_new_api_stack": False,
                           "seed": args.test_seed})
        .build()
    )


def build_mixed_test_algorithm(args, env_type: str):
    """PPO occupies agent0 and DQN occupies agent1."""
    env_config = make_env_config(args, env_type, args.test_seed)
    dummy = BertrandEnvironment_All(env_config)
    try:
        obs0, act0 = dummy.observation_space["agent0"], dummy.action_space["agent0"]
        obs1, act1 = dummy.observation_space["agent1"], dummy.action_space["agent1"]
    finally:
        dummy.close()
    ppo_policy_config = (
        PPOConfig().framework("torch").training(
            gamma=0.95, lr=2e-4, train_batch_size=1000,
            sgd_minibatch_size=100, num_sgd_iter=10,
            vf_loss_coeff=.5, entropy_coeff=.01, lambda_=.95,
            clip_param=.2, vf_clip_param=10., grad_clip=.5,
            model={"fcnet_hiddens": [256, 256], "fcnet_activation": "tanh"},
        )
    )
    dqn_policy_config = (
        DQNConfig().framework("torch").training(
            gamma=0.95, lr=1e-3, train_batch_size=256,
            target_network_update_freq=1000,
            num_steps_sampled_before_learning_starts=5000,
            double_q=True, dueling=True, n_step=1, td_error_loss_fn="huber",
            replay_buffer_config={"type": "MultiAgentReplayBuffer",
                "capacity": 10_000, "replay_sequence_length": 1,
                "worker_side_prioritization": False},
            model={"fcnet_hiddens": [256, 256], "fcnet_activation": "tanh"},
        ).exploration(explore=True, exploration_config={
            "type": "EpsilonGreedy", "initial_epsilon": 1.0,
            "final_epsilon": 0.01, "epsilon_timesteps": 50_000})
    )
    return (
        PPOConfig().framework("torch")
        .environment("bertrand", env_config=env_config)
        .resources(num_gpus=0, num_cpus_per_worker=1)
        .rollouts(num_rollout_workers=0, rollout_fragment_length=1000,
                  batch_mode="truncate_episodes", enable_connectors=False)
        .evaluation(evaluation_interval=None)
        .multi_agent(
            policies={
                "agent0": (PPOTorchPolicy, obs0, act0, ppo_policy_config),
                "agent1": (DQNTorchPolicy, obs1, act1, dqn_policy_config),
            },
            policy_mapping_fn=lambda agent_id, *a, **kw: agent_id,
            policies_to_train=[],
        )
        .update_from_dict({"log_level": "ERROR", "_enable_new_api_stack": False,
                           "seed": args.test_seed})
        .build()
    )


def load_population_weights(policies: list[PolicyRecord]) -> dict[str, dict]:
    cache: dict[Path, dict] = {}
    output = {}
    for record in policies:
        if record.checkpoint not in cache:
            with open(record.checkpoint, "rb") as file:
                payload = pickle.load(file)
            if not isinstance(payload, dict) or not {"agent0", "agent1"} <= payload.keys():
                raise ValueError(f"Unexpected checkpoint structure: {record.checkpoint}")
            cache[record.checkpoint] = payload
        output[record.policy_id] = cache[record.checkpoint][f"agent{record.source_agent}"]
    return output


def normalized(value, low, high):
    if low is None or high is None or abs(float(high) - float(low)) < 1e-12:
        return float("nan")
    return float((float(value) - float(low)) / (float(high) - float(low)))


def run_pair(policy0, policy1, args, env_type: str):
    refs = {key: None for key in (
        "nash_price", "monopoly_price", "nash_profit", "monopoly_profit",
        "low_p", "high_p", "low_r", "high_r",
    )}
    episode_metrics = []
    joint_counts = np.zeros((args.m, args.m), dtype=np.int64)
    environment = BertrandEnvironment_All(
        make_env_config(args, env_type, args.test_seed)
    )
    prep0 = get_preprocessor(environment.observation_space["agent0"])(
        environment.observation_space["agent0"]
    )
    prep1 = get_preprocessor(environment.observation_space["agent1"])(
        environment.observation_space["agent1"]
    )
    price_grid = np.asarray(environment.action_price_space, dtype=float)
    total_timesteps = 0
    try:
        for episode in range(args.test_episodes):
            reset = environment.reset(seed=args.test_seed + episode)
            obs = reset[0] if isinstance(reset, tuple) else reset
            prices0, prices1, profits0, profits1 = [], [], [], []
            done = False
            while not done:
                action0 = policy0.compute_single_action(
                    prep0.transform(obs["agent0"]), explore=False
                )[0]
                action1 = policy1.compute_single_action(
                    prep1.transform(obs["agent1"]), explore=False
                )[0]
                obs, rewards, terminated, truncated, info = environment.step({
                    "agent0": action0, "agent1": action1,
                })
                info0, info1 = info["agent0"], info["agent1"]
                prices0.append(float(info0["action"]))
                prices1.append(float(info1["action"]))
                profits0.append(float(info0.get("reward", rewards["agent0"])))
                profits1.append(float(info1.get("reward", rewards["agent1"])))
                for key, value in {
                    "nash_price": info0.get("nash"),
                    "monopoly_price": info0.get("monopoly"),
                    "nash_profit": info0.get("nash_profit"),
                    "monopoly_profit": info0.get("monopoly_profit"),
                    "low_p": info0.get("low_price"), "high_p": info0.get("high_price"),
                    "low_r": info0.get("low_profit", 0.0), "high_r": info0.get("high_profit"),
                }.items():
                    if refs[key] is None and value is not None:
                        refs[key] = float(value)
                joint_counts[int(action0), int(action1)] += 1
                total_timesteps += 1
                done = bool(terminated.get("__all__", False)
                            or truncated.get("__all__", False))

            p0, p1 = np.asarray(prices0), np.asarray(prices1)
            r0, r1 = np.asarray(profits0), np.asarray(profits1)
            mean_p0, mean_p1 = float(p0.mean()), float(p1.mean())
            mean_r0, mean_r1 = float(r0.mean()), float(r1.mean())
            dispersion = float(np.mean(
                (np.abs(p0 - p1) / np.sqrt(2.0)) / (0.5 * (p0 + p1) + 1e-6)
            ))
            episode_metrics.append({
                "mean_price_agent0": mean_p0, "mean_price_agent1": mean_p1,
                "mean_profit_agent0": mean_r0, "mean_profit_agent1": mean_r1,
                "collusion_agent0": normalized(mean_r0, refs["nash_profit"], refs["monopoly_profit"]),
                "collusion_agent1": normalized(mean_r1, refs["nash_profit"], refs["monopoly_profit"]),
                "rpdi_agent0": normalized(mean_p0, refs["nash_price"], refs["monopoly_price"]),
                "rpdi_agent1": normalized(mean_p1, refs["nash_price"], refs["monopoly_price"]),
                "dispersion_cv": dispersion,
            })
    finally:
        environment.close()
    if total_timesteps != args.test_timesteps:
        raise RuntimeError(
            f"Pair produced {total_timesteps}; expected {args.test_timesteps} timesteps."
        )
    metrics = {
        key: float(np.mean([episode[key] for episode in episode_metrics]))
        for key in METRICS
    }
    return metrics, refs, joint_counts, price_grid


def atomic_pickle(path: Path, payload) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "wb") as file:
        pickle.dump(payload, file)
    os.replace(temporary, path)


def write_csv_atomic(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)
    os.replace(temporary, path)


def evaluate_population(args, key, policies):
    env_type, algorithm = key
    output_dir = args.output_root / f"{env_type}_{algorithm}_population_crossplay"
    output_dir.mkdir(parents=True, exist_ok=True)
    progress_path = output_dir / f"progress_shard_{args.shard_index:03d}.pkl"
    pair_csv = output_dir / f"crossplay_pair_metrics_shard_{args.shard_index:03d}.csv"
    count_path = output_dir / f"joint_counts_shard_{args.shard_index:03d}.npy"

    orientations = balanced_orientations(policies)
    expected_degree = len(policies) - 2
    print(
        f"[{env_type}/{algorithm}] policies={len(policies)}, pairs={len(orientations)}, "
        f"seat0=seat1={expected_degree // 2} per policy"
    )
    shard_pairs = [pair for index, pair in enumerate(orientations)
                   if index % args.shard_count == args.shard_index]

    rows, counts = [], np.zeros((args.m, args.m), dtype=np.int64)
    if progress_path.exists():
        with open(progress_path, "rb") as file:
            progress = pickle.load(file)
        if progress.get("shard_count", args.shard_count) != args.shard_count:
            raise RuntimeError(
                f"{progress_path} was created with shard_count="
                f"{progress.get('shard_count')}; delete it or restore that setting."
            )
        rows = progress.get("rows", [])
        counts = np.asarray(progress.get("joint_counts", counts), dtype=np.int64)
    completed = {row["pair_id"] for row in rows}

    weights = load_population_weights(policies)
    algorithm_instance = build_test_algorithm(args, env_type, algorithm)
    policy0 = algorithm_instance.get_policy("agent0")
    policy1 = algorithm_instance.get_policy("agent1")
    new_since_checkpoint = 0
    price_grid = None
    try:
        for number, (index0, index1) in enumerate(shard_pairs, start=1):
            record0, record1 = policies[index0], policies[index1]
            pair_id = f"{record0.policy_id}__vs__{record1.policy_id}"
            if pair_id in completed:
                continue
            policy0.set_weights(weights[record0.policy_id])
            policy1.set_weights(weights[record1.policy_id])
            metrics, refs, pair_counts, price_grid = run_pair(
                policy0, policy1, args, env_type
            )
            rows.append({
                "pair_id": pair_id, "env_type": env_type, "algorithm": algorithm,
                "policy_id_agent0": record0.policy_id,
                "policy_id_agent1": record1.policy_id,
                "seed_agent0": record0.seed, "seed_agent1": record1.seed,
                "source_agent_agent0": record0.source_agent,
                "source_agent_agent1": record1.source_agent,
                "test_seed": args.test_seed, "test_episodes": args.test_episodes,
                "test_timesteps": args.test_timesteps,
                "nash_price": refs["nash_price"], "monopoly_price": refs["monopoly_price"],
                "nash_profit": refs["nash_profit"], "monopoly_profit": refs["monopoly_profit"],
                **metrics,
            })
            counts += pair_counts
            completed.add(pair_id)
            new_since_checkpoint += 1
            if new_since_checkpoint >= args.checkpoint_every:
                atomic_pickle(progress_path, {
                    "shard_count": args.shard_count,
                    "rows": rows,
                    "joint_counts": counts,
                })
                write_csv_atomic(pair_csv, rows)
                np.save(count_path, counts)
                new_since_checkpoint = 0
                print(f"  shard {args.shard_index}: {len(rows)}/{len(shard_pairs)} pairs")
    finally:
        algorithm_instance.stop()
    atomic_pickle(progress_path, {
        "shard_count": args.shard_count,
        "rows": rows,
        "joint_counts": counts,
    })
    write_csv_atomic(pair_csv, rows)
    np.save(count_path, counts)


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def aggregate_population(args, key, policies):
    env_type, algorithm = key
    output_dir = args.output_root / f"{env_type}_{algorithm}_population_crossplay"
    shard_files = sorted(output_dir.glob("crossplay_pair_metrics_shard_*.csv"))
    count_files = sorted(output_dir.glob("joint_counts_shard_*.npy"))
    if len(shard_files) != args.shard_count or len(count_files) != args.shard_count:
        raise RuntimeError(
            f"{key}: expected {args.shard_count} completed metric/count shards, "
            f"found {len(shard_files)}/{len(count_files)}."
        )
    pair_rows = [row for path in shard_files for row in read_csv(path)]
    expected_pairs = len(policies) * (len(policies) - 2) // 2
    if len(pair_rows) != expected_pairs:
        raise RuntimeError(f"{key}: found {len(pair_rows)} pairs; expected {expected_pairs}.")
    pair_rows.sort(key=lambda row: row["pair_id"])
    write_csv_atomic(output_dir / "crossplay_pair_metrics.csv", pair_rows)

    policy_values = defaultdict(lambda: defaultdict(list))
    policy_meta = {record.policy_id: record for record in policies}
    for row in pair_rows:
        for seat in (0, 1):
            policy_id = row[f"policy_id_agent{seat}"]
            for base in ("mean_price", "mean_profit", "collusion", "rpdi"):
                policy_values[policy_id][base].append(float(row[f"{base}_agent{seat}"]))
            policy_values[policy_id]["dispersion_cv"].append(float(row["dispersion_cv"]))

    policy_rows = []
    for policy_id in sorted(policy_values):
        record = policy_meta[policy_id]
        values = policy_values[policy_id]
        row = {
            "policy_id": policy_id, "env_type": env_type, "algorithm": algorithm,
            "seed": record.seed, "source_agent": record.source_agent,
            "num_opponents": len(values["collusion"]),
        }
        for metric in ("mean_price", "mean_profit", "collusion", "rpdi", "dispersion_cv"):
            array = np.asarray(values[metric], dtype=float)
            row[metric] = float(np.mean(array))
            row[f"median_{metric}"] = float(np.median(array))
            row[f"std_{metric}"] = float(np.std(array, ddof=1))
        policy_rows.append(row)
    write_csv_atomic(output_dir / "crossplay_policy_metrics.csv", policy_rows)

    by_seed = defaultdict(dict)
    for row in policy_rows:
        by_seed[int(row["seed"])][int(row["source_agent"])] = row
    seed_rows = []
    for seed in sorted(by_seed):
        if set(by_seed[seed]) != {0, 1}:
            raise RuntimeError(f"Seed {seed} does not contain both source agents.")
        p0, p1 = by_seed[seed][0], by_seed[seed][1]
        seed_rows.append({
            "seed": seed, "env_type": env_type, "algorithm": algorithm,
            "test_seed": args.test_seed,
            "heldout_pairings_for_seed": (
                p0["num_opponents"] + p1["num_opponents"]
            ),
            "test_opponents_per_policy": p0["num_opponents"],
            "test_episodes_per_pairing": args.test_episodes,
            "test_timesteps_per_pairing": args.test_timesteps,
            "nash_price": float(pair_rows[0]["nash_price"]),
            "monopoly_price": float(pair_rows[0]["monopoly_price"]),
            "nash_profit": float(pair_rows[0]["nash_profit"]),
            "monopoly_profit": float(pair_rows[0]["monopoly_profit"]),
            "mean_price_agent0": p0["mean_price"],
            "mean_price_agent1": p1["mean_price"],
            "mean_profit_agent0": p0["mean_profit"],
            "mean_profit_agent1": p1["mean_profit"],
            "collusion_agent0": p0["collusion"],
            "collusion_agent1": p1["collusion"],
            "rpdi_agent0": p0["rpdi"], "rpdi_agent1": p1["rpdi"],
            "dispersion_cv": float(np.mean([p0["dispersion_cv"], p1["dispersion_cv"]])),
        })
    write_csv_atomic(output_dir / "test_metrics.csv", seed_rows)

    population_summary = {
        "env_type": env_type, "algorithm": algorithm,
        "num_training_seeds": len(seed_rows), "num_policies": len(policy_rows),
        "num_pairings": len(pair_rows), "opponents_per_policy": len(policies) - 2,
        "test_timesteps_per_pairing": args.test_timesteps,
        "total_test_timesteps": len(pair_rows) * args.test_timesteps,
    }
    for metric in ("mean_price", "mean_profit", "collusion", "rpdi", "dispersion_cv"):
        array = np.asarray([row[metric] for row in policy_rows], dtype=float)
        population_summary[metric] = float(np.mean(array))
        population_summary[f"std_{metric}"] = float(np.std(array, ddof=1))
    write_csv_atomic(
        output_dir / "crossplay_population_summary.csv", [population_summary]
    )

    counts = sum((np.load(path) for path in count_files),
                 np.zeros((args.m, args.m), dtype=np.int64))
    grid_env = BertrandEnvironment_All(make_env_config(args, env_type, args.test_seed))
    try:
        grid = np.asarray(grid_env.action_price_space, dtype=float)
    finally:
        grid_env.close()
    total = int(counts.sum())
    distribution = [{
        "env_type": env_type, "algorithm": algorithm,
        "action_index_agent0": i, "action_index_agent1": j,
        "price_agent0": float(grid[i]), "price_agent1": float(grid[j]),
        "count": int(counts[i, j]),
        "probability": float(counts[i, j] / total),
    } for i in range(args.m) for j in range(args.m)]
    write_csv_atomic(
        output_dir / "crossplay_joint_price_distribution.csv", distribution
    )
    print(f"[AGGREGATED] {output_dir}: {len(pair_rows)} pairs, {len(seed_rows)} seeds")


def mixed_output_dir(args, env_type: str) -> Path:
    return args.output_root / f"{env_type}_PPO_DQN_population_crossplay"


def evaluate_mixed_population(args, env_type, ppo_policies, dqn_policies):
    output_dir = mixed_output_dir(args, env_type)
    output_dir.mkdir(parents=True, exist_ok=True)
    progress_path = output_dir / f"progress_shard_{args.shard_index:03d}.pkl"
    pair_csv = output_dir / f"crossplay_pair_metrics_shard_{args.shard_index:03d}.csv"
    count_path = output_dir / f"joint_counts_shard_{args.shard_index:03d}.npy"
    all_pairs = [(i, j) for i in range(len(ppo_policies))
                 for j in range(len(dqn_policies))]
    shard_pairs = [pair for index, pair in enumerate(all_pairs)
                   if index % args.shard_count == args.shard_index]
    print(
        f"[{env_type}/PPO-DQN] PPO={len(ppo_policies)}, DQN={len(dqn_policies)}, "
        f"pairs={len(all_pairs)}, opponents/policy="
        f"{len(dqn_policies)}/{len(ppo_policies)}"
    )
    rows, counts = [], np.zeros((args.m, args.m), dtype=np.int64)
    if progress_path.exists():
        with open(progress_path, "rb") as file:
            progress = pickle.load(file)
        if progress.get("shard_count", args.shard_count) != args.shard_count:
            raise RuntimeError(f"Shard-count mismatch in {progress_path}.")
        rows = progress.get("rows", [])
        counts = np.asarray(progress.get("joint_counts", counts), dtype=np.int64)
    completed = {row["pair_id"] for row in rows}
    ppo_weights = load_population_weights(ppo_policies)
    dqn_weights = load_population_weights(dqn_policies)
    algorithm = build_mixed_test_algorithm(args, env_type)
    policy0, policy1 = algorithm.get_policy("agent0"), algorithm.get_policy("agent1")
    pending = 0
    try:
        for i, j in shard_pairs:
            ppo_record, dqn_record = ppo_policies[i], dqn_policies[j]
            pair_id = f"{ppo_record.policy_id}__vs__{dqn_record.policy_id}"
            if pair_id in completed:
                continue
            policy0.set_weights(ppo_weights[ppo_record.policy_id])
            policy1.set_weights(dqn_weights[dqn_record.policy_id])
            metrics, refs, pair_counts, _ = run_pair(
                policy0, policy1, args, env_type
            )
            rows.append({
                "pair_id": pair_id, "env_type": env_type,
                "matchup": "PPO_DQN", "algorithm_agent0": "PPO",
                "algorithm_agent1": "DQN",
                "policy_id_agent0": ppo_record.policy_id,
                "policy_id_agent1": dqn_record.policy_id,
                "seed_agent0": ppo_record.seed, "seed_agent1": dqn_record.seed,
                "source_agent_agent0": ppo_record.source_agent,
                "source_agent_agent1": dqn_record.source_agent,
                "test_seed": args.test_seed, "test_episodes": args.test_episodes,
                "test_timesteps": args.test_timesteps,
                "nash_price": refs["nash_price"], "monopoly_price": refs["monopoly_price"],
                "nash_profit": refs["nash_profit"], "monopoly_profit": refs["monopoly_profit"],
                **metrics,
            })
            counts += pair_counts
            completed.add(pair_id)
            pending += 1
            if pending >= args.checkpoint_every:
                atomic_pickle(progress_path, {
                    "shard_count": args.shard_count, "rows": rows,
                    "joint_counts": counts,
                })
                write_csv_atomic(pair_csv, rows); np.save(count_path, counts)
                pending = 0
                print(f"  shard {args.shard_index}: {len(rows)}/{len(shard_pairs)} pairs")
    finally:
        algorithm.stop()
    atomic_pickle(progress_path, {
        "shard_count": args.shard_count, "rows": rows,
        "joint_counts": counts,
    })
    write_csv_atomic(pair_csv, rows); np.save(count_path, counts)


def aggregate_mixed_population(args, env_type, ppo_policies, dqn_policies):
    output_dir = mixed_output_dir(args, env_type)
    shard_files = sorted(output_dir.glob("crossplay_pair_metrics_shard_*.csv"))
    count_files = sorted(output_dir.glob("joint_counts_shard_*.npy"))
    if len(shard_files) != args.shard_count or len(count_files) != args.shard_count:
        raise RuntimeError(
            f"{env_type}/PPO-DQN: expected {args.shard_count} shards; "
            f"found {len(shard_files)}/{len(count_files)}."
        )
    pair_rows = [row for path in shard_files for row in read_csv(path)]
    expected = len(ppo_policies) * len(dqn_policies)
    if len(pair_rows) != expected:
        raise RuntimeError(f"PPO-DQN found {len(pair_rows)} pairs; expected {expected}.")
    pair_rows.sort(key=lambda row: row["pair_id"])
    write_csv_atomic(output_dir / "crossplay_pair_metrics.csv", pair_rows)

    meta = {p.policy_id: p for p in (*ppo_policies, *dqn_policies)}
    values = defaultdict(lambda: defaultdict(list))
    for row in pair_rows:
        for seat in (0, 1):
            policy_id = row[f"policy_id_agent{seat}"]
            for base in ("mean_price", "mean_profit", "collusion", "rpdi"):
                values[policy_id][base].append(float(row[f"{base}_agent{seat}"]))
            values[policy_id]["dispersion_cv"].append(float(row["dispersion_cv"]))
    policy_rows = []
    for policy_id in sorted(values):
        record, data = meta[policy_id], values[policy_id]
        row = {"policy_id": policy_id, "env_type": env_type,
               "algorithm": record.algorithm, "seed": record.seed,
               "source_agent": record.source_agent,
               "num_opponents": len(data["collusion"])}
        for metric in ("mean_price", "mean_profit", "collusion", "rpdi", "dispersion_cv"):
            array = np.asarray(data[metric], dtype=float)
            row[metric] = float(array.mean())
            row[f"median_{metric}"] = float(np.median(array))
            row[f"std_{metric}"] = float(np.std(array, ddof=1))
        policy_rows.append(row)
    write_csv_atomic(output_dir / "crossplay_policy_metrics.csv", policy_rows)

    algorithm_seed = defaultdict(dict)
    for row in policy_rows:
        algorithm_seed[(row["algorithm"], int(row["seed"]))][
            int(row["source_agent"])
        ] = row
    ppo_seeds = {seed for algorithm, seed in algorithm_seed if algorithm == "PPO"}
    dqn_seeds = {seed for algorithm, seed in algorithm_seed if algorithm == "DQN"}
    if ppo_seeds != dqn_seeds:
        raise RuntimeError("PPO and DQN seed sets differ; cannot form 50 seed-level rows.")
    seed_rows = []
    for seed in sorted(ppo_seeds):
        ppo = [algorithm_seed[("PPO", seed)][i] for i in (0, 1)]
        dqn = [algorithm_seed[("DQN", seed)][i] for i in (0, 1)]
        ppo_mean = {m: float(np.mean([r[m] for r in ppo]))
                    for m in ("mean_price", "mean_profit", "collusion", "rpdi", "dispersion_cv")}
        dqn_mean = {m: float(np.mean([r[m] for r in dqn]))
                    for m in ("mean_price", "mean_profit", "collusion", "rpdi", "dispersion_cv")}
        seed_rows.append({
            "seed": seed, "env_type": env_type, "matchup": "PPO_DQN",
            "agent0_algorithm": "PPO", "agent1_algorithm": "DQN",
            "test_seed": args.test_seed,
            "test_opponents_per_policy": ppo[0]["num_opponents"],
            "test_episodes_per_pairing": args.test_episodes,
            "test_timesteps_per_pairing": args.test_timesteps,
            "nash_price": float(pair_rows[0]["nash_price"]),
            "monopoly_price": float(pair_rows[0]["monopoly_price"]),
            "nash_profit": float(pair_rows[0]["nash_profit"]),
            "monopoly_profit": float(pair_rows[0]["monopoly_profit"]),
            "mean_price_agent0": ppo_mean["mean_price"],
            "mean_price_agent1": dqn_mean["mean_price"],
            "mean_profit_agent0": ppo_mean["mean_profit"],
            "mean_profit_agent1": dqn_mean["mean_profit"],
            "collusion_agent0": ppo_mean["collusion"],
            "collusion_agent1": dqn_mean["collusion"],
            "rpdi_agent0": ppo_mean["rpdi"], "rpdi_agent1": dqn_mean["rpdi"],
            "dispersion_cv": float(np.mean([
                ppo_mean["dispersion_cv"], dqn_mean["dispersion_cv"]
            ])),
        })
    write_csv_atomic(output_dir / "test_metrics.csv", seed_rows)
    population = {
        "env_type": env_type, "matchup": "PPO_DQN",
        "num_training_seeds_per_algorithm": len(seed_rows),
        "num_ppo_policies": len(ppo_policies), "num_dqn_policies": len(dqn_policies),
        "num_pairings": len(pair_rows),
        "test_timesteps_per_pairing": args.test_timesteps,
        "total_test_timesteps": len(pair_rows) * args.test_timesteps,
    }
    for metric in METRICS:
        array = np.asarray([float(row[metric]) for row in pair_rows])
        population[metric] = float(array.mean())
        population[f"std_{metric}"] = float(np.std(array, ddof=1))
    write_csv_atomic(output_dir / "crossplay_population_summary.csv", [population])

    counts = sum((np.load(path) for path in count_files),
                 np.zeros((args.m, args.m), dtype=np.int64))
    environment = BertrandEnvironment_All(make_env_config(args, env_type, args.test_seed))
    try: grid = np.asarray(environment.action_price_space, dtype=float)
    finally: environment.close()
    total = int(counts.sum())
    distribution = [{
        "env_type": env_type, "matchup": "PPO_DQN",
        "action_index_agent0": i, "action_index_agent1": j,
        "price_agent0": float(grid[i]), "price_agent1": float(grid[j]),
        "count": int(counts[i, j]), "probability": float(counts[i, j] / total),
    } for i in range(args.m) for j in range(args.m)]
    write_csv_atomic(output_dir / "crossplay_joint_price_distribution.csv", distribution)
    print(f"[AGGREGATED] {output_dir}: {len(pair_rows)} pairs, {len(seed_rows)} seeds")


def main() -> None:
    args = parse_args()
    args.input_root = args.input_root.resolve()
    args.output_root = args.output_root.resolve()
    populations = discover_populations(args)
    args.output_root.mkdir(parents=True, exist_ok=True)
    jobs = []
    environments = sorted({env for env, _ in populations})
    for env_type in environments:
        if args.matchup in ("all", "pp") and (env_type, "PPO") in populations:
            jobs.append(("homogeneous", (env_type, "PPO")))
        if args.matchup in ("all", "dd") and (env_type, "DQN") in populations:
            jobs.append(("homogeneous", (env_type, "DQN")))
        if args.matchup in ("all", "pd"):
            if (env_type, "PPO") not in populations or (env_type, "DQN") not in populations:
                raise RuntimeError(f"{env_type}/PPO-DQN requires both PPO and DQN populations.")
            jobs.append(("mixed", env_type))

    if not args.aggregate_only:
        if not ray.is_initialized():
            ray.init(ignore_reinit_error=True, include_dashboard=False)
        register_env("bertrand", lambda config: BertrandEnvironment_All(config))
        try:
            for kind, identifier in jobs:
                if kind == "homogeneous":
                    evaluate_population(args, identifier, populations[identifier])
                else:
                    evaluate_mixed_population(
                        args, identifier,
                        populations[(identifier, "PPO")],
                        populations[(identifier, "DQN")],
                    )
        finally:
            ray.shutdown()
    if args.aggregate_only or args.shard_count == 1:
        for kind, identifier in jobs:
            if kind == "homogeneous":
                aggregate_population(args, identifier, populations[identifier])
            else:
                aggregate_mixed_population(
                    args, identifier,
                    populations[(identifier, "PPO")],
                    populations[(identifier, "DQN")],
                )
    else:
        print(
            "[SHARD COMPLETE] Run every shard, then call this script with "
            "--aggregate_only and the same --shard_count."
        )


if __name__ == "__main__":
    main()
