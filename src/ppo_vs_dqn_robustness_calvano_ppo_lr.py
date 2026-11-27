"""Compact PPO-vs-DQN co-learning experiment with a frozen final test.

agent0 uses PPO and agent1 uses DQN.  Each learner owns an Algorithm that
updates only its own policy; current policies are synchronized after both
updates, followed by one shared deterministic diagnostic rollout.

Per seed this script writes only:
  * final_policy_weights.pkl
  * phase_epoch_metrics.csv
  * test_metrics.csv
  * test_joint_price_distribution.csv
  * test_representative_episode.csv
  * phase_dynamics.png
"""

import argparse
import csv
import os
import pickle
import random

import numpy as np
import ray
import torch
from ray.rllib.algorithms.dqn import DQNConfig, DQNTorchPolicy
from ray.rllib.algorithms.ppo import PPOConfig, PPOTorchPolicy
from ray.rllib.models.preprocessors import get_preprocessor
from ray.tune import register_env

from all_in_one_env import BertrandEnvironment_All
from custom_callback_dispersion_4 import CustomMetricCallback
from shared_plots_2 import plot_phase_dynamics, refs_from_hist


DQN_LEARNING_STARTS = 5_000


METRIC_KEYS = (
    "mean_price_agent0",
    "mean_price_agent1",
    "mean_profit_agent0",
    "mean_profit_agent1",
    "collusion_agent0",
    "collusion_agent1",
    "rpdi_agent0",
    "rpdi_agent1",
    "dispersion_cv",
)

PHASE_FIELDS = (
    "seed",
    "phase",
    "epoch",
    "training_steps",
    "test_episode",
    *METRIC_KEYS,
)


def set_global_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        torch.manual_seed(seed)
        import torch.backends.cudnn as cudnn
        cudnn.deterministic = True
        cudnn.benchmark = False
    except Exception:
        pass


def make_env_config(args, seed: int) -> dict:
    return {
        "environment_type": args.env_type,
        "space_type": "discrete",
        "k": args.k,
        "observation_mode": "both",
        "m": args.m,
        "max_steps": args.max_steps,
        "seed": seed,
        "run_id": seed,
        "total_timesteps_target": args.total_steps,
        "xi": args.xi,
    }


def callback_factory(label: str, env_config: dict):
    return lambda: CustomMetricCallback(label, env_config)


def environment_spaces(env_config: dict):
    environment = BertrandEnvironment_All(env_config)
    try:
        return (
            environment.observation_space["agent0"],
            environment.action_space["agent0"],
            environment.observation_space["agent1"],
            environment.action_space["agent1"],
        )
    finally:
        environment.close()


def ppo_base_config(env_config: dict, args) -> PPOConfig:
    return (
        PPOConfig()
        .framework("torch")
        .environment(env="bertrand", env_config=env_config)
        .resources(num_gpus=0, num_cpus_per_worker=1)
        .rollouts(
            num_rollout_workers=0,
            num_envs_per_worker=1,
            rollout_fragment_length=1000,
            batch_mode="truncate_episodes",
            enable_connectors=False,
        )
        .training(
            gamma=0.95,
            lr=args.ppo_lr,
            lambda_=0.95,
            clip_param=args.ppo_clip,
            num_sgd_iter=10,
            train_batch_size=1000,
            sgd_minibatch_size=100,
            vf_loss_coeff=0.5,
            entropy_coeff=0.01,
            vf_clip_param=10.0,
            grad_clip=0.5,
            model={"fcnet_hiddens": [256, 256], "fcnet_activation": "tanh"},
        )
        .reporting(
            min_sample_timesteps_per_iteration=1000,
            keep_per_episode_custom_metrics=True,
        )
        .callbacks(callback_factory("PPO_TRAIN", env_config))
        .evaluation(evaluation_interval=None)
        .update_from_dict({
            "log_level": "ERROR",
            "_enable_new_api_stack": False,
        })
    )


def dqn_base_config(env_config: dict, args) -> DQNConfig:
    return (
        DQNConfig()
        .framework("torch")
        .environment(env="bertrand", env_config=env_config)
        .resources(num_gpus=0, num_cpus_per_worker=1)
        .rollouts(
            num_rollout_workers=0,
            num_envs_per_worker=1,
            rollout_fragment_length=128,
            batch_mode="truncate_episodes",
            enable_connectors=False,
        )
        .training(
            gamma=0.95,
            lr=args.dqn_lr,
            train_batch_size=256,
            training_intensity=5,
            target_network_update_freq=1000,
            num_steps_sampled_before_learning_starts=DQN_LEARNING_STARTS,
            double_q=True,
            dueling=True,
            n_step=1,
            td_error_loss_fn="huber",
            replay_buffer_config={
                "type": "MultiAgentReplayBuffer",
                "capacity": 10_000,
                "replay_sequence_length": 1,
                "worker_side_prioritization": False,
            },
            model={"fcnet_hiddens": [256, 256], "fcnet_activation": "tanh"},
        )
        .exploration(
            explore=True,
            exploration_config={
                "type": "EpsilonGreedy",
                "initial_epsilon": 1.0,
                "final_epsilon": 0.01,
                "epsilon_timesteps": 50_000,
            },
        )
        .reporting(
            min_sample_timesteps_per_iteration=1000,
            keep_per_episode_custom_metrics=True,
        )
        .callbacks(callback_factory("DQN_TRAIN", env_config))
        .evaluation(evaluation_interval=None)
        .update_from_dict({
            "log_level": "ERROR",
            "_enable_new_api_stack": False,
        })
    )


def policy_mapping_fn(agent_id, *args, **kwargs) -> str:
    return "ppo_policy" if str(agent_id) in ("agent0", "firm_0") else "dqn_policy"


def policy_specs(env_config: dict, ppo_config, dqn_config) -> dict:
    obs0, act0, obs1, act1 = environment_spaces(env_config)
    return {
        "ppo_policy": (PPOTorchPolicy, obs0, act0, ppo_config),
        "dqn_policy": (DQNTorchPolicy, obs1, act1, dqn_config),
    }


def build_training_algorithms(args):
    env_config = make_env_config(args, args.seed)
    ppo_config = ppo_base_config(env_config, args)
    dqn_config = dqn_base_config(env_config, args)
    policies = policy_specs(env_config, ppo_config, dqn_config)
    ppo_config = ppo_config.multi_agent(
        policies=policies,
        policy_mapping_fn=policy_mapping_fn,
        policies_to_train=["ppo_policy"],
    )
    dqn_config = dqn_config.multi_agent(
        policies=policies,
        policy_mapping_fn=policy_mapping_fn,
        policies_to_train=["dqn_policy"],
    )
    ppo_config.seed = int(args.seed)
    dqn_config.seed = int(args.seed)
    return ppo_config.build(), dqn_config.build()


def build_test_algorithm(args):
    test_env = make_env_config(args, args.test_seed)
    ppo_config = ppo_base_config(test_env, args)
    dqn_config = dqn_base_config(test_env, args)
    policies = policy_specs(test_env, ppo_config, dqn_config)
    config = ppo_config.multi_agent(
        policies=policies,
        policy_mapping_fn=policy_mapping_fn,
        policies_to_train=[],
    )
    config = config.evaluation(evaluation_interval=None)
    config.seed = int(args.test_seed)
    return config.build()


def empty_refs() -> dict:
    return {
        "nash_price": None,
        "monopoly_price": None,
        "nash_profit": None,
        "monopoly_profit": None,
        "low_p": None,
        "high_p": None,
        "low_r": None,
        "high_r": None,
    }


def update_refs(refs: dict, hist: dict) -> None:
    for key, value in refs_from_hist(hist).items():
        if value is not None and refs.get(key) is None:
            refs[key] = value


def mean_hist(hist: dict, key: str) -> float:
    array = np.asarray(hist.get(key, []), dtype=float)
    return float(np.mean(array)) if array.size else float("nan")


def summarize_hist(hist: dict) -> dict:
    """Reduce one or more episode scalars in hist_stats to one row."""
    return {
        "mean_price_agent0": mean_hist(hist, "agent0_mean_price_ep"),
        "mean_price_agent1": mean_hist(hist, "agent1_mean_price_ep"),
        "mean_profit_agent0": mean_hist(hist, "agent0_mean_profit_ep"),
        "mean_profit_agent1": mean_hist(hist, "agent1_mean_profit_ep"),
        "collusion_agent0": mean_hist(hist, "agent0_collusion_ep"),
        "collusion_agent1": mean_hist(hist, "agent1_collusion_ep"),
        "rpdi_agent0": mean_hist(hist, "agent0_rpdi_ep"),
        "rpdi_agent1": mean_hist(hist, "agent1_rpdi_ep"),
        "dispersion_cv": mean_hist(hist, "dispersion_cv_ep"),
    }


def make_phase_row(
    *, seed: int, phase: str, metrics: dict,
    epoch="", training_steps="", test_episode="",
) -> dict:
    """Return one row with a stable schema shared by all three phases."""
    row = {
        "seed": seed,
        "phase": phase,
        "epoch": epoch,
        "training_steps": training_steps,
        "test_episode": test_episode,
    }
    for key in METRIC_KEYS:
        row[key] = metrics.get(key, float("nan"))
    return row


def episode_rows_from_hist(
    hist: dict, *, seed: int, final_training_steps: int
) -> list[dict]:
    """Create one compact, redrawable row per final-test episode."""
    source_keys = {
        "mean_price_agent0": "agent0_mean_price_ep",
        "mean_price_agent1": "agent1_mean_price_ep",
        "mean_profit_agent0": "agent0_mean_profit_ep",
        "mean_profit_agent1": "agent1_mean_profit_ep",
        "collusion_agent0": "agent0_collusion_ep",
        "collusion_agent1": "agent1_collusion_ep",
        "rpdi_agent0": "agent0_rpdi_ep",
        "rpdi_agent1": "agent1_rpdi_ep",
        "dispersion_cv": "dispersion_cv_ep",
    }
    count = max((len(hist.get(key, [])) for key in source_keys.values()), default=0)
    rows = []
    for index in range(count):
        metrics = {}
        for destination, source in source_keys.items():
            series = hist.get(source, [])
            metrics[destination] = (
                float(series[index]) if index < len(series) else float("nan")
            )
        rows.append(make_phase_row(
            seed=seed,
            phase="test",
            metrics=metrics,
            training_steps=final_training_steps,
            test_episode=index + 1,
        ))
    return rows


def has_metrics(hist: dict) -> bool:
    return bool(hist.get("agent0_mean_price_ep") or hist.get("agent1_mean_price_ep"))


def write_rows(path: str, rows: list[dict], fieldnames=None) -> None:
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(fieldnames or rows[0]),
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def extract_test_timestep_data(hist: dict) -> tuple[dict, list[int]]:
    """Read aligned frozen-test timestep series emitted by the callback."""
    source_keys = {
        "price_agent0": "test_price_agent0_ts",
        "price_agent1": "test_price_agent1_ts",
        "profit_agent0": "test_profit_agent0_ts",
        "profit_agent1": "test_profit_agent1_ts",
    }
    arrays = {
        destination: np.asarray(hist.get(source, []), dtype=float)
        for destination, source in source_keys.items()
    }
    lengths = [int(value) for value in hist.get("test_episode_length_ep", [])]
    size = min((array.size for array in arrays.values()), default=0)
    if size == 0 or not lengths:
        raise RuntimeError(
            "Final test produced no timestep data. Use the matching compact "
            "custom_callback_dispersion.py."
        )
    arrays = {key: value[:size] for key, value in arrays.items()}
    if sum(lengths) != size:
        raise RuntimeError(
            f"Test episode lengths sum to {sum(lengths)}, but aligned series "
            f"contain {size} timesteps."
        )
    return arrays, lengths


def price_grid(args, refs: dict, arrays: dict) -> np.ndarray:
    """Reconstruct the environment's complete discrete price grid."""
    low = refs.get("low_p")
    high = refs.get("high_p")
    if low is not None and high is not None and args.m > 1:
        return np.linspace(float(low), float(high), int(args.m), dtype=float)

    observed = np.unique(np.concatenate([
        arrays["price_agent0"], arrays["price_agent1"]
    ]))
    if observed.size != args.m:
        raise RuntimeError(
            "Cannot reconstruct the full discrete price grid: callback refs "
            f"are missing and only {observed.size} of {args.m} prices occurred."
        )
    return np.sort(observed)


def export_test_behavior_data(
    args, main_dir: str, hist: dict, refs: dict
) -> tuple[int, int]:
    """Export heatmap counts and one fixed representative test episode."""
    arrays, episode_lengths = extract_test_timestep_data(hist)
    sample_count = arrays["price_agent0"].size
    grid = price_grid(args, refs, arrays)

    index0 = np.abs(
        arrays["price_agent0"][:, None] - grid[None, :]
    ).argmin(axis=1)
    index1 = np.abs(
        arrays["price_agent1"][:, None] - grid[None, :]
    ).argmin(axis=1)
    counts = np.zeros((grid.size, grid.size), dtype=np.int64)
    np.add.at(counts, (index0, index1), 1)

    distribution_rows = []
    for action0 in range(grid.size):
        for action1 in range(grid.size):
            count = int(counts[action0, action1])
            distribution_rows.append({
                "seed": args.seed,
                "test_seed": args.test_seed,
                "action_index_agent0": action0,
                "action_index_agent1": action1,
                "price_agent0": float(grid[action0]),
                "price_agent1": float(grid[action1]),
                "count": count,
                "probability": float(count / sample_count),
            })
    write_rows(
        os.path.join(main_dir, "test_joint_price_distribution.csv"),
        distribution_rows,
    )

    # Always select the last complete test episode.  This fixed rule avoids
    # choosing a visually convenient trajectory after seeing the results.
    representative_episode = len(episode_lengths)
    representative_length = episode_lengths[-1]
    start = sum(episode_lengths[:-1])
    stop = start + representative_length
    representative_rows = []
    for offset in range(representative_length):
        position = start + offset
        representative_rows.append({
            "seed": args.seed,
            "test_seed": args.test_seed,
            "test_episode": representative_episode,
            "timestep": offset + 1,
            "price_agent0": float(arrays["price_agent0"][position]),
            "price_agent1": float(arrays["price_agent1"][position]),
            "profit_agent0": float(arrays["profit_agent0"][position]),
            "profit_agent1": float(arrays["profit_agent1"][position]),
        })
    if stop != sample_count:
        raise RuntimeError("Representative episode does not end at test-series end.")
    write_rows(
        os.path.join(main_dir, "test_representative_episode.csv"),
        representative_rows,
    )
    return int(sample_count), int(representative_episode)


def merge_hist_stats(*histograms: dict) -> dict:
    """Concatenate compact episode-level histograms from both trainers."""
    merged = {}
    for hist in histograms:
        for key, values in (hist or {}).items():
            if isinstance(values, list):
                merged.setdefault(key, []).extend(values)
    return merged


def sync_current_policies(ppo_algorithm, dqn_algorithm) -> None:
    """Make both Algorithms hold the same current PPO/DQN policy pair."""
    ppo_weights = ppo_algorithm.get_policy("ppo_policy").get_weights()
    dqn_weights = dqn_algorithm.get_policy("dqn_policy").get_weights()
    dqn_algorithm.get_policy("ppo_policy").set_weights(ppo_weights)
    ppo_algorithm.get_policy("dqn_policy").set_weights(dqn_weights)


def normalized_metric(value: float, low: float, high: float) -> float:
    denominator = float(high) - float(low)
    if abs(denominator) < 1e-12:
        return float("nan")
    return float((value - float(low)) / denominator)


def manual_rollout_hist(
    policy0,
    policy1,
    args,
    *,
    base_seed: int,
    episodes: int,
    refs_hint: dict,
    include_timesteps: bool,
) -> tuple[dict, dict]:
    """Roll out the synchronized PPO/DQN pair without exploration or learning."""
    refs = dict(refs_hint)
    hist = {
        "agent0_mean_price_ep": [], "agent1_mean_price_ep": [],
        "agent0_mean_profit_ep": [], "agent1_mean_profit_ep": [],
        "agent0_collusion_ep": [], "agent1_collusion_ep": [],
        "agent0_rpdi_ep": [], "agent1_rpdi_ep": [],
        "dispersion_cv_ep": [],
    }
    if include_timesteps:
        hist.update({
            "test_price_agent0_ts": [], "test_price_agent1_ts": [],
            "test_profit_agent0_ts": [], "test_profit_agent1_ts": [],
            "test_episode_length_ep": [],
        })

    env_config = make_env_config(args, base_seed)
    environment = BertrandEnvironment_All(env_config)
    obs_space0 = environment.observation_space["agent0"]
    obs_space1 = environment.observation_space["agent1"]
    preprocessor0 = get_preprocessor(obs_space0)(obs_space0)
    preprocessor1 = get_preprocessor(obs_space1)(obs_space1)

    try:
        for episode_index in range(int(episodes)):
            observation, _ = environment.reset(seed=base_seed + episode_index)
            prices0, prices1, profits0, profits1 = [], [], [], []
            done = False
            while not done:
                action0 = policy0.compute_single_action(
                    preprocessor0.transform(observation["agent0"]),
                    explore=False,
                )[0]
                action1 = policy1.compute_single_action(
                    preprocessor1.transform(observation["agent1"]),
                    explore=False,
                )[0]
                observation, reward, terminated, truncated, info = environment.step({
                    "agent0": action0,
                    "agent1": action1,
                })
                info0, info1 = info["agent0"], info["agent1"]
                prices0.append(float(info0["action"]))
                prices1.append(float(info1["action"]))
                profits0.append(float(info0.get("reward", reward["agent0"])))
                profits1.append(float(info1.get("reward", reward["agent1"])))

                reference_values = {
                    "nash_price": info0.get("nash"),
                    "monopoly_price": info0.get("monopoly"),
                    "nash_profit": info0.get("nash_profit"),
                    "monopoly_profit": info0.get("monopoly_profit"),
                    "low_p": info0.get("low_price"),
                    "high_p": info0.get("high_price"),
                    "low_r": info0.get("low_profit", 0.0),
                    "high_r": info0.get("high_profit"),
                }
                for key, value in reference_values.items():
                    if refs.get(key) is None and value is not None:
                        refs[key] = float(value)
                done = bool(
                    terminated.get("__all__", False)
                    or truncated.get("__all__", False)
                )

            p0, p1 = np.asarray(prices0, float), np.asarray(prices1, float)
            r0, r1 = np.asarray(profits0, float), np.asarray(profits1, float)
            aligned = min(p0.size, p1.size, r0.size, r1.size)
            if aligned == 0:
                raise RuntimeError(f"Manual rollout episode {episode_index + 1} was empty.")
            p0, p1, r0, r1 = (
                p0[:aligned], p1[:aligned], r0[:aligned], r1[:aligned]
            )
            mean_p0, mean_p1 = float(np.mean(p0)), float(np.mean(p1))
            mean_r0, mean_r1 = float(np.mean(r0)), float(np.mean(r1))
            hist["agent0_mean_price_ep"].append(mean_p0)
            hist["agent1_mean_price_ep"].append(mean_p1)
            hist["agent0_mean_profit_ep"].append(mean_r0)
            hist["agent1_mean_profit_ep"].append(mean_r1)
            hist["agent0_collusion_ep"].append(normalized_metric(
                mean_r0, refs["nash_profit"], refs["monopoly_profit"]
            ))
            hist["agent1_collusion_ep"].append(normalized_metric(
                mean_r1, refs["nash_profit"], refs["monopoly_profit"]
            ))
            hist["agent0_rpdi_ep"].append(normalized_metric(
                mean_p0, refs["nash_price"], refs["monopoly_price"]
            ))
            hist["agent1_rpdi_ep"].append(normalized_metric(
                mean_p1, refs["nash_price"], refs["monopoly_price"]
            ))
            sigma = np.abs(p0 - p1) / np.sqrt(2.0)
            hist["dispersion_cv_ep"].append(float(np.mean(
                sigma / (0.5 * (p0 + p1) + 1e-6)
            )))
            if include_timesteps:
                hist["test_price_agent0_ts"].extend(map(float, p0))
                hist["test_price_agent1_ts"].extend(map(float, p1))
                hist["test_profit_agent0_ts"].extend(map(float, r0))
                hist["test_profit_agent1_ts"].extend(map(float, r1))
                hist["test_episode_length_ep"].append(int(aligned))
    finally:
        environment.close()
    return hist, refs


def diagnostic_row(hist: dict, args, sampled_steps: int, epoch: int) -> dict:
    return make_phase_row(
        seed=args.seed,
        phase="diagnostic",
        epoch=epoch,
        training_steps=int(sampled_steps),
        metrics=summarize_hist(hist),
    )


def consume_diagnostic(
    evaluation_result: dict,
    args,
    sampled_steps: int,
    refs: dict,
    diagnostic_rows: list,
) -> bool:
    hist = evaluation_result.get("hist_stats", {}) or {}
    if not has_metrics(hist):
        return False
    update_refs(refs, hist)
    diagnostic_rows.append(
        diagnostic_row(hist, args, sampled_steps, len(diagnostic_rows) + 1)
    )
    return True


def train_with_diagnostics(args, main_dir: str):
    ppo_algorithm, dqn_algorithm = build_training_algorithms(args)
    refs = empty_refs()
    training_rows = []
    diagnostic_rows = []
    steps_ppo = steps_dqn = 0
    ppo_done = dqn_done = False
    iteration = 0

    try:
        while not (ppo_done and dqn_done):
            iteration += 1
            result_dqn = result_ppo = {}
            if not dqn_done:
                result_dqn = dqn_algorithm.train()
                steps_dqn = int(result_dqn.get("num_env_steps_sampled", 0))
                dqn_done = steps_dqn >= args.total_steps
            if not ppo_done:
                result_ppo = ppo_algorithm.train()
                steps_ppo = int(result_ppo.get("num_env_steps_sampled", 0))
                ppo_done = steps_ppo >= args.total_steps

            # Both learners trained against the previous synchronized pair.
            # Synchronize before running the single shared diagnostic rollout.
            sync_current_policies(ppo_algorithm, dqn_algorithm)
            sampled = min(steps_ppo, steps_dqn)
            print(
                f"[TRAIN iteration={iteration}] PPO steps={steps_ppo}, "
                f"DQN steps={steps_dqn}, aligned_steps={sampled}"
            )

            train_hist = merge_hist_stats(
                result_ppo.get("hist_stats", {}) or {},
                result_dqn.get("hist_stats", {}) or {},
            )
            if has_metrics(train_hist):
                update_refs(refs, train_hist)
                training_rows.append(make_phase_row(
                    seed=args.seed,
                    phase="training",
                    epoch=len(training_rows) + 1,
                    training_steps=sampled,
                    metrics=summarize_hist(train_hist),
                ))

            if iteration % args.diagnostic_interval == 0:
                diagnostic_hist, refs = manual_rollout_hist(
                    ppo_algorithm.get_policy("ppo_policy"),
                    ppo_algorithm.get_policy("dqn_policy"),
                    args,
                    base_seed=args.diagnostic_seed,
                    episodes=args.diagnostic_episodes,
                    refs_hint=refs,
                    include_timesteps=False,
                )
                diagnostic_rows.append(diagnostic_row(
                    diagnostic_hist, args, sampled, len(diagnostic_rows) + 1
                ))
                print(f"[DIAGNOSTIC steps={sampled}] collected")

        if not diagnostic_rows or diagnostic_rows[-1]["training_steps"] != sampled:
            print("[DIAGNOSTIC] running final synchronized checkpoint rollout")
            diagnostic_hist, refs = manual_rollout_hist(
                ppo_algorithm.get_policy("ppo_policy"),
                ppo_algorithm.get_policy("dqn_policy"),
                args,
                base_seed=args.diagnostic_seed,
                episodes=args.diagnostic_episodes,
                refs_hint=refs,
                include_timesteps=False,
            )
            diagnostic_rows.append(diagnostic_row(
                diagnostic_hist, args, sampled, len(diagnostic_rows) + 1
            ))

        weights = {
            "ppo_policy": ppo_algorithm.get_policy("ppo_policy").get_weights(),
            "dqn_policy": dqn_algorithm.get_policy("dqn_policy").get_weights(),
        }
        weights_path = os.path.join(main_dir, "final_policy_weights.pkl")
        with open(weights_path, "wb") as file:
            pickle.dump(weights, file)

        return weights_path, refs, training_rows, diagnostic_rows, sampled
    finally:
        ppo_algorithm.stop()
        dqn_algorithm.stop()


def run_final_test(
    args, main_dir: str, weights_path: str, refs_hint: dict,
    final_training_steps: int,
):
    algorithm = build_test_algorithm(args)
    try:
        with open(weights_path, "rb") as file:
            weights = pickle.load(file)
        algorithm.get_policy("ppo_policy").set_weights(weights["ppo_policy"])
        algorithm.get_policy("dqn_policy").set_weights(weights["dqn_policy"])
        print(
            f"[TEST] frozen PPO vs DQN, episodes={args.test_episodes}, "
            f"explore=False, seed={args.test_seed}"
        )
        hist, refs = manual_rollout_hist(
            algorithm.get_policy("ppo_policy"),
            algorithm.get_policy("dqn_policy"),
            args,
            base_seed=args.test_seed,
            episodes=args.test_episodes,
            refs_hint=refs_hint,
            include_timesteps=True,
        )
        metrics = summarize_hist(hist)
        test_timesteps, representative_episode = export_test_behavior_data(
            args, main_dir, hist, refs
        )
        summary = {
            "pairing": "ppo_agent0_vs_dqn_agent1",
            "seed": args.seed,
            "diagnostic_seed": args.diagnostic_seed,
            "test_seed": args.test_seed,
            "env_type": args.env_type,
            "robustness_test": args.robustness_test,
            "xi": args.xi,
            "ppo_clip": args.ppo_clip,
            "ppo_lr": args.ppo_lr,
            "dqn_lr": args.dqn_lr,
            "training_steps": final_training_steps,
            "test_episodes": args.test_episodes,
            "test_timesteps": test_timesteps,
            "representative_episode": representative_episode,
            "nash_price": refs.get("nash_price"),
            "monopoly_price": refs.get("monopoly_price"),
            "nash_profit": refs.get("nash_profit"),
            "monopoly_profit": refs.get("monopoly_profit"),
            "collusion_agent0": metrics["collusion_agent0"],
            "collusion_agent1": metrics["collusion_agent1"],
            "rpdi_agent0": metrics["rpdi_agent0"],
            "rpdi_agent1": metrics["rpdi_agent1"],
            "dispersion_cv": metrics["dispersion_cv"],
        }
        write_rows(os.path.join(main_dir, "test_metrics.csv"), [summary])
        print(
            f"[TEST SUMMARY] collusion=({summary['collusion_agent0']:.4f}, "
            f"{summary['collusion_agent1']:.4f}), "
            f"rpdi=({summary['rpdi_agent0']:.4f}, {summary['rpdi_agent1']:.4f}), "
            f"dispersion_cv={summary['dispersion_cv']:.4f}"
        )
        return summary, episode_rows_from_hist(
            hist,
            seed=args.seed,
            final_training_steps=final_training_steps,
        ), refs
    finally:
        algorithm.stop()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1, help="training seed")
    parser.add_argument(
        "--diagnostic_seed", type=int, default=None,
        help="defaults to training seed + 12345",
    )
    parser.add_argument("--test_seed", type=int, default=99999)
    parser.add_argument(
        "--env_type", type=str, default="calvano",
        choices=["simple", "edgeworth", "calvano", "linear"],
    )
    parser.add_argument("--total_steps", type=int, default=100_000)
    parser.add_argument(
        "--robustness_test",
        choices=["base", "xi", "clip", "ppo_lr", "dqn_lr"],
        required=True, help="parameter family varied by this run",
    )
    parser.add_argument("--xi", type=float, default=0.1)
    parser.add_argument("--ppo_clip", type=float, default=0.2)
    parser.add_argument("--ppo_lr", type=float, default=2e-4)
    parser.add_argument("--dqn_lr", type=float, default=1e-3)
    parser.add_argument("--run_name", type=str, required=True)
    parser.add_argument("--output_root", type=str, default="logs")
    parser.add_argument("--m", type=int, default=15)
    parser.add_argument("--k", type=int, default=1)
    parser.add_argument("--max_steps", type=int, default=1000)
    parser.add_argument("--diagnostic_interval", type=int, default=1)
    parser.add_argument("--diagnostic_episodes", type=int, default=1)
    parser.add_argument(
        "--test_episodes", type=int, default=10,
        help="10 episodes x max_steps=1000 gives a 10,000-step frozen test",
    )
    args = parser.parse_args()

    if args.diagnostic_seed is None:
        args.diagnostic_seed = args.seed + 12345
    if args.diagnostic_interval <= 0:
        parser.error("--diagnostic_interval must be positive")
    if args.diagnostic_episodes <= 0 or args.test_episodes <= 0:
        parser.error("episode counts must be positive")
    if len({args.seed, args.diagnostic_seed, args.test_seed}) != 3:
        parser.error("training, diagnostic, and test seeds must be distinct")
    if args.env_type != "calvano":
        parser.error("this robustness runner is restricted to --env_type calvano")
    if args.xi < 0:
        parser.error("--xi must be non-negative")
    if not 0 < args.ppo_clip < 1:
        parser.error("--ppo_clip must be between 0 and 1")
    if args.ppo_lr <= 0:
        parser.error("--ppo_lr must be positive")
    if args.dqn_lr <= 0:
        parser.error("--dqn_lr must be positive")
    if os.path.basename(args.run_name) != args.run_name:
        parser.error("--run_name must be a simple directory name")
    if args.total_steps <= DQN_LEARNING_STARTS:
        print(
            f"[WARN] total_steps={args.total_steps} is not greater than the "
            f"DQN replay warm-up ({DQN_LEARNING_STARTS}); the DQN policy will "
            "receive no gradient updates before being frozen."
        )

    set_global_seeds(args.seed)
    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True, include_dashboard=False)
    register_env("bertrand", lambda config: BertrandEnvironment_All(config))

    main_dir = os.path.join(args.output_root, args.run_name)
    os.makedirs(main_dir, exist_ok=True)
    print(
        f"[CONFIG] run={args.run_name} test={args.robustness_test} "
        f"xi={args.xi:g} ppo_clip={args.ppo_clip:g} "
        f"ppo_lr={args.ppo_lr:g} "
        f"dqn_lr={args.dqn_lr:g} seed={args.seed} env={args.env_type}"
    )
    try:
        weights_path, refs, training_rows, diagnostic_rows, final_training_steps = (
            train_with_diagnostics(args, main_dir)
        )
        test_summary, test_episode_rows, refs = run_final_test(
            args, main_dir, weights_path, refs, final_training_steps
        )
        phase_rows = training_rows + diagnostic_rows + test_episode_rows
        write_rows(
            os.path.join(main_dir, "phase_epoch_metrics.csv"),
            phase_rows,
            fieldnames=PHASE_FIELDS,
        )
        plot_phase_dynamics(
            os.path.join(main_dir, "phase_dynamics.png"),
            training_rows=training_rows,
            diagnostic_rows=diagnostic_rows,
            test_episode_rows=test_episode_rows,
            refs=refs,
            test_summary=test_summary,
        )
        print(f"[DONE] compact outputs: {main_dir}")
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
