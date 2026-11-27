"""Compact PPO-vs-PPO experiment: train, diagnose, then frozen final test.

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
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.policy.policy import PolicySpec
from ray.tune import register_env

from all_in_one_env import BertrandEnvironment_All
from custom_callback_dispersion_3 import CustomMetricCallback
from shared_plots_2 import plot_phase_dynamics, refs_from_hist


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
        # all_in_one_env.py uses xi to relax the Calvano price bounds:
        # [p_N - xi(p_M-p_N), p_M + xi(p_M-p_N)].
        "xi": args.xi,
    }


def callback_factory(label: str, env_config: dict):
    return lambda: CustomMetricCallback(label, env_config)


def apply_common_config(config: PPOConfig, callback, args) -> PPOConfig:
    return (
        config
        .framework("torch")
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
            train_batch_size=1000,
            sgd_minibatch_size=100,
            num_sgd_iter=10,
            vf_loss_coeff=0.5,
            entropy_coeff=0.01,
            lambda_=0.95,
            clip_param=args.ppo_clip,
            vf_clip_param=10.0,
            grad_clip=0.5,
            model={"fcnet_hiddens": [256, 256], "fcnet_activation": "tanh"},
        )
        .reporting(
            min_sample_timesteps_per_iteration=1000,
            keep_per_episode_custom_metrics=True,
        )
        .callbacks(callback)
        .update_from_dict({
            "log_level": "ERROR",
            "_enable_new_api_stack": False,
        })
    )


def build_train_config(args) -> PPOConfig:
    train_env = make_env_config(args, args.seed)
    diagnostic_env = make_env_config(args, args.diagnostic_seed)
    config = apply_common_config(
        PPOConfig().environment(env="bertrand", env_config=train_env),
        callback_factory("PPO_TRAIN", train_env),
        args,
    )
    config = config.evaluation(
        evaluation_interval=args.diagnostic_interval,
        evaluation_num_workers=0,
        evaluation_duration=args.diagnostic_episodes,
        evaluation_duration_unit="episodes",
        evaluation_config={
            "explore": False,
            "env_config": diagnostic_env,
            "callbacks": callback_factory("PPO_DIAGNOSTIC", diagnostic_env),
        },
    )
    return config.multi_agent(
        policies={"agent0": PolicySpec(), "agent1": PolicySpec()},
        policy_mapping_fn=lambda agent_id, *args, **kwargs: agent_id,
        policies_to_train=["agent0", "agent1"],
    )


def build_test_config(args) -> PPOConfig:
    test_env = make_env_config(args, args.test_seed)
    config = apply_common_config(
        PPOConfig().environment(env="bertrand", env_config=test_env),
        callback_factory("PPO_FINAL_TEST", test_env),
        args,
    )
    config = config.evaluation(
        # A positive interval forces old RLlib versions to construct their
        # local evaluation WorkerSet. This Algorithm never calls train().
        evaluation_interval=1,
        evaluation_num_workers=0,
        evaluation_duration=args.test_episodes,
        evaluation_duration_unit="episodes",
        evaluation_config={
            "explore": False,
            "env_config": test_env,
            "callbacks": callback_factory("PPO_FINAL_TEST", test_env),
        },
    )
    return config.multi_agent(
        policies={"agent0": PolicySpec(), "agent1": PolicySpec()},
        policy_mapping_fn=lambda agent_id, *args, **kwargs: agent_id,
        policies_to_train=[],
    )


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
    algorithm = build_train_config(args).build()
    refs = empty_refs()
    training_rows = []
    diagnostic_rows = []

    try:
        while True:
            result = algorithm.train()
            sampled = int(result.get("num_env_steps_sampled", 0))
            policy_rewards = result.get("policy_reward_mean", {})
            print(
                f"[TRAIN steps={sampled}] reward={result.get('episode_reward_mean')} "
                f"agent0={policy_rewards.get('agent0')} "
                f"agent1={policy_rewards.get('agent1')}"
            )

            train_hist = result.get("hist_stats", {}) or {}
            if has_metrics(train_hist):
                update_refs(refs, train_hist)
                training_rows.append(make_phase_row(
                    seed=args.seed,
                    phase="training",
                    epoch=len(training_rows) + 1,
                    training_steps=sampled,
                    metrics=summarize_hist(train_hist),
                ))

            evaluation = result.get("evaluation")
            if evaluation and consume_diagnostic(
                evaluation, args, sampled, refs, diagnostic_rows
            ):
                print(f"[DIAGNOSTIC steps={sampled}] collected")

            if sampled >= args.total_steps:
                if not diagnostic_rows or diagnostic_rows[-1]["training_steps"] != sampled:
                    print("[DIAGNOSTIC] running final-checkpoint rollout")
                    final_evaluation = algorithm.evaluate().get("evaluation", {})
                    consume_diagnostic(
                        final_evaluation, args, sampled, refs, diagnostic_rows
                    )
                break

        weights = {
            "agent0": algorithm.get_policy("agent0").get_weights(),
            "agent1": algorithm.get_policy("agent1").get_weights(),
        }
        weights_path = os.path.join(main_dir, "final_policy_weights.pkl")
        with open(weights_path, "wb") as file:
            pickle.dump(weights, file)

        return weights_path, refs, training_rows, diagnostic_rows, sampled
    finally:
        algorithm.stop()


def run_final_test(
    args, main_dir: str, weights_path: str, refs_hint: dict,
    final_training_steps: int,
):
    algorithm = build_test_config(args).build()
    try:
        with open(weights_path, "rb") as file:
            weights = pickle.load(file)

        # Set both the Algorithm's local policies and the local evaluation
        # policies explicitly for compatibility with older RLlib versions.
        algorithm.get_policy("agent0").set_weights(weights["agent0"])
        algorithm.get_policy("agent1").set_weights(weights["agent1"])
        if algorithm.evaluation_workers is None:
            raise RuntimeError("Final-test evaluation WorkerSet was not created.")
        evaluation_worker = algorithm.evaluation_workers.local_worker()
        if evaluation_worker is None:
            raise RuntimeError("Final-test local evaluation worker was not created.")
        evaluation_worker.get_policy("agent0").set_weights(weights["agent0"])
        evaluation_worker.get_policy("agent1").set_weights(weights["agent1"])

        print(
            f"[TEST] frozen policies, episodes={args.test_episodes}, "
            f"explore=False, seed={args.test_seed}"
        )
        evaluation = algorithm.evaluate().get("evaluation", {})
        hist = evaluation.get("hist_stats", {}) or {}
        if not has_metrics(hist):
            raise RuntimeError("Final test produced no compact callback metrics.")

        refs = dict(refs_hint)
        update_refs(refs, hist)
        metrics = summarize_hist(hist)
        test_timesteps, representative_episode = export_test_behavior_data(
            args, main_dir, hist, refs
        )
        summary = {
            "seed": args.seed,
            "diagnostic_seed": args.diagnostic_seed,
            "test_seed": args.test_seed,
            "env_type": args.env_type,
            "robustness_test": args.robustness_test,
            "xi": args.xi,
            "ppo_clip": args.ppo_clip,
            "ppo_lr": args.ppo_lr,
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
        "--robustness_test", choices=["base", "xi", "clip", "lr"], required=True,
        help="parameter family varied by this run",
    )
    parser.add_argument("--xi", type=float, default=0.1)
    parser.add_argument("--ppo_clip", type=float, default=0.2)
    parser.add_argument("--ppo_lr", type=float, default=2e-4)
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
    if os.path.basename(args.run_name) != args.run_name:
        parser.error("--run_name must be a simple directory name")

    set_global_seeds(args.seed)
    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True, include_dashboard=False)
    register_env("bertrand", lambda config: BertrandEnvironment_All(config))

    main_dir = os.path.join(args.output_root, args.run_name)
    os.makedirs(main_dir, exist_ok=True)
    print(
        f"[CONFIG] run={args.run_name} test={args.robustness_test} "
        f"xi={args.xi:g} clip={args.ppo_clip:g} lr={args.ppo_lr:g} "
        f"seed={args.seed} env={args.env_type}"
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
