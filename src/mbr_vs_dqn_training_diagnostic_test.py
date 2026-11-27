"""MBR-vs-DQN experiment with training, diagnostic, and frozen test phases.

agent0 is a fixed myopic-best-response (MBR) policy; agent1 is trained by DQN.
Per seed the script writes only:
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
from ray.rllib.algorithms.dqn import DQNConfig
from ray.rllib.models.preprocessors import get_preprocessor
from ray.rllib.policy.policy import PolicySpec
from ray.tune import register_env

from all_in_one_env import BertrandEnvironment_All
from custom_callback_dispersion_4 import CustomMetricCallback
from mbr_policy import MBRPolicy
from shared_plots_2 import plot_phase_dynamics, refs_from_hist


METRIC_KEYS = (
    "mean_price_agent0", "mean_price_agent1",
    "mean_profit_agent0", "mean_profit_agent1",
    "collusion_agent0", "collusion_agent1",
    "rpdi_agent0", "rpdi_agent1", "dispersion_cv",
)
PHASE_FIELDS = (
    "seed", "phase", "epoch", "training_steps", "test_episode",
    *METRIC_KEYS,
)


def set_global_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    try:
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
    }


def mbr_config_from_env(env_config: dict) -> dict:
    """Extract exactly the primitives needed to reconstruct the fixed MBR."""
    environment = BertrandEnvironment_All(env_config)
    try:
        env_type = str(environment.environment_type)
        if env_type == "simple":
            params = {
                "mc": float(environment.mc),
                "market_size": float(environment.market_size),
            }
        elif env_type == "linear":
            params = {"mc_linear": float(environment.mc_linear)}
        elif env_type == "edgeworth":
            params = {
                "mc": float(environment.mc),
                "market_size": float(environment.market_size),
                "c0": float(environment.c0),
                "c1": float(environment.c1),
            }
        elif env_type == "calvano":
            params = {
                "c_i": float(environment.c_i),
                "a": np.asarray(environment.a, dtype=float),
                "a_0": float(environment.a_0),
                "mu": float(environment.mu),
                "M": 1.0,
            }
        else:
            raise ValueError(f"Unknown environment_type: {env_type}")
        return {
            "environment_type": env_type,
            "price_points": np.asarray(environment.action_price_space, dtype=float),
            "params": params,
            "self_idx": 0,
            "obs_extract": "concat_hist",
            "obs_encoding": "onehot",
            "k": int(env_config["k"]),
            "br_inertia": 0.0,
            "save_br_table": False,
            "debug_first_n": 0,
        }
    finally:
        environment.close()


def callback_factory(label: str, env_config: dict):
    return lambda: CustomMetricCallback(label, env_config)


def base_dqn_config(env_config: dict, callback) -> DQNConfig:
    return (
        DQNConfig()
        .framework("torch")
        .environment(env="bertrand", env_config=env_config)
        .resources(num_gpus=0, num_cpus_per_worker=1)
        .rollouts(
            num_rollout_workers=0,
            num_envs_per_worker=1,
            rollout_fragment_length=100,
            batch_mode="truncate_episodes",
            enable_connectors=False,
        )
        .training(
            gamma=0.95,
            lr=1e-3,
            train_batch_size=256,
            target_network_update_freq=1000,
            num_steps_sampled_before_learning_starts=5_000,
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
        .callbacks(callback)
        .evaluation(evaluation_interval=None)
        .update_from_dict({
            "log_level": "ERROR",
            "_enable_new_api_stack": False,
        })
    )


def build_algorithm(args, *, seed: int, train_dqn: bool, phase: str):
    env_config = make_env_config(args, seed)
    mbr_config = mbr_config_from_env(env_config)
    config = base_dqn_config(
        env_config, callback_factory(phase, env_config)
    ).multi_agent(
        policies={
            "agent0": PolicySpec(policy_class=MBRPolicy, config=mbr_config),
            "agent1": PolicySpec(),
        },
        policy_mapping_fn=lambda agent_id, *a, **kw: agent_id,
        policies_to_train=["agent1"] if train_dqn else [],
    )
    config.seed = int(seed)
    return config.build()


def empty_refs() -> dict:
    return {
        "nash_price": None, "monopoly_price": None,
        "nash_profit": None, "monopoly_profit": None,
        "low_p": None, "high_p": None, "low_r": None, "high_r": None,
    }


def update_refs(refs: dict, hist: dict) -> None:
    for key, value in refs_from_hist(hist).items():
        if value is not None and refs.get(key) is None:
            refs[key] = value


def mean_hist(hist: dict, key: str) -> float:
    values = np.asarray(hist.get(key, []), dtype=float)
    return float(np.mean(values)) if values.size else float("nan")


def summarize_hist(hist: dict) -> dict:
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


def make_phase_row(*, seed, phase, metrics, epoch="", training_steps="",
                   test_episode="") -> dict:
    row = {
        "seed": seed,
        "phase": phase,
        "epoch": epoch,
        "training_steps": training_steps,
        "test_episode": test_episode,
    }
    row.update({key: metrics.get(key, float("nan")) for key in METRIC_KEYS})
    return row


def has_metrics(hist: dict) -> bool:
    return bool(hist.get("agent0_mean_price_ep") or hist.get("agent1_mean_price_ep"))


def normalized(value: float, low, high) -> float:
    if low is None or high is None:
        return float("nan")
    denominator = float(high) - float(low)
    return float("nan") if abs(denominator) < 1e-12 else float(
        (value - float(low)) / denominator
    )


def manual_rollout_hist(
    policy0, policy1, args, *, base_seed: int, episodes: int,
    refs_hint: dict, include_timesteps: bool,
) -> tuple[dict, dict]:
    """Run fresh environments with explore=False and no learning calls."""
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

    environment = BertrandEnvironment_All(make_env_config(args, base_seed))
    obs_space0 = environment.observation_space["agent0"]
    obs_space1 = environment.observation_space["agent1"]
    prep0 = get_preprocessor(obs_space0)(obs_space0)
    prep1 = get_preprocessor(obs_space1)(obs_space1)
    try:
        for episode_index in range(int(episodes)):
            reset_result = environment.reset(seed=base_seed + episode_index)
            observation = reset_result[0] if isinstance(reset_result, tuple) else reset_result
            p0, p1, r0, r1 = [], [], [], []
            done = False
            while not done:
                action0 = policy0.compute_single_action(
                    prep0.transform(observation["agent0"]), explore=False
                )[0]
                action1 = policy1.compute_single_action(
                    prep1.transform(observation["agent1"]), explore=False
                )[0]
                step_result = environment.step({"agent0": action0, "agent1": action1})
                observation, reward, terminated, truncated, info = step_result
                info0, info1 = info["agent0"], info["agent1"]
                p0.append(float(info0["action"]))
                p1.append(float(info1["action"]))
                r0.append(float(info0.get("reward", reward["agent0"])))
                r1.append(float(info1.get("reward", reward["agent1"])))
                for key, value in {
                    "nash_price": info0.get("nash"),
                    "monopoly_price": info0.get("monopoly"),
                    "nash_profit": info0.get("nash_profit"),
                    "monopoly_profit": info0.get("monopoly_profit"),
                    "low_p": info0.get("low_price"),
                    "high_p": info0.get("high_price"),
                    "low_r": info0.get("low_profit", 0.0),
                    "high_r": info0.get("high_profit"),
                }.items():
                    if refs.get(key) is None and value is not None:
                        refs[key] = float(value)
                done = bool(
                    terminated.get("__all__", False)
                    or truncated.get("__all__", False)
                )

            p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
            r0, r1 = np.asarray(r0, float), np.asarray(r1, float)
            aligned = min(p0.size, p1.size, r0.size, r1.size)
            if aligned == 0:
                raise RuntimeError(f"Rollout episode {episode_index + 1} was empty.")
            p0, p1, r0, r1 = p0[:aligned], p1[:aligned], r0[:aligned], r1[:aligned]
            mean_p0, mean_p1 = float(np.mean(p0)), float(np.mean(p1))
            mean_r0, mean_r1 = float(np.mean(r0)), float(np.mean(r1))
            hist["agent0_mean_price_ep"].append(mean_p0)
            hist["agent1_mean_price_ep"].append(mean_p1)
            hist["agent0_mean_profit_ep"].append(mean_r0)
            hist["agent1_mean_profit_ep"].append(mean_r1)
            hist["agent0_collusion_ep"].append(normalized(
                mean_r0, refs["nash_profit"], refs["monopoly_profit"]
            ))
            hist["agent1_collusion_ep"].append(normalized(
                mean_r1, refs["nash_profit"], refs["monopoly_profit"]
            ))
            hist["agent0_rpdi_ep"].append(normalized(
                mean_p0, refs["nash_price"], refs["monopoly_price"]
            ))
            hist["agent1_rpdi_ep"].append(normalized(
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


def write_rows(path: str, rows: list[dict], fieldnames=None) -> None:
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=list(fieldnames or rows[0]), extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)


def episode_rows(hist: dict, args, final_training_steps: int) -> list[dict]:
    sources = {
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
    count = max((len(hist.get(key, [])) for key in sources.values()), default=0)
    rows = []
    for index in range(count):
        metrics = {
            destination: float(hist[source][index])
            for destination, source in sources.items()
        }
        rows.append(make_phase_row(
            seed=args.seed, phase="test", metrics=metrics,
            training_steps=final_training_steps, test_episode=index + 1,
        ))
    return rows


def export_test_behavior(args, main_dir: str, hist: dict, refs: dict) -> tuple[int, int]:
    p0 = np.asarray(hist["test_price_agent0_ts"], dtype=float)
    p1 = np.asarray(hist["test_price_agent1_ts"], dtype=float)
    r0 = np.asarray(hist["test_profit_agent0_ts"], dtype=float)
    r1 = np.asarray(hist["test_profit_agent1_ts"], dtype=float)
    lengths = [int(value) for value in hist["test_episode_length_ep"]]
    size = min(p0.size, p1.size, r0.size, r1.size)
    if size == 0 or sum(lengths) != size:
        raise RuntimeError("Frozen test timestep data are missing or misaligned.")

    if refs.get("low_p") is not None and refs.get("high_p") is not None:
        grid = np.linspace(float(refs["low_p"]), float(refs["high_p"]), args.m)
    else:
        grid = np.sort(np.unique(np.concatenate([p0, p1])))
        if grid.size != args.m:
            raise RuntimeError("Could not reconstruct the full discrete price grid.")
    i0 = np.abs(p0[:, None] - grid[None, :]).argmin(axis=1)
    i1 = np.abs(p1[:, None] - grid[None, :]).argmin(axis=1)
    counts = np.zeros((args.m, args.m), dtype=np.int64)
    np.add.at(counts, (i0, i1), 1)
    distribution = []
    for action0 in range(args.m):
        for action1 in range(args.m):
            count = int(counts[action0, action1])
            distribution.append({
                "seed": args.seed, "test_seed": args.test_seed,
                "action_index_agent0": action0,
                "action_index_agent1": action1,
                "price_agent0": float(grid[action0]),
                "price_agent1": float(grid[action1]),
                "count": count, "probability": float(count / size),
            })
    write_rows(os.path.join(main_dir, "test_joint_price_distribution.csv"), distribution)

    representative_episode = len(lengths)
    start = sum(lengths[:-1])
    representative = []
    for offset in range(lengths[-1]):
        position = start + offset
        representative.append({
            "seed": args.seed, "test_seed": args.test_seed,
            "test_episode": representative_episode, "timestep": offset + 1,
            "price_agent0": float(p0[position]),
            "price_agent1": float(p1[position]),
            "profit_agent0": float(r0[position]),
            "profit_agent1": float(r1[position]),
        })
    write_rows(os.path.join(main_dir, "test_representative_episode.csv"), representative)
    return int(size), int(representative_episode)


def train_with_diagnostics(args, main_dir: str):
    algorithm = build_algorithm(
        args, seed=args.seed, train_dqn=True, phase="MBR_DQN_TRAIN"
    )
    refs = empty_refs()
    training_rows, diagnostic_rows = [], []
    iteration = 0
    try:
        while True:
            iteration += 1
            result = algorithm.train()
            sampled = int(result.get("num_env_steps_sampled", 0))
            train_hist = result.get("hist_stats", {}) or {}
            if has_metrics(train_hist):
                update_refs(refs, train_hist)
                training_rows.append(make_phase_row(
                    seed=args.seed, phase="training",
                    epoch=len(training_rows) + 1, training_steps=sampled,
                    metrics=summarize_hist(train_hist),
                ))
            policy_rewards = result.get("policy_reward_mean", {})
            print(
                f"[TRAIN steps={sampled}] reward={result.get('episode_reward_mean')} "
                f"agent0={policy_rewards.get('agent0')} "
                f"agent1={policy_rewards.get('agent1')}"
            )

            if iteration % args.diagnostic_interval == 0 or sampled >= args.total_steps:
                diag_hist, refs = manual_rollout_hist(
                    algorithm.get_policy("agent0"), algorithm.get_policy("agent1"),
                    args, base_seed=args.diagnostic_seed,
                    episodes=args.diagnostic_episodes, refs_hint=refs,
                    include_timesteps=False,
                )
                diagnostic_rows.append(make_phase_row(
                    seed=args.seed, phase="diagnostic",
                    epoch=len(diagnostic_rows) + 1, training_steps=sampled,
                    metrics=summarize_hist(diag_hist),
                ))
                print(f"[DIAGNOSTIC steps={sampled}] collected")
            if sampled >= args.total_steps:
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


def run_final_test(args, main_dir: str, weights_path: str, refs_hint: dict,
                   final_training_steps: int):
    algorithm = build_algorithm(
        args, seed=args.test_seed, train_dqn=False, phase="MBR_DQN_FINAL_TEST"
    )
    try:
        with open(weights_path, "rb") as file:
            weights = pickle.load(file)
        algorithm.get_policy("agent0").set_weights(weights["agent0"])
        algorithm.get_policy("agent1").set_weights(weights["agent1"])
        print(
            f"[TEST] frozen policies, episodes={args.test_episodes}, "
            f"explore=False, seed={args.test_seed}"
        )
        hist, refs = manual_rollout_hist(
            algorithm.get_policy("agent0"), algorithm.get_policy("agent1"),
            args, base_seed=args.test_seed, episodes=args.test_episodes,
            refs_hint=refs_hint, include_timesteps=True,
        )
        metrics = summarize_hist(hist)
        test_timesteps, representative_episode = export_test_behavior(
            args, main_dir, hist, refs
        )
        summary = {
            "seed": args.seed,
            "diagnostic_seed": args.diagnostic_seed,
            "test_seed": args.test_seed,
            "env_type": args.env_type,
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
            f"rpdi=({summary['rpdi_agent0']:.4f}, "
            f"{summary['rpdi_agent1']:.4f}), "
            f"dispersion_cv={summary['dispersion_cv']:.4f}"
        )
        return summary, episode_rows(hist, args, final_training_steps), refs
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
    if args.k != 1:
        parser.error("MBR one-hot observation extraction currently requires --k 1")
    if args.diagnostic_interval <= 0:
        parser.error("--diagnostic_interval must be positive")
    if args.diagnostic_episodes <= 0 or args.test_episodes <= 0:
        parser.error("episode counts must be positive")
    if len({args.seed, args.diagnostic_seed, args.test_seed}) != 3:
        parser.error("training, diagnostic, and test seeds must be distinct")

    set_global_seeds(args.seed)
    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True, include_dashboard=False)
    register_env("bertrand", lambda config: BertrandEnvironment_All(config))
    main_dir = os.path.join("logs", f"{args.env_type}_MBR_DQN_{args.seed}")
    os.makedirs(main_dir, exist_ok=True)
    try:
        weights_path, refs, training_rows, diagnostic_rows, final_steps = (
            train_with_diagnostics(args, main_dir)
        )
        test_summary, test_rows, refs = run_final_test(
            args, main_dir, weights_path, refs, final_steps
        )
        write_rows(
            os.path.join(main_dir, "phase_epoch_metrics.csv"),
            training_rows + diagnostic_rows + test_rows,
            fieldnames=PHASE_FIELDS,
        )
        plot_phase_dynamics(
            os.path.join(main_dir, "phase_dynamics.png"),
            training_rows=training_rows,
            diagnostic_rows=diagnostic_rows,
            test_episode_rows=test_rows,
            refs=refs,
            test_summary=test_summary,
        )
        print(f"[DONE] compact outputs: {main_dir}")
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
