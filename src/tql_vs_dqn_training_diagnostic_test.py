"""Self-contained TQL pretraining plus TQL-vs-DQN co-learning.

If no compatible checkpoint exists, this file first runs TQL-vs-TQL
pretraining.  It then transfers agent0's Q-table into the TQL-vs-DQN stage,
where both TQL and DQN keep learning.  No separate pretraining script is
required.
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
from tql_policy import TQLPolicy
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


def default_pretrained_weights_path(args) -> str:
    run_name = args.pretrain_run_name or (
        f"TQL_TQL_{args.env_type}_exponential_"
        f"{args.pretrain_total_steps}ts_{args.pretrain_num_epochs}epochs"
    )
    return os.path.join(
        args.output_root, run_name, f"seed_{args.seed}",
        "final_policy_weights.pkl",
    )


def reset_environment(environment, seed: int):
    result = environment.reset(seed=int(seed))
    return result[0] if isinstance(result, tuple) else result


def pretraining_references(environment) -> dict:
    return {
        "nash_price": getattr(environment, "nash_price", None),
        "monopoly_price": getattr(environment, "monopoly_price", None),
        "nash_profit": getattr(environment, "nash_profit", None),
        "monopoly_profit": getattr(environment, "monopoly_profit", None),
    }


def summarize_pretraining_series(p0, p1, r0, r1, refs: dict) -> dict:
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    r0, r1 = np.asarray(r0, float), np.asarray(r1, float)
    size = min(p0.size, p1.size, r0.size, r1.size)
    if size == 0:
        raise RuntimeError("Cannot summarize an empty TQL pretraining rollout.")
    p0, p1, r0, r1 = p0[:size], p1[:size], r0[:size], r1[:size]
    mean_p0, mean_p1 = float(np.mean(p0)), float(np.mean(p1))
    mean_r0, mean_r1 = float(np.mean(r0)), float(np.mean(r1))
    sigma = np.abs(p0 - p1) / np.sqrt(2.0)
    return {
        "mean_price_agent0": mean_p0,
        "mean_price_agent1": mean_p1,
        "mean_profit_agent0": mean_r0,
        "mean_profit_agent1": mean_r1,
        "collusion_agent0": normalized(
            mean_r0, refs["nash_profit"], refs["monopoly_profit"]
        ),
        "collusion_agent1": normalized(
            mean_r1, refs["nash_profit"], refs["monopoly_profit"]
        ),
        "rpdi_agent0": normalized(
            mean_p0, refs["nash_price"], refs["monopoly_price"]
        ),
        "rpdi_agent1": normalized(
            mean_p1, refs["nash_price"], refs["monopoly_price"]
        ),
        "dispersion_cv": float(np.mean(
            sigma / (0.5 * (p0 + p1) + 1e-6)
        )),
    }


def greedy_q_diagnostic(args, q0: np.ndarray, q1: np.ndarray, refs: dict) -> dict:
    """Frozen greedy diagnostic: no Q update and no exploration-clock update."""
    environment = BertrandEnvironment_All(
        make_env_config(args, args.pretrain_diagnostic_seed_base + args.seed)
    )
    price_grid = np.asarray(environment.action_price_space, dtype=float)
    episode_metrics = []
    try:
        for episode in range(args.pretrain_diagnostic_episodes):
            observation = reset_environment(
                environment,
                args.pretrain_diagnostic_seed_base + args.seed + episode,
            )
            s0 = np.asarray(observation["agent0"])
            s1 = np.asarray(observation["agent1"])
            p0, p1, r0, r1 = [], [], [], []
            for _ in range(args.pretrain_diagnostic_episode_steps):
                a0 = int(np.argmax(q0[tuple(s0) + (slice(None),)]))
                a1 = int(np.argmax(q1[tuple(s1) + (slice(None),)]))
                next_obs, rewards, terminated, truncated, _ = environment.step({
                    "agent0": a0, "agent1": a1,
                })
                p0.append(float(price_grid[a0]))
                p1.append(float(price_grid[a1]))
                r0.append(float(rewards["agent0"]))
                r1.append(float(rewards["agent1"]))
                s0 = np.asarray(next_obs["agent0"])
                s1 = np.asarray(next_obs["agent1"])
                if terminated.get("__all__", False) or truncated.get("__all__", False):
                    break
            episode_metrics.append(
                summarize_pretraining_series(p0, p1, r0, r1, refs)
            )
    finally:
        environment.close()
    return {
        key: float(np.mean([row[key] for row in episode_metrics]))
        for key in METRIC_KEYS
    }


def run_tql_pretraining(args, checkpoint_path: str) -> None:
    """Train two TQL agents continuously across 1,000-step env episodes."""
    seed_dir = os.path.dirname(checkpoint_path)
    os.makedirs(seed_dir, exist_ok=True)
    environment = BertrandEnvironment_All(make_env_config(args, args.seed))
    q0 = np.asarray(environment.q_table_agent_0)
    q1 = np.asarray(environment.q_table_agent_1)
    price_grid = np.asarray(environment.action_price_space, dtype=float)
    refs = pretraining_references(environment)
    epoch_steps = args.pretrain_total_steps // args.pretrain_num_epochs
    observation = reset_environment(environment, args.seed)
    s0 = np.asarray(observation["agent0"])
    s1 = np.asarray(observation["agent1"])
    train_t = 0
    training_rows, diagnostic_rows = [], []
    try:
        for epoch in range(1, args.pretrain_num_epochs + 1):
            prices0, prices1, profits0, profits1 = [], [], [], []
            for _ in range(epoch_steps):
                epsilon = float(np.exp(-args.pretrain_beta * train_t))
                qrow0 = q0[tuple(s0) + (slice(None),)]
                qrow1 = q1[tuple(s1) + (slice(None),)]
                a0 = (
                    int(np.random.randint(args.m))
                    if np.random.random() < epsilon else int(np.argmax(qrow0))
                )
                a1 = (
                    int(np.random.randint(args.m))
                    if np.random.random() < epsilon else int(np.argmax(qrow1))
                )
                next_obs, rewards, terminated, truncated, _ = environment.step({
                    "agent0": a0, "agent1": a1,
                })
                next_s0 = np.asarray(next_obs["agent0"])
                next_s1 = np.asarray(next_obs["agent1"])
                reward0 = float(rewards["agent0"])
                reward1 = float(rewards["agent1"])
                old0 = float(q0[tuple(s0) + (a0,)])
                old1 = float(q1[tuple(s1) + (a1,)])
                q0[tuple(s0) + (a0,)] = (
                    (1.0 - args.pretrain_alpha) * old0
                    + args.pretrain_alpha * (
                        reward0 + args.tql_gamma * float(np.max(
                            q0[tuple(next_s0) + (slice(None),)]
                        ))
                    )
                )
                q1[tuple(s1) + (a1,)] = (
                    (1.0 - args.pretrain_alpha) * old1
                    + args.pretrain_alpha * (
                        reward1 + args.tql_gamma * float(np.max(
                            q1[tuple(next_s1) + (slice(None),)]
                        ))
                    )
                )
                prices0.append(float(price_grid[a0]))
                prices1.append(float(price_grid[a1]))
                profits0.append(reward0)
                profits1.append(reward1)
                s0, s1 = next_s0, next_s1
                train_t += 1
                done = bool(
                    terminated.get("__all__", False)
                    or truncated.get("__all__", False)
                )
                if done and train_t < args.pretrain_total_steps:
                    observation = reset_environment(environment, args.seed + train_t)
                    s0 = np.asarray(observation["agent0"])
                    s1 = np.asarray(observation["agent1"])

            training_rows.append(make_phase_row(
                seed=args.seed, phase="pretraining", epoch=epoch,
                training_steps=train_t,
                metrics=summarize_pretraining_series(
                    prices0, prices1, profits0, profits1, refs
                ),
            ))
            numpy_state, python_state = np.random.get_state(), random.getstate()
            try:
                diagnostic_metrics = greedy_q_diagnostic(args, q0, q1, refs)
            finally:
                np.random.set_state(numpy_state)
                random.setstate(python_state)
            diagnostic_rows.append(make_phase_row(
                seed=args.seed, phase="pretraining_diagnostic", epoch=epoch,
                training_steps=train_t, metrics=diagnostic_metrics,
            ))
            print(
                f"[TQL PRETRAIN] epoch={epoch}/{args.pretrain_num_epochs} "
                f"steps={train_t}/{args.pretrain_total_steps} epsilon={epsilon:.8g}"
            )
    finally:
        environment.close()

    with open(checkpoint_path, "wb") as file:
        pickle.dump({
            "agent0": {"q_table": np.asarray(q0).copy()},
            "agent1": {"q_table": np.asarray(q1).copy()},
            "metadata": {
                "seed": args.seed,
                "total_steps": args.pretrain_total_steps,
                "num_epochs": args.pretrain_num_epochs,
                "training_episode_steps": args.pretrain_training_episode_steps,
                "alpha": args.pretrain_alpha,
                "gamma": args.tql_gamma,
                "exploration_scheme": "exponential",
                "beta": args.pretrain_beta,
            },
        }, file)
    write_rows(
        os.path.join(seed_dir, "pretraining_phase_epoch_metrics.csv"),
        training_rows + diagnostic_rows,
        fieldnames=PHASE_FIELDS,
    )


def pretraining_checkpoint_matches(path: str, args) -> tuple[bool, str]:
    try:
        with open(path, "rb") as file:
            metadata = pickle.load(file).get("metadata", {})
    except Exception as error:
        return False, f"unreadable checkpoint ({error})"
    expected = {
        "seed": args.seed,
        "total_steps": args.pretrain_total_steps,
        "num_epochs": args.pretrain_num_epochs,
        "training_episode_steps": args.pretrain_training_episode_steps,
        "alpha": args.pretrain_alpha,
        "gamma": args.tql_gamma,
        "exploration_scheme": "exponential",
        "beta": args.pretrain_beta,
    }
    mismatches = []
    for key, expected_value in expected.items():
        actual = metadata.get(key)
        if isinstance(expected_value, float):
            matches = actual is not None and np.isclose(
                float(actual), expected_value, rtol=0.0, atol=1e-12
            )
        else:
            matches = actual == expected_value
        if not matches:
            mismatches.append(f"{key}={actual!r}, expected={expected_value!r}")
    return not mismatches, "; ".join(mismatches)


def prepare_pretrained_q(args) -> tuple[np.ndarray, str]:
    """Reuse a compatible checkpoint or create it inside this same script."""
    path = args.pretrained_tql_weights or default_pretrained_weights_path(args)
    if args.pretrained_tql_weights:
        if args.pretrain_mode == "retrain":
            raise ValueError(
                "--pretrained_tql_weights cannot be combined with "
                "--pretrain_mode retrain"
            )
        return load_pretrained_q(args, path)

    exists = os.path.exists(path)
    compatible, reason = (
        pretraining_checkpoint_matches(path, args) if exists else (False, "missing")
    )
    if args.pretrain_mode == "reuse":
        if not exists:
            raise FileNotFoundError(f"Pretraining checkpoint is missing: {path}")
        if not compatible:
            raise ValueError(f"Pretraining checkpoint is incompatible: {reason}")
    elif args.pretrain_mode == "retrain" or not compatible:
        if exists and args.pretrain_mode == "auto":
            print(f"[TQL PRETRAIN] incompatible checkpoint; retraining: {reason}")
        set_global_seeds(args.seed)
        run_tql_pretraining(args, path)
    else:
        print(f"[TQL PRETRAIN] reusing compatible checkpoint: {path}")
    return load_pretrained_q(args, path)


def load_pretrained_q(args, path: str | None = None) -> tuple[np.ndarray, str]:
    """Load agent0 Q from the unified TQL-vs-TQL final snapshot."""
    path = path or args.pretrained_tql_weights or default_pretrained_weights_path(args)
    if not os.path.exists(path):
        raise FileNotFoundError(
            "Pretrained TQL checkpoint was not found: " + path + "\n"
            "Use --pretrain_mode auto/retrain to create it inside this script."
        )
    if path.lower().endswith(".npy"):
        q_table = np.load(path)
    else:
        with open(path, "rb") as file:
            payload = pickle.load(file)
        entry = payload.get("agent0", payload) if isinstance(payload, dict) else payload
        if not isinstance(entry, dict):
            raise ValueError(f"Unsupported pretrained checkpoint structure: {path}")
        q_table = entry.get("q_table", entry.get("q"))
        if q_table is None:
            raise ValueError(f"No agent0 q_table/q entry found in: {path}")
    expected = (args.m,) * (2 * args.k) + (args.m,)
    q_table = np.asarray(q_table, dtype=np.float32)
    if q_table.shape != expected:
        raise ValueError(
            f"Pretrained Q shape {q_table.shape} does not match expected {expected}."
        )
    return q_table.copy(), path


def tql_policy_config(args, initial_q: np.ndarray, *, train_enabled: bool, seed: int) -> dict:
    """Fine-tuning starts a new, low-exploration clock from the pretrained Q."""
    return {
        "m": args.m,
        "k": args.k,
        "gamma": args.tql_gamma,
        "train_enabled": bool(train_enabled),
        "alpha_init": args.tql_finetune_alpha,
        "update_every_n": args.tql_update_every_n,
        "p_update": args.tql_update_probability,
        "freeze_after_timesteps": 0,
        "epsilon_mode": "exp",
        "epsilon_start": args.tql_epsilon_start,
        "epsilon_end": args.tql_epsilon_end,
        "epsilon_decay_timesteps": args.tql_epsilon_decay_steps,
        "init_q": np.asarray(initial_q, dtype=np.float32),
        "seed": int(seed),
    }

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


def build_algorithm(
    args, *, seed: int, train_dqn: bool, train_tql: bool,
    phase: str, initial_q: np.ndarray,
):
    env_config = make_env_config(args, seed)
    tql_config = tql_policy_config(
        args, initial_q, train_enabled=train_tql, seed=seed
    )
    config = base_dqn_config(
        env_config, callback_factory(phase, env_config)
    ).multi_agent(
        policies={
            "agent0": PolicySpec(policy_class=TQLPolicy, config=tql_config),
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


def train_with_diagnostics(args, main_dir: str, initial_q: np.ndarray, pretrained_path: str):
    algorithm = build_algorithm(
        args, seed=args.seed, train_dqn=True, train_tql=True,
        phase="TQL_DQN_TRAIN", initial_q=initial_q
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
                numpy_rng_state = np.random.get_state()
                python_rng_state = random.getstate()
                torch_rng_state = torch.random.get_rng_state()
                try:
                    diag_hist, refs = manual_rollout_hist(
                        algorithm.get_policy("agent0"), algorithm.get_policy("agent1"),
                        args, base_seed=args.diagnostic_seed,
                        episodes=args.diagnostic_episodes, refs_hint=refs,
                        include_timesteps=False,
                    )
                finally:
                    np.random.set_state(numpy_rng_state)
                    random.setstate(python_rng_state)
                    torch.random.set_rng_state(torch_rng_state)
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
            "metadata": {
                "pretrained_tql_weights": os.path.abspath(pretrained_path),
                "tql_finetune_alpha": args.tql_finetune_alpha,
                "tql_epsilon_start": args.tql_epsilon_start,
                "tql_epsilon_end": args.tql_epsilon_end,
                "training_steps": sampled,
            },
        }
        weights_path = os.path.join(main_dir, "final_policy_weights.pkl")
        with open(weights_path, "wb") as file:
            pickle.dump(weights, file)
        return weights_path, refs, training_rows, diagnostic_rows, sampled
    finally:
        algorithm.stop()


def run_final_test(
    args, main_dir: str, weights_path: str, refs_hint: dict,
    final_training_steps: int, initial_q: np.ndarray,
):
    algorithm = build_algorithm(
        args, seed=args.test_seed, train_dqn=False, train_tql=False,
        phase="TQL_DQN_FINAL_TEST", initial_q=initial_q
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
            "pretrained_tql_weights": os.path.abspath(
                weights.get("metadata", {}).get("pretrained_tql_weights", "")
            ),
            "tql_finetune_alpha": args.tql_finetune_alpha,
            "tql_final_timestep": weights["agent0"].get("t"),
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
    parser.add_argument("--output_root", type=str, default="logs")
    parser.add_argument("--pretrained_tql_weights", type=str, default=None)
    parser.add_argument("--pretrain_run_name", type=str, default=None)
    parser.add_argument(
        "--pretrain_mode", choices=["auto", "reuse", "retrain"], default="auto",
        help=(
            "auto: reuse a compatible checkpoint or pretrain; "
            "reuse: require a compatible checkpoint; "
            "retrain: always rerun the integrated TQL-TQL stage"
        ),
    )
    parser.add_argument("--pretrain_total_steps", type=int, default=1_000_000)
    parser.add_argument("--pretrain_num_epochs", type=int, default=100)
    parser.add_argument("--pretrain_training_episode_steps", type=int, default=1_000)
    parser.add_argument("--pretrain_diagnostic_episodes", type=int, default=1)
    parser.add_argument("--pretrain_diagnostic_episode_steps", type=int, default=1_000)
    parser.add_argument("--pretrain_diagnostic_seed_base", type=int, default=100_000)
    parser.add_argument("--pretrain_alpha", type=float, default=0.1)
    parser.add_argument("--pretrain_beta", type=float, default=4e-6)
    parser.add_argument("--tql_finetune_alpha", type=float, default=0.01)
    parser.add_argument("--tql_gamma", type=float, default=0.95)
    parser.add_argument("--tql_update_every_n", type=int, default=1)
    parser.add_argument("--tql_update_probability", type=float, default=1.0)
    parser.add_argument("--tql_epsilon_start", type=float, default=0.05)
    parser.add_argument("--tql_epsilon_end", type=float, default=0.001)
    parser.add_argument("--tql_epsilon_decay_steps", type=int, default=None)
    parser.add_argument("--diagnostic_interval", type=int, default=1)
    parser.add_argument("--diagnostic_episodes", type=int, default=1)
    parser.add_argument(
        "--test_episodes", type=int, default=10,
        help="10 episodes x max_steps=1000 gives a 10,000-step frozen test",
    )
    args = parser.parse_args()

    if args.diagnostic_seed is None:
        args.diagnostic_seed = args.seed + 12345
    if args.tql_epsilon_decay_steps is None:
        args.tql_epsilon_decay_steps = args.total_steps
    if args.tql_finetune_alpha <= 0 or args.tql_finetune_alpha > 1:
        parser.error("--tql_finetune_alpha must be in (0, 1]")
    if not 0 < args.pretrain_alpha <= 1:
        parser.error("--pretrain_alpha must be in (0, 1]")
    if args.tql_finetune_alpha >= args.pretrain_alpha:
        parser.error("--tql_finetune_alpha must be smaller than --pretrain_alpha")
    if args.pretrain_beta <= 0:
        parser.error("--pretrain_beta must be positive")
    if args.pretrain_total_steps <= 0 or args.pretrain_num_epochs <= 0:
        parser.error("pretraining steps and epochs must be positive")
    if args.pretrain_total_steps % args.pretrain_num_epochs != 0:
        parser.error("--pretrain_total_steps must be divisible by --pretrain_num_epochs")
    pretrain_epoch_steps = args.pretrain_total_steps // args.pretrain_num_epochs
    if (
        args.pretrain_training_episode_steps <= 0
        or pretrain_epoch_steps % args.pretrain_training_episode_steps != 0
    ):
        parser.error(
            "pretraining steps per epoch must be divisible by "
            "--pretrain_training_episode_steps"
        )
    if args.pretrain_training_episode_steps != args.max_steps:
        parser.error(
            "integrated pretraining requires --pretrain_training_episode_steps "
            "to equal --max_steps"
        )
    if min(
        args.pretrain_diagnostic_episodes,
        args.pretrain_diagnostic_episode_steps,
    ) <= 0:
        parser.error("pretraining diagnostic counts and lengths must be positive")
    if args.pretrain_diagnostic_episode_steps != args.max_steps:
        parser.error(
            "integrated pretraining requires --pretrain_diagnostic_episode_steps "
            "to equal --max_steps"
        )
    if args.tql_update_every_n <= 0:
        parser.error("--tql_update_every_n must be positive")
    if not 0 < args.tql_update_probability <= 1:
        parser.error("--tql_update_probability must be in (0, 1]")
    if not 0 <= args.tql_epsilon_end <= args.tql_epsilon_start <= 1:
        parser.error("require 0 <= TQL epsilon_end <= epsilon_start <= 1")
    if args.diagnostic_interval <= 0:
        parser.error("--diagnostic_interval must be positive")
    if args.max_steps != 1000:
        parser.error("the unified TQL-DQN protocol requires --max_steps 1000")
    if args.m != 15 or args.k != 1:
        parser.error("integrated TQL pretraining currently requires --m 15 and --k 1")
    if args.total_steps <= 0 or args.total_steps % 1000 != 0:
        parser.error("--total_steps must be a positive multiple of 1000")
    if args.diagnostic_episodes <= 0 or args.test_episodes <= 0:
        parser.error("episode counts must be positive")
    if len({args.seed, args.diagnostic_seed, args.test_seed}) != 3:
        parser.error("training, diagnostic, and test seeds must be distinct")

    main_dir = os.path.join(args.output_root, f"{args.env_type}_TQL_DQN_{args.seed}")
    os.makedirs(main_dir, exist_ok=True)
    try:
        # Stage 1 runs locally without Ray.  Reset all RNG streams afterward,
        # so a reused checkpoint and a freshly trained one produce the same
        # stage-2 random stream.
        initial_q, pretrained_path = prepare_pretrained_q(args)
        print(f"[PRETRAINED TQL] loaded: {pretrained_path}")
        set_global_seeds(args.seed)
        if not ray.is_initialized():
            ray.init(ignore_reinit_error=True, include_dashboard=False)
        register_env("bertrand", lambda config: BertrandEnvironment_All(config))
        weights_path, refs, training_rows, diagnostic_rows, final_steps = (
            train_with_diagnostics(args, main_dir, initial_q, pretrained_path)
        )
        test_summary, test_rows, refs = run_final_test(
            args, main_dir, weights_path, refs, final_steps, initial_q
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
