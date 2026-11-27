"""Myopic-best-response vs Tabular-Q with diagnostics and frozen test.

Agent0 is a fixed one-period best response to agent1's previous action. Agent1
learns continuously across 1,000-step training episodes. Every 20,000 training
steps, a separate fixed-seed greedy diagnostic is run without changing Q1 or
the training RNG stream. Final testing uses a copied Q-table and disjoint seeds.
"""

import os
import csv
import pickle
import math
import random
import argparse
from typing import Dict, Any
import numpy as np

from all_in_one_env import BertrandEnvironment_All
from shared_plots_2 import plot_phase_dynamics

# ========= modular exploration schemes =========
EPSILON_SCHEMES = {
    "exponential",
    "linear",
    "persistent",
    "inverse_root",
    "explore_then_commit",
}
ALL_EXPLORATION_SCHEMES = EPSILON_SCHEMES | {"boltzmann"}


class ExplorationSchedule:
    """Time-varying scalar used by an exploration policy."""

    def __init__(self, name: str, log_every: int = 0):
        self.name = name
        self.log_every = max(0, int(log_every))
        self._last_bucket = -1

    def value(self, t: int) -> float:
        raise NotImplementedError

    def maybe_log(self, t: int):
        if not self.log_every:
            return
        bucket = int(t) // self.log_every
        if bucket != self._last_bucket:
            self._last_bucket = bucket
            print(f"[TQL exploration] scheme={self.name} t={t} value={self.value(t):.8g}")


class FunctionSchedule(ExplorationSchedule):
    def __init__(self, name, fn, log_every=0):
        super().__init__(name, log_every)
        self.fn = fn

    def value(self, t: int) -> float:
        return float(np.clip(self.fn(max(0, int(t))), 0.0, 1.0))


def build_exploration_schedule(
    scheme: str,
    *,
    beta: float,
    eps0: float,
    eps_end: float,
    eps_decay_T: int,
    eps_warmup: int,
    persistent_floor: float,
    persistent_beta: float,
    inverse_root_c: float,
    commit_steps: int,
    log_every: int,
) -> ExplorationSchedule:
    """Build an epsilon schedule. Boltzmann uses the exponential target schedule."""
    if scheme not in ALL_EXPLORATION_SCHEMES:
        raise ValueError(f"Unknown exploration scheme: {scheme}")

    if scheme in {"exponential", "boltzmann"}:
        if beta > 0:
            fn = lambda t: math.exp(-beta * t)
        else:
            decay_T = max(1, int(eps_decay_T))
            warmup = max(0, int(eps_warmup))
            lam = math.log(max(1e-12, eps0 / max(1e-12, eps_end))) / decay_T
            fn = lambda t: eps0 if t <= warmup else eps0 * math.exp(-lam * (t - warmup))
        return FunctionSchedule(scheme, fn, log_every)

    if scheme == "linear":
        decay_T = max(1, int(eps_decay_T))
        fn = lambda t: eps_end if t >= decay_T else eps0 + (eps_end - eps0) * t / decay_T
    elif scheme == "persistent":
        if not 0.0 <= persistent_floor <= 1.0:
            raise ValueError("persistent_floor must be in [0, 1]")
        if persistent_beta <= 0:
            raise ValueError("persistent_beta must be positive")
        fn = lambda t: persistent_floor + (eps0 - persistent_floor) * math.exp(-persistent_beta * t)
    elif scheme == "inverse_root":
        if inverse_root_c <= 0:
            raise ValueError("inverse_root_c must be positive")
        fn = lambda t: (1.0 + t / inverse_root_c) ** -0.5
    else:  # explore_then_commit
        if commit_steps < 0:
            raise ValueError("commit_steps must be non-negative")
        fn = lambda t: 1.0 if t < commit_steps else 0.0

    return FunctionSchedule(scheme, fn, log_every)


def epsilon_greedy_entropy(epsilon: float, n_actions: int) -> float:
    """Entropy of epsilon-greedy with one unique greedy action."""
    if n_actions <= 1:
        return 0.0
    epsilon = float(np.clip(epsilon, 0.0, 1.0))
    probs = np.full(n_actions, epsilon / n_actions, dtype=float)
    probs[0] += 1.0 - epsilon
    positive = probs[probs > 0]
    return float(-np.sum(positive * np.log(positive)))


def softmax_probs(qrow: np.ndarray, temperature: float) -> np.ndarray:
    z = (np.asarray(qrow, dtype=float) - float(np.max(qrow))) / max(temperature, 1e-12)
    z = np.clip(z, -700, 0)
    weights = np.exp(z)
    return weights / weights.sum()


def entropy_matched_temperature(qrow: np.ndarray, target_entropy: float) -> float:
    """Numerically choose tau whose softmax entropy is closest to target."""
    qrow = np.asarray(qrow, dtype=float)
    if np.ptp(qrow) <= 1e-12:
        return 1.0
    lo, hi = 1e-8, 1e4
    for _ in range(60):
        mid = math.sqrt(lo * hi)
        probs = softmax_probs(qrow, mid)
        entropy = float(-np.sum(probs[probs > 0] * np.log(probs[probs > 0])))
        if entropy < target_entropy:
            lo = mid
        else:
            hi = mid
    return math.sqrt(lo * hi)


def select_boltzmann_action(
    qrow: np.ndarray,
    t: int,
    schedule: ExplorationSchedule,
    mode: str,
    temperature_min: float,
    temperature_beta: float,
) -> int:
    if mode == "entropy_match":
        target = epsilon_greedy_entropy(schedule.value(t), len(qrow))
        temperature = entropy_matched_temperature(qrow, target)
    else:
        centered = np.asarray(qrow, dtype=float) - float(np.mean(qrow))
        scale = float(np.std(centered))
        standardized = centered / scale if scale > 1e-12 else centered
        temperature = max(temperature_min, math.exp(-temperature_beta * t))
        qrow = standardized
    return int(np.random.choice(len(qrow), p=softmax_probs(qrow, temperature)))



def decode_obs_indices(obs: np.ndarray, m: int, k: int) -> tuple[int, ...]:
    """Decode either MultiDiscrete indices or concatenated one-hot blocks."""
    values = np.asarray(obs).reshape(-1)
    if values.size == 2 * k:
        return tuple(int(value) for value in values)
    if values.size == 2 * k * m:
        return tuple(
            int(np.argmax(values[index * m:(index + 1) * m]))
            for index in range(2 * k)
        )
    raise ValueError(
        f"Unexpected observation length {values.size}; expected {2*k} or {2*k*m}."
    )


def opponent_last_action(obs: np.ndarray, m: int, k: int) -> int:
    """For observation_mode='both', opponent history is the second k-block."""
    return int(decode_obs_indices(obs, m, k)[2 * k - 1])


def immediate_profit(environment, prices, agent_idx: int) -> float:
    env_type = environment.environment_type
    if env_type == "simple":
        demand = environment.demand(prices, agent_idx)
        return float((prices[agent_idx] - environment.mc) * demand)
    if env_type == "linear":
        demand = environment.demand(prices, agent_idx)
        return float((prices[agent_idx] - environment.mc_linear) * demand)
    if env_type == "edgeworth":
        demand = environment.demand(
            prices, [environment.c0, environment.c1], agent_idx
        )
        return float((prices[agent_idx] - environment.mc) * demand)
    if env_type == "calvano":
        demand = environment.demand(
            environment.a, prices, environment.mu, agent_idx
        )
        return float((prices[agent_idx] - environment.c_i) * demand)
    raise ValueError(f"Unknown environment_type: {env_type}")


def precompute_br_table(environment, self_idx: int = 0) -> np.ndarray:
    """Return br[opponent_action] for the fixed myopic MBR agent."""
    prices = np.asarray(environment.action_price_space, dtype=float)
    table = np.zeros(prices.size, dtype=np.int64)
    for opponent_idx, opponent_price in enumerate(prices):
        profits = []
        for own_price in prices:
            joint_prices = [0.0, 0.0]
            joint_prices[self_idx] = float(own_price)
            joint_prices[1 - self_idx] = float(opponent_price)
            profits.append(immediate_profit(environment, joint_prices, self_idx))
        table[opponent_idx] = int(np.argmax(profits))
    return table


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


def make_env_config(args, seed: int, max_steps: int) -> Dict[str, Any]:
    return {
        "environment_type": args.env_type,
        "space_type": "discrete",
        "k": args.k,
        "m": args.m,
        "xi": 0.1,
        "max_steps": int(max_steps),
        "observation_mode": args.observation_mode,
        "mc": 0.0,
        "market_size": 1.0,
        "min_price": 0.0,
        "max_price": 1.0,
        "mc_linear": 1.0,
        "min_price_linear": 0,
        "max_price_linear": 10,
        "c_i": 1.0,
        "a_minus_c_i": 1.0,
        "a_0": 0.0,
        "mu": 0.25,
        "run_id": int(seed),
        "seed": int(seed),
        "debug_obs": False,
    }


def reset_env(environment, seed: int):
    result = environment.reset(seed=int(seed))
    return result[0] if isinstance(result, tuple) else result


def refs_from_env(environment) -> dict:
    return {
        "nash_price": getattr(environment, "nash_price", None),
        "monopoly_price": getattr(environment, "monopoly_price", None),
        "nash_profit": getattr(environment, "nash_profit", None),
        "monopoly_profit": getattr(environment, "monopoly_profit", None),
        "low_p": float(np.min(environment.action_price_space)),
        "high_p": float(np.max(environment.action_price_space)),
        "low_r": 0.0,
        "high_r": getattr(environment, "monopoly_profit", None),
    }


def normalized(value: float, low, high) -> float:
    if low is None or high is None:
        return float("nan")
    denominator = float(high) - float(low)
    if abs(denominator) < 1e-12:
        return float("nan")
    return float((float(value) - float(low)) / denominator)


def summarize_series(p0, p1, r0, r1, refs: dict) -> dict:
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    r0, r1 = np.asarray(r0, float), np.asarray(r1, float)
    size = min(p0.size, p1.size, r0.size, r1.size)
    if size == 0:
        raise RuntimeError("Cannot summarize an empty rollout.")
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


def average_metrics(rows: list[dict]) -> dict:
    return {
        key: float(np.mean([float(row[key]) for row in rows]))
        for key in METRIC_KEYS
    }


def make_phase_row(*, seed, phase, metrics, epoch="", training_steps="",
                   test_episode="") -> dict:
    row = {
        "seed": int(seed),
        "phase": phase,
        "epoch": epoch,
        "training_steps": training_steps,
        "test_episode": test_episode,
    }
    row.update({key: metrics.get(key, float("nan")) for key in METRIC_KEYS})
    return row


def write_rows(path: str, rows: list[dict], fieldnames=None) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=list(fieldnames or (rows[0] if rows else [])),
            extrasaction="ignore",
        )
        if fieldnames or rows:
            writer.writeheader()
            writer.writerows(rows)


def greedy_rollout(
    args, br_table_agent0: np.ndarray, q1: np.ndarray, *, base_seed: int,
    episodes: int, episode_steps: int, phase: str, training_steps: int,
    include_timesteps: bool,
) -> tuple[list[dict], dict, dict]:
    """Evaluate frozen Q-tables; never update Q, counts, or exploration state."""
    from all_in_one_env import BertrandEnvironment_All

    environment = BertrandEnvironment_All(
        make_env_config(args, base_seed, episode_steps)
    )
    price_grid = np.asarray(environment.action_price_space, dtype=float)
    refs = refs_from_env(environment)
    rows, full = [], {
        "price_agent0": [], "price_agent1": [],
        "profit_agent0": [], "profit_agent1": [], "episode_lengths": [],
    }
    try:
        for episode_index in range(int(episodes)):
            observation = reset_env(environment, base_seed + episode_index)
            s0 = np.asarray(observation["agent0"])
            s1 = np.asarray(observation["agent1"])
            p0, p1, r0, r1 = [], [], [], []
            for _ in range(int(episode_steps)):
                opponent_idx = opponent_last_action(s0, args.m, args.k)
                a0 = int(br_table_agent0[opponent_idx])
                state1 = decode_obs_indices(s1, args.m, args.k)
                a1 = int(np.argmax(q1[state1 + (slice(None),)]))


                # next_obs, rewards, terminated, truncated, _ = environment.step({
                #     "agent0": a0, "agent1": a1,
                # })

                next_obs, rewards, terminated, truncated, infos = environment.step({
                    "agent0": a0,
                    "agent1": a1,
                })

                info0 = infos.get("agent0", {})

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


                p0.append(float(price_grid[a0]))
                p1.append(float(price_grid[a1]))
                r0.append(float(rewards["agent0"]))
                r1.append(float(rewards["agent1"]))
                s0 = np.asarray(next_obs["agent0"])
                s1 = np.asarray(next_obs["agent1"])
                if terminated.get("__all__", False) or truncated.get("__all__", False):
                    break
            metrics = summarize_series(p0, p1, r0, r1, refs)
            rows.append(make_phase_row(
                seed=args.current_seed,
                phase=phase,
                metrics=metrics,
                training_steps=training_steps,
                test_episode=(episode_index + 1 if phase == "test" else ""),
            ))
            if include_timesteps:
                full["price_agent0"].extend(p0)
                full["price_agent1"].extend(p1)
                full["profit_agent0"].extend(r0)
                full["profit_agent1"].extend(r1)
                full["episode_lengths"].append(len(p0))
    finally:
        environment.close()
    return rows, full, refs


def export_test_behavior(args, seed_dir: str, full: dict, price_grid: np.ndarray) -> tuple[int, int]:
    p0 = np.asarray(full["price_agent0"], dtype=float)
    p1 = np.asarray(full["price_agent1"], dtype=float)
    r0 = np.asarray(full["profit_agent0"], dtype=float)
    r1 = np.asarray(full["profit_agent1"], dtype=float)
    lengths = [int(value) for value in full["episode_lengths"]]
    size = min(p0.size, p1.size, r0.size, r1.size)
    if size == 0 or sum(lengths) != size:
        raise RuntimeError("Frozen test timestep data are missing or misaligned.")

    i0 = np.abs(p0[:, None] - price_grid[None, :]).argmin(axis=1)
    i1 = np.abs(p1[:, None] - price_grid[None, :]).argmin(axis=1)
    counts = np.zeros((price_grid.size, price_grid.size), dtype=np.int64)
    np.add.at(counts, (i0, i1), 1)
    distribution = []
    for action0 in range(price_grid.size):
        for action1 in range(price_grid.size):
            count = int(counts[action0, action1])
            distribution.append({
                "seed": args.current_seed,
                "test_seed": args.current_test_seed,
                "action_index_agent0": action0,
                "action_index_agent1": action1,
                "price_agent0": float(price_grid[action0]),
                "price_agent1": float(price_grid[action1]),
                "count": count,
                "probability": float(count / size),
            })
    write_rows(
        os.path.join(seed_dir, "test_joint_price_distribution.csv"), distribution
    )

    representative_episode = len(lengths)
    start = sum(lengths[:-1])
    representative = []
    for offset in range(lengths[-1]):
        position = start + offset
        representative.append({
            "seed": args.current_seed,
            "test_seed": args.current_test_seed,
            "test_episode": representative_episode,
            "timestep": offset + 1,
            "price_agent0": float(p0[position]),
            "price_agent1": float(p1[position]),
            "profit_agent0": float(r0[position]),
            "profit_agent1": float(r1[position]),
        })
    write_rows(
        os.path.join(seed_dir, "test_representative_episode.csv"), representative
    )
    return int(size), int(representative_episode)


def train_one_seed(args, seed: int, seed_dir: str):
    # from all_in_one_env import BertrandEnvironment_All
    # from shared_plots import plot_phase_dynamics

    args.current_seed = int(seed)
    args.current_diagnostic_seed = int(args.diagnostic_seed_base + seed)
    args.current_test_seed = int(args.test_seed_base + seed)
    random.seed(seed)
    np.random.seed(seed)

    epoch_steps = args.total_steps // args.num_epochs
    training_episodes_per_epoch = epoch_steps // args.training_episode_steps
    environment = BertrandEnvironment_All(
        make_env_config(args, seed, args.training_episode_steps)
    )
    br_table_agent0 = precompute_br_table(environment, self_idx=0)
    q1 = environment.q_table_agent_1
    price_grid = np.asarray(environment.action_price_space, dtype=float)
    refs = refs_from_env(environment)
    schedule = build_exploration_schedule(
        args.exploration_scheme,
        beta=float(args.beta or 0.0),
        eps0=args.eps0,
        eps_end=args.eps_end,
        eps_decay_T=args.eps_decay_T,
        eps_warmup=args.eps_warmup,
        persistent_floor=args.persistent_floor,
        persistent_beta=args.persistent_beta,
        inverse_root_c=args.inverse_root_c,
        commit_steps=args.commit_steps,
        log_every=args.eps_log_every,
    )

    observation = reset_env(environment, seed)
    s0 = np.asarray(observation["agent0"])
    s1 = np.asarray(observation["agent1"])
    training_rows, diagnostic_rows = [], []
    train_t = 0
    try:
        for epoch in range(1, args.num_epochs + 1):
            prices0, prices1, profits0, profits1 = [], [], [], []
            for _ in range(epoch_steps):
                schedule.maybe_log(train_t)
                schedule_value = schedule.value(train_t)
                opponent_idx = opponent_last_action(s0, args.m, args.k)
                a0 = int(br_table_agent0[opponent_idx])
                state1 = decode_obs_indices(s1, args.m, args.k)
                qrow1 = q1[state1 + (slice(None),)]
                greedy1 = int(np.argmax(qrow1))

                if args.exploration_scheme == "boltzmann":
                    a1 = select_boltzmann_action(
                        qrow1, train_t, schedule, args.boltzmann_mode,
                        args.temperature_min, args.temperature_beta,
                    )
                else:
                    explore1 = bool(np.random.rand() < schedule_value)
                    a1 = int(np.random.randint(len(qrow1))) if explore1 else greedy1

                next_obs, rewards, terminated, truncated, _ = environment.step({
                    "agent0": a0, "agent1": a1,
                })
                r0, r1 = float(rewards["agent0"]), float(rewards["agent1"])
                next_s0 = np.asarray(next_obs["agent0"])
                next_s1 = np.asarray(next_obs["agent1"])

                next_state1 = decode_obs_indices(next_s1, args.m, args.k)
                old1 = float(q1[state1 + (a1,)])
                q1[state1 + (a1,)] = (
                    (1.0 - args.alpha) * old1
                    + args.alpha * (
                        r1 + args.gamma * float(np.max(
                            q1[next_state1 + (slice(None),)]
                        ))
                    )
                )
                prices0.append(float(price_grid[a0]))
                prices1.append(float(price_grid[a1]))
                profits0.append(r0)
                profits1.append(r1)
                s0, s1 = next_s0, next_s1
                train_t += 1

                if (
                    train_t < args.total_steps
                    and (
                        terminated.get("__all__", False)
                        or truncated.get("__all__", False)
                    )
                ):
                    observation = reset_env(environment, seed + train_t)
                    s0 = np.asarray(observation["agent0"])
                    s1 = np.asarray(observation["agent1"])

            training_rows.append(make_phase_row(
                seed=seed,
                phase="training",
                epoch=epoch,
                training_steps=train_t,
                metrics=summarize_series(
                    prices0, prices1, profits0, profits1, refs
                ),
            ))

            # Some environment implementations seed NumPy/Python globally in
            # reset(). Preserve the training RNG streams so diagnostic calls
            # cannot change any later exploratory training action.
            numpy_rng_state = np.random.get_state()
            python_rng_state = random.getstate()
            try:
                diagnostic_episode_rows, _, diagnostic_refs = greedy_rollout(
                    args, br_table_agent0, q1,
                    base_seed=args.current_diagnostic_seed,
                    episodes=args.diagnostic_episodes,
                    episode_steps=args.diagnostic_episode_steps,
                    phase="diagnostic",
                    training_steps=train_t,
                    include_timesteps=False,
                )
            finally:
                np.random.set_state(numpy_rng_state)
                random.setstate(python_rng_state)
            refs.update({
                key: value for key, value in diagnostic_refs.items()
                if refs.get(key) is None and value is not None
            })
            diagnostic_rows.append(make_phase_row(
                seed=seed,
                phase="diagnostic",
                epoch=epoch,
                training_steps=train_t,
                metrics=average_metrics(diagnostic_episode_rows),
            ))
            print(
                f"[SEED {seed}] epoch={epoch}/{args.num_epochs} "
                f"training_steps={train_t}/{args.total_steps} "
                f"schedule={schedule.value(train_t):.6g}"
            )
    finally:
        environment.close()

    frozen_br_table = np.asarray(br_table_agent0, dtype=np.int64).copy()
    frozen_q1 = np.asarray(q1).copy()
    weights_path = os.path.join(seed_dir, "final_policy_weights.pkl")
    with open(weights_path, "wb") as file:
        pickle.dump({
            "agent0": {"br_table": frozen_br_table},
            "agent1": {"q_table": frozen_q1},
            "metadata": {
                "seed": seed,
                "total_steps": args.total_steps,
                "num_epochs": args.num_epochs,
                "epoch_steps": epoch_steps,
                "training_episode_steps": args.training_episode_steps,
                "training_episodes_per_epoch": training_episodes_per_epoch,
                "alpha": args.alpha,
                "gamma": args.gamma,
                "exploration_scheme": args.exploration_scheme,
                "beta": args.beta,
            },
        }, file)

    test_rows, test_full, test_refs = greedy_rollout(
        args, frozen_br_table, frozen_q1,
        base_seed=args.current_test_seed,
        episodes=args.test_episodes,
        episode_steps=args.test_episode_steps,
        phase="test",
        training_steps=args.total_steps,
        include_timesteps=True,
    )
    refs.update({
        key: value for key, value in test_refs.items()
        if refs.get(key) is None and value is not None
    })
    test_metrics = average_metrics(test_rows)
    test_timesteps, representative_episode = export_test_behavior(
        args, seed_dir, test_full, price_grid
    )
    # test_summary = {
    #     "seed": seed,
    #     "diagnostic_seed": args.current_diagnostic_seed,
    #     "test_seed": args.current_test_seed,
    #     "env_type": args.env_type,
    #     "training_steps": args.total_steps,
    #     "num_epochs": args.num_epochs,
    #     "steps_per_epoch": epoch_steps,
    #     "training_episode_steps": args.training_episode_steps,
    #     "training_episodes_per_epoch": training_episodes_per_epoch,
    #     "test_episodes": args.test_episodes,
    #     "test_timesteps": test_timesteps,
    #     "representative_episode": representative_episode,
    #     "nash_price": refs["nash_price"],
    #     "monopoly_price": refs["monopoly_price"],
    #     "nash_profit": refs["nash_profit"],
    #     "monopoly_profit": refs["monopoly_profit"],
    #     "collusion_agent0": test_metrics["collusion_agent0"],
    #     "collusion_agent1": test_metrics["collusion_agent1"],
    #     "rpdi_agent0": test_metrics["rpdi_agent0"],
    #     "rpdi_agent1": test_metrics["rpdi_agent1"],
    #     "dispersion_cv": test_metrics["dispersion_cv"],
    #     "alpha": args.alpha,
    #     "gamma": args.gamma,
    #     "exploration_scheme": args.exploration_scheme,
    #     "beta": args.beta,
    #     "final_schedule_value": schedule.value(args.total_steps),
    # }

    test_summary = {
        "pairing": "mbr_agent0_vs_tql_agent1",
        "seed": seed,
        "diagnostic_seed": args.current_diagnostic_seed,
        "test_seed": args.current_test_seed,
        "env_type": args.env_type,
        "training_steps": args.total_steps,
        "test_episodes": args.test_episodes,
        "test_timesteps": test_timesteps,
        "representative_episode": representative_episode,
        "nash_price": refs.get("nash_price"),
        "monopoly_price": refs.get("monopoly_price"),
        "nash_profit": refs.get("nash_profit"),
        "monopoly_profit": refs.get("monopoly_profit"),
        "collusion_agent0": test_metrics["collusion_agent0"],
        "collusion_agent1": test_metrics["collusion_agent1"],
        "rpdi_agent0": test_metrics["rpdi_agent0"],
        "rpdi_agent1": test_metrics["rpdi_agent1"],
        "dispersion_cv": test_metrics["dispersion_cv"],
    }

    
    write_rows(os.path.join(seed_dir, "test_metrics.csv"), [test_summary])
    write_rows(
        os.path.join(seed_dir, "phase_epoch_metrics.csv"),
        training_rows + diagnostic_rows + test_rows,
        fieldnames=PHASE_FIELDS,
    )
    plot_phase_dynamics(
        os.path.join(seed_dir, "phase_dynamics.png"),
        training_rows=training_rows,
        diagnostic_rows=diagnostic_rows,
        test_episode_rows=test_rows,
        refs=refs,
        test_summary=test_summary,
    )
    return training_rows + diagnostic_rows + test_rows, test_summary


def parse_args():
    parser = argparse.ArgumentParser(
        description="MBR-vs-TQL: 100 interleaved training/diagnostic epochs plus frozen test."
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--start_seed", type=int, default=1)
    parser.add_argument("--num_seeds", type=int, default=1)
    parser.add_argument("--total_steps", "--train_iters", "--total_steps_learning",
                        dest="total_steps",
                        type=int, default=1_000_000)
    parser.add_argument("--num_epochs", type=int, default=100)
    parser.add_argument("--training_episode_steps", "--episode_len", "--max_steps",
                        dest="training_episode_steps",
                        type=int, default=1_000)
    parser.add_argument("--diagnostic_episodes", type=int, default=1)
    parser.add_argument("--diagnostic_episode_steps", type=int, default=1_000)
    parser.add_argument("--test_episodes", type=int, default=10)
    parser.add_argument("--test_episode_steps", type=int, default=1_000)
    # Accepted for compatibility with the former Slurm command line.  When
    # supplied, split the old single evaluation length across test episodes.
    parser.add_argument("--eval_episode_len", "--total_steps_eval",
                        dest="eval_episode_len", type=int, default=None,
                        help=argparse.SUPPRESS)
    parser.add_argument("--diagnostic_seed_base", type=int, default=100_000)
    parser.add_argument("--test_seed_base", type=int, default=1_000_000)
    parser.add_argument("--output_root", type=str, default="logs")
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--env_type", choices=["simple", "edgeworth", "calvano", "linear"],
                        default="calvano")
    parser.add_argument("--m", type=int, default=15)
    parser.add_argument("--k", type=int, default=1)
    parser.add_argument("--observation_mode", type=str,
                        default=os.getenv("OBS_MODE", "both"))

    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--exploration_scheme", choices=sorted(ALL_EXPLORATION_SCHEMES),
                        default="exponential")
    parser.add_argument("--beta", type=float, default=4e-6)
    parser.add_argument("--eps0", type=float, default=1.0)
    parser.add_argument("--eps_end", type=float, default=0.000335)
    parser.add_argument("--eps_decay_T", type=int, default=498_659)
    parser.add_argument("--eps_warmup", type=int, default=0)
    parser.add_argument("--eps_log_every", type=int, default=100_000)
    parser.add_argument("--persistent_floor", type=float, default=0.05)
    parser.add_argument("--persistent_beta", type=float, default=6.3369e-6)
    parser.add_argument("--inverse_root_c", type=float, default=8922.16)
    parser.add_argument("--commit_steps", type=int, default=249_917)
    parser.add_argument("--boltzmann_mode", choices=["entropy_match", "standardized"],
                        default="standardized")
    parser.add_argument("--temperature_min", type=float, default=0.01)
    parser.add_argument("--temperature_beta", type=float, default=2.3026e-6)
    parser.add_argument("--do_plot", type=int, choices=[0, 1], default=1,
                        help=argparse.SUPPRESS)
    parser.add_argument("--save_per_run_outputs", type=int, choices=[0, 1], default=1,
                        help=argparse.SUPPRESS)
    parser.add_argument("--curve_epoch_steps", type=int, default=None,
                        help=argparse.SUPPRESS)
    parser.add_argument("--eval_epoch_steps", type=int, default=None,
                        help=argparse.SUPPRESS)
    parser.add_argument("--effective_visit_threshold", type=int, default=10,
                        help=argparse.SUPPRESS)
    parser.add_argument("--plot_dpi", type=int, default=300,
                        help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.eval_episode_len is not None:
        if args.eval_episode_len <= 0 or args.eval_episode_len % args.test_episodes != 0:
            parser.error("--eval_episode_len must be positive and divisible by --test_episodes")
        args.test_episode_steps = args.eval_episode_len // args.test_episodes

    if args.observation_mode != "both":
        parser.error("MBR requires --observation_mode both to observe the opponent's last action")
    if args.k <= 0 or args.m <= 1:
        parser.error("--k must be positive and --m must exceed one")
    if args.total_steps <= 0 or args.num_epochs <= 0:
        parser.error("--total_steps and --num_epochs must be positive")
    if args.total_steps % args.num_epochs != 0:
        parser.error(
            "--total_steps must be divisible by --num_epochs so every epoch has equal training steps"
        )
    epoch_steps = args.total_steps // args.num_epochs
    if args.training_episode_steps <= 0:
        parser.error("--training_episode_steps must be positive")
    if epoch_steps % args.training_episode_steps != 0:
        parser.error(
            "steps per reporting epoch must be divisible by --training_episode_steps; "
            "with the default design, 20,000 / 1,000 = 20 training episodes per epoch"
        )
    if min(args.diagnostic_episodes, args.diagnostic_episode_steps,
           args.test_episodes, args.test_episode_steps) <= 0:
        parser.error("diagnostic/test episode counts and lengths must be positive")
    return args


def main():
    args = parse_args()
    if args.seed is not None:
        seeds = [int(args.seed)]
    else:
        seeds = list(range(args.start_seed, args.start_seed + args.num_seeds))

    experiment_name = args.run_name or (
        f"MBR_TQL_{args.env_type}_{args.exploration_scheme}_"
        f"{args.total_steps}ts_{args.num_epochs}epochs"
    )
    experiment_dir = os.path.join(args.output_root, experiment_name)
    os.makedirs(experiment_dir, exist_ok=True)
    all_phase_rows, all_test_rows = [], []
    for seed in seeds:
        seed_dir = os.path.join(experiment_dir, f"seed_{seed}")
        os.makedirs(seed_dir, exist_ok=True)
        phase_rows, test_summary = train_one_seed(args, seed, seed_dir)
        all_phase_rows.extend(phase_rows)
        all_test_rows.append(test_summary)
        print(
            f"[DONE SEED {seed}] collusion=("
            f"{test_summary['collusion_agent0']:.4f}, "
            f"{test_summary['collusion_agent1']:.4f}), "
            f"rpdi=({test_summary['rpdi_agent0']:.4f}, "
            f"{test_summary['rpdi_agent1']:.4f}), "
            f"dispersion_cv={test_summary['dispersion_cv']:.4f}"
        )

    if len(seeds) > 1:
        write_rows(
            os.path.join(experiment_dir, "phase_epoch_metrics_all_seeds.csv"),
            all_phase_rows,
            fieldnames=PHASE_FIELDS,
        )
        write_rows(
            os.path.join(experiment_dir, "test_metrics_all_seeds.csv"),
            all_test_rows,
        )
    print(f"[DONE] compact outputs: {experiment_dir}")


if __name__ == "__main__":
    main()
