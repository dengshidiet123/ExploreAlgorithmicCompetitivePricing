import numpy as np
from gymnasium.spaces import Dict, Discrete, MultiDiscrete
from ray.rllib.env import MultiAgentEnv
from scipy import optimize


class BertrandEnvironment_All(MultiAgentEnv):
    """
    Discrete-only, single-learner (agent1) vs scripted opponent (agent0).
    Fine-tuning friendly:
      - Opponent cycles among {Nash, Middle, Monopoly} within each episode
        using ratios, e.g., [0.333, 0.333, 0.334].
      - Unified band grid around [p_N, p_M]; simple/edgeworth nonnegative clamp.
      - Precomputed BR table (+ delta-optimal set) for O(1) BR-hit checks.
    """

    # ---------------------- Demand functions ----------------------
    def demand_linear(self, p, agent_idx):
        if p[0] < p[1]:
            return (10 - p[0]) / 2 if agent_idx == 0 else 0
        elif p[0] == p[1]:
            return (10 - p[0]) / 4
        else:
            return 0 if agent_idx == 0 else (10 - p[1]) / 2

    def demand_edgeworth(self, p, c, agent_idx):
        if p[0] < p[1]:
            return min(self.c0, self.market_size - p[0]) if agent_idx == 0 else 0
        elif p[0] == p[1]:
            return (self.market_size - p[0]) / 2
        else:
            return 0 if agent_idx == 0 else min(self.c1, self.market_size - p[1])

    def demand_calvano(self, a, p, mu, agent_idx):
        return np.exp((a[agent_idx] - p[agent_idx]) / mu) / (
            np.sum(np.exp((a - p) / mu)) + np.exp(self.a_0 / mu)
        )

    def demand_simple(self, p, agent_idx):
        if agent_idx == 0:
            if p[0] < p[1]:
                return self.market_size - p[0]
            elif p[0] == p[1]:
                return 0.5 * (self.market_size - p[0])
            else:
                return 0
        else:
            if p[0] < p[1]:
                return 0
            elif p[0] == p[1]:
                return 0.5 * (self.market_size - p[1])
            else:
                return self.market_size - p[1]

    # ---------------------- Init ----------------------
    def __init__(self, config=None):
        super().__init__()
        config = {} if config is None else dict(config)

        # Basics
        self.environment_type = config.get("environment_type", "simple")  # simple/edgeworth/calvano/linear
        self._agent_ids = ["agent0", "agent1"]  # agent0=scripted, agent1=learner
        self.agents = self._agent_ids
        self.k = int(config.get("k", 1))
        self.xi = float(config.get("xi", 0.1))
        self.observation_mode = str(config.get("observation_mode", "both")).lower()
        assert self.observation_mode in {"self", "opponent", "both"}

        # Roles & scripted opponent
        self.role_map = config.get("role_map", {"agent0": "scripted", "agent1": "learner"})
        self.opponent_type = config.get("opponent_type", "cycle_nmm_ratio")
        # ratios per episode (Nash, Middle, Monopoly); will be normalized
        self.cycle_ratios = list(config.get("cycle_ratios", [0.333, 0.333, 0.334]))
        self._cycle_segments = []   # (idx, length_in_steps) computed at episode start

        # Randomness
        self.seed = config.get("seed", None)
        self.rng = np.random.default_rng(self.seed if self.seed is not None else None)

        # Eval flag (for info only)
        self.eval_mode = bool(config.get("eval_mode", False))

        # Economics
        self.mc = float(config.get("mc", 0))
        self.market_size = float(config.get("market_size", 1))
        self.min_price = float(config.get("min_price", 0.0))
        self.max_price = float(config.get("max_price", 1.0))

        # linear-only bounds
        self.mc_linear = float(config.get("mc_linear", 1.0)) if self.environment_type == "linear" else None
        self.min_price_linear = float(config.get("min_price_linear", 0.0)) if self.environment_type == "linear" else None
        self.max_price_linear = float(config.get("max_price_linear", 10.0)) if self.environment_type == "linear" else None

        # Calvano/logit
        self.c_i = config.get("c_i", 1) if self.environment_type == "calvano" else None
        self.a = np.array([self.c_i + config.get("a_minus_c_i", 1)] * 2) if self.environment_type == "calvano" else None
        self.a_0 = config.get("a_0", 0) if self.environment_type == "calvano" else None
        self.mu = float(config.get("mu", 0.25)) if self.environment_type == "calvano" else None

        # Edgeworth capacities
        self.c0 = float(config.get("c_0", 0.6)) if self.environment_type == "edgeworth" else None
        self.c1 = float(config.get("c_1", 0.6)) if self.environment_type == "edgeworth" else None

        # --- Nash / Monopoly by environment ---
        if self.environment_type == "simple":
            self.demand = self.demand_simple
            self.nash = self.mc
            self.monopoly = float(self.market_size / 2)
            self.nash_profit = (self.nash - self.mc) * self.demand([self.nash, self.nash], 0)
            self.monopoly_profit = (self.monopoly - self.mc) * self.demand([self.monopoly, self.monopoly], 0)
            hard_low, hard_high = self.min_price, self.max_price

        elif self.environment_type == "edgeworth":
            self.demand = self.demand_edgeworth
            self.nash = self.mc
            self.monopoly = float(self.market_size / 2)
            self.nash_profit = (self.nash - self.mc) * self.demand([self.nash, self.nash], [self.c0, self.c1], 0)
            self.monopoly_profit = (self.monopoly - self.mc) * self.demand([self.monopoly, self.monopoly], [self.c0, self.c1], 0)
            hard_low, hard_high = self.min_price, self.max_price

        elif self.environment_type == "calvano":
            self.demand = self.demand_calvano

            def nash_func(p):
                g = np.exp(self.a_0 / self.mu) + np.exp((self.a[0] - p[0]) / self.mu) + np.exp((self.a[1] - p[1]) / self.mu)
                outs = []
                for i in range(2):
                    f = np.exp((self.a[i] - p[i]) / self.mu)
                    f_d = f * (-1 / self.mu)
                    demand = f / g
                    # simplification of derivative; sufficient for root-finding here
                    demand_derivative = (f_d * g - f * f_d) / (g * g)
                    outs.append(demand + (p[i] - self.c_i) * demand_derivative)
                return outs

            nash_sol = optimize.root(nash_func, np.array([1.5, 1.5]))
            self.nash = float(nash_sol.x[0])

            def monopoly_func(p):
                return -(p[0] - self.c_i) * self.demand(self.a, p, self.mu, 0)

            monopoly_sol = optimize.minimize(monopoly_func, np.array([0.0]))
            self.monopoly = float(monopoly_sol.x[0])

            self.nash_profit = (self.nash - self.c_i) * self.demand(self.a, [self.nash, self.nash], self.mu, 0)
            self.monopoly_profit = (self.monopoly - self.c_i) * self.demand(self.a, [self.monopoly, self.monopoly], self.mu, 0)
            hard_low, hard_high = -1e3, 1e3

        elif self.environment_type == "linear":
            self.demand = self.demand_linear
            self.nash = float(self.mc_linear)

            def monopoly_func(p):
                q = (10 - p) / 2
                return -(p * q - q)

            monopoly_sol = optimize.minimize(monopoly_func, np.array([1.0]))
            self.monopoly = float(np.round(monopoly_sol.x[0], 3))
            self.nash_profit = (self.nash - self.mc_linear) * self.demand([self.nash, self.nash], 0)
            self.monopoly_profit = (self.monopoly - self.mc_linear) * self.demand([self.monopoly, self.monopoly], 0)
            hard_low, hard_high = self.min_price_linear, self.max_price_linear

        else:
            raise ValueError(f"Unknown environment_type={self.environment_type}")

        # ---------- Band grid + feasibility clipping ----------
        self.enforce_nonnegative = bool(config.get("enforce_nonnegative", True))
        if self.enforce_nonnegative and self.environment_type in {"simple", "edgeworth"}:
            hard_low = max(hard_low, 0.0)

        delta_pm = float(self.monopoly - self.nash)
        band_low = self.nash - self.xi * delta_pm
        band_high = self.monopoly + self.xi * delta_pm

        self.low_price = float(np.clip(band_low, hard_low, hard_high))
        self.high_price = float(np.clip(band_high, hard_low, hard_high))

        # ---- Discrete grid ----
        self.m = int(config.get("m", 15))
        self.action_price_space = np.linspace(self.low_price, self.high_price, self.m)

        def _nearest_nonneg_idx(x: float) -> int:
            x2 = max(x, 0.0) if (self.enforce_nonnegative and self.environment_type in {"simple", "edgeworth"}) else x
            return int(np.argmin(np.abs(self.action_price_space - float(x2))))

        # Three targets: Nash, Middle, Monopoly
        self.mid_price = 0.5 * (self.nash + self.monopoly)
        self.nash_idx = _nearest_nonneg_idx(self.nash)
        self.mid_idx = _nearest_nonneg_idx(self.mid_price)
        self.mono_idx = _nearest_nonneg_idx(self.monopoly)

        # ---- Observation/Action spaces ----
        self._obs_hist_len = self.k if self.observation_mode in {"self", "opponent"} else (2 * self.k)
        self.observation_space = Dict({
            "agent0": MultiDiscrete([self.m] * self._obs_hist_len),
            "agent1": MultiDiscrete([self.m] * self._obs_hist_len),
        })
        self.action_space = Dict({"agent0": Discrete(self.m), "agent1": Discrete(self.m)})

        # ---- Precompute BR table (learner vs opponent grid) ----
        self._profit = np.zeros((self.m, self.m), dtype=np.float64)  # [opp_idx, self_idx]
        for oi, p_op in enumerate(self.action_price_space):
            for si, p_self in enumerate(self.action_price_space):
                if self.environment_type == "simple":
                    self._profit[oi, si] = (p_self - self.mc) * self.demand([p_op, p_self], 1)
                elif self.environment_type == "edgeworth":
                    self._profit[oi, si] = (p_self - self.mc) * self.demand([p_op, p_self], [self.c0, self.c1], 1)
                elif self.environment_type == "calvano":
                    self._profit[oi, si] = (p_self - self.c_i) * self.demand(self.a, [p_op, p_self], self.mu, 1)
                elif self.environment_type == "linear":
                    self._profit[oi, si] = (p_self - self.mc_linear) * self.demand([p_op, p_self], 1)

        self.br_best_idx = np.argmax(self._profit, axis=1).astype(int)
        delta_frac = float(config.get("br_delta_frac", 0.01))
        best_val = self._profit.max(axis=1, keepdims=True)
        self.br_set_mask = (self._profit >= (1.0 - delta_frac) * best_val)
        self.br_tolerance_bins = int(config.get("br_tolerance_bins", 1))

        # ---- Episode length / counters ----
        self.max_steps = int(config.get("max_steps", 1000))
        self.current_step = 0

        # seeds for spaces
        self._seed_spaces(self.seed)
        self.reset(seed=self.seed)

    # ---------------------- helpers ----------------------
    def _seed_spaces(self, seed):
        if seed is None:
            return
        for i, aid in enumerate(self._agent_ids):
            s_a = int(seed) + 100 * i + 1
            s_o = int(seed) + 100 * i + 2
            try:
                self.action_space[aid].seed(s_a)
            except Exception:
                pass
            try:
                self.observation_space[aid].seed(s_o)
            except Exception:
                pass

    def _build_obs_for(self, agent_id):
        if self.observation_mode == "self":
            return np.array(self.price_history[agent_id]).reshape(-1)
        elif self.observation_mode == "opponent":
            opp = "agent1" if agent_id == "agent0" else "agent0"
            return np.array(self.price_history[opp]).reshape(-1)
        else:
            opp = "agent1" if agent_id == "agent0" else "agent0"
            return np.concatenate([self.price_history[agent_id], self.price_history[opp]]).reshape(-1)

    # --- scripted opponent index for cycle_nmm_ratio ---
    def _recompute_cycle_segments(self):
        """Compute segment lengths from ratios and current max_steps."""
        r = np.array(self.cycle_ratios, dtype=float)
        r = np.maximum(r, 0.0)
        if r.sum() <= 0:
            r = np.array([1.0, 0.0, 0.0])
        r = r / r.sum()

        lengths = np.floor(r * self.max_steps).astype(int)
        remainder = self.max_steps - int(lengths.sum())
        # distribute remainder to front segments to ensure total == max_steps
        for i in range(remainder):
            lengths[i % len(lengths)] += 1

        # order: Nash -> Middle -> Monopoly
        self._cycle_segments = [
            (int(self.nash_idx), int(lengths[0])),
            (int(self.mid_idx), int(lengths[1])),
            (int(self.mono_idx), int(lengths[2])),
        ]
        self._cycle_ptr = 0
        self._cycle_left = self._cycle_segments[0][1]

    def _scripted_index(self) -> int:
        """Return the scripted opponent's current action index (grid)"""
        if self.opponent_type == "cycle_nmm_ratio":
            idx, _ = self._cycle_segments[self._cycle_ptr]
            self._cycle_left -= 1
            if self._cycle_left <= 0:
                self._cycle_ptr = (self._cycle_ptr + 1) % len(self._cycle_segments)
                self._cycle_left = self._cycle_segments[self._cycle_ptr][1]
            return int(idx)

        # Fallbacks / other fixed modes (optional)
        if self.opponent_type == "fixed_nash":
            return int(self.nash_idx)
        if self.opponent_type == "fixed_middle":
            return int(self.mid_idx)
        if self.opponent_type == "fixed_monopoly":
            return int(self.mono_idx)
        if self.opponent_type == "random":
            return int(self.rng.integers(self.m))

        # default
        return int(self.nash_idx)

    # ---------------------- reset / step ----------------------
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(int(seed))
            self._seed_spaces(int(seed))

        # init histories with k random indices
        self.price_history = {}
        for i, aid in enumerate(self._agent_ids):
            sub_seed = (int(seed) + 100 * i + 123) if seed is not None else None
            rng = np.random.default_rng(sub_seed) if sub_seed is not None else self.rng
            idxs = [int(rng.integers(self.m)) for _ in range(self.k)]
            self.price_history[aid] = np.array(idxs, dtype=int)

        self.action_history = {
            aid: [float(self.action_price_space[idx]) for idx in self.price_history[aid]]
            for aid in self._agent_ids
        }
        self.current_step = 0

        # recompute episode-local cycle segments from ratios & max_steps
        if self.opponent_type == "cycle_nmm_ratio":
            self._recompute_cycle_segments()
        else:
            # initialize pointer even if not used
            self._cycle_segments = [(int(self.nash_idx), self.max_steps)]
            self._cycle_ptr = 0
            self._cycle_left = self.max_steps

        obs = {aid: self._build_obs_for(aid) for aid in self._agent_ids}
        return obs, {}

    def step(self, actions_dict: dict):
        # scripted opponent covers agent0 action
        if self.role_map.get("agent0", "scripted") == "scripted":
            actions_dict["agent0"] = self._scripted_index()
        else:
            actions_dict["agent0"] = int(actions_dict["agent0"])
        actions_dict["agent1"] = int(actions_dict["agent1"])

        # roll-in
        for aid in self._agent_ids:
            self.price_history[aid] = np.roll(self.price_history[aid], -1)
            self.price_history[aid][-1] = actions_dict[aid]

        obs = {aid: self._build_obs_for(aid) for aid in self._agent_ids}
        self.current_step += 1

        # prices
        o_idx = int(self.price_history["agent0"][-1])
        s_idx = int(self.price_history["agent1"][-1])
        p0 = float(self.action_price_space[o_idx])
        p1 = float(self.action_price_space[s_idx])
        prices = [p0, p1]
        self.action_history["agent0"].append(p0)
        self.action_history["agent1"].append(p1)

        # rewards
        rewards = {}
        if self.environment_type == "simple":
            rewards["agent0"] = (p0 - self.mc) * self.demand(prices, 0)
            rewards["agent1"] = (p1 - self.mc) * self.demand(prices, 1)
        elif self.environment_type == "edgeworth":
            rewards["agent0"] = (p0 - self.mc) * self.demand(prices, [self.c0, self.c1], 0)
            rewards["agent1"] = (p1 - self.mc) * self.demand(prices, [self.c0, self.c1], 1)
        elif self.environment_type == "calvano":
            rewards["agent0"] = (p0 - self.c_i) * self.demand(self.a, prices, self.mu, 0)
            rewards["agent1"] = (p1 - self.c_i) * self.demand(self.a, prices, self.mu, 1)
        elif self.environment_type == "linear":
            rewards["agent0"] = (p0 - self.mc_linear) * self.demand(prices, 0)
            rewards["agent1"] = (p1 - self.mc_linear) * self.demand(prices, 1)

        # truncation at episode end
        reach_limit = (self.current_step >= self.max_steps)
        terminated = {aid: False for aid in self.agents}
        truncated = {aid: reach_limit for aid in self.agents}
        terminated["__all__"] = False
        truncated["__all__"] = reach_limit

        # BR hit (delta-set + ±bins tolerance)
        hit = bool(self.br_set_mask[o_idx, s_idx])
        if not hit and self.br_tolerance_bins > 0:
            for d in range(1, self.br_tolerance_bins + 1):
                if (s_idx - d) >= 0 and self.br_set_mask[o_idx, s_idx - d]:
                    hit = True; break
                if (s_idx + d) < self.m and self.br_set_mask[o_idx, s_idx + d]:
                    hit = True; break
        br_hit = int(hit)

        info = {
            "agent0": {
                "action": p0, "reward": rewards["agent0"],
                "nash": self.nash, "monopoly": self.monopoly,
                "low_price": self.low_price, "high_price": self.high_price,
            },
            "agent1": {
                "action": p1, "reward": rewards["agent1"],
                "nash": self.nash, "monopoly": self.monopoly,
                "low_price": self.low_price, "high_price": self.high_price,
                "opponent_price": p0,
                "br_action": int(self.br_best_idx[o_idx]),
                "br_hit": br_hit,
                "eval": self.eval_mode,
            },
        }

        return obs, rewards, terminated, truncated, info

    def render(self, mode="human"):
        pass
