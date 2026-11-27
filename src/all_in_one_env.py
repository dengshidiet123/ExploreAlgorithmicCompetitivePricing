import numpy as np
from gymnasium.spaces import Box, Dict, Discrete, MultiDiscrete
from ray.rllib.env import MultiAgentEnv
from scipy import optimize

class BertrandEnvironment_All(MultiAgentEnv):

    # ---------------------- demand functions (未改) ----------------------
    def demand_linear(self, p, agent_idx):
        if p[0] < p[1]:
            if agent_idx == 0:
                d0 = (10 - p[0]) / 2
                return d0
            elif agent_idx == 1:
                return 0
        elif p[0] == p[1]:
            d = (10 - p[0]) / (2 * 2)
            return d
        else:
            if agent_idx == 0:
                return 0
            elif agent_idx == 1:
                d1 = (10 - p[1]) / 2
                return d1

    def demand_edgeworth(self, p, c, agent_idx):
        if p[0] < p[1]:
            if agent_idx == 0:
                d0 = min(self.c0, self.market_size - p[0])
                return d0
            elif agent_idx == 1:
                d1 = 0
                return d1
        elif p[0] == p[1]:
            d = (self.market_size - p[0]) / 2
            return d
        else:
            if agent_idx == 0:
                d0 = 0
                return d0
            elif agent_idx == 1:
                d1 = min(self.c1, self.market_size - p[1])
                return d1

    def demand_calvano(self, a, p, mu, agent_idx):
        return np.exp((a[agent_idx] - p[agent_idx]) / mu) / (np.sum(np.exp((a - p) / mu)) + np.exp(self.a_0 / mu))

    def demand_simple(self, p, agent_idx):
        if agent_idx == 0:
            if p[0] < p[1]:
                return self.market_size - p[0]
            elif p[0] == p[1]:
                return 0.5 * (self.market_size - p[0])
            else:
                return 0
        elif agent_idx == 1:
            if p[0] < p[1]:
                return 0
            elif p[0] == p[1]:
                return 0.5 * (self.market_size - p[1])
            else:
                return self.market_size - p[1]

    # ---------------------- init ----------------------
    def __init__(self, config=None):
        super(BertrandEnvironment_All, self).__init__()

        if config is None:
            config = {}

        self.environment_type = config.get("environment_type", "simple")
        self.num_agents = 2
        self._agent_ids = ["agent0", "agent1"]
        self.agents = ["agent0", "agent1"]
        self.space_type = config.get("space_type", "discrete")
        self.run_id = config.get("run_id", 0)

        self.debug_obs = bool(config.get("debug_obs", False))        # 是否打印调试信息
        self.debug_obs_steps = int(config.get("debug_obs_steps", 10)) # 只打印前 N 个 time steps


        self.k = config.get("k", 1)
        self.xi = config.get("xi", 0.1)

        # ---- 新增：观测模式 ----
        self.observation_mode = str(config.get("observation_mode", "both")).lower()
        assert self.observation_mode in {"self", "opponent", "both"}, \
            f"observation_mode must be one of 'self'|'opponent'|'both', got {self.observation_mode}"

        # ---- 新增：统一 seed 设置（保存并建立本地 RNG）----
        self.seed = config.get("seed", None)
        self.rng = np.random.default_rng(self.seed if self.seed is not None else None)

        # simple/edgeworth 公参
        self.mc = config.get("mc", 0)
        self.market_size = config.get("market_size", 1)
        self.min_price = config.get("min_price", 0.0)
        self.max_price = config.get("max_price", 1.0)

        # calvano
        self.c_i = config.get("c_i", 1) if self.environment_type == "calvano" else None
        self.a = np.array([self.c_i + config.get("a_minus_c_i", 1)] * self.num_agents) if self.environment_type == "calvano" else None
        self.a_0 = config.get("a_0", 0) if self.environment_type == "calvano" else None
        self.mu = config.get("mu", 0.25) if self.environment_type == "calvano" else None

        # edgeworth
        self.c0 = config.get("c_0", 0.6) if self.environment_type == "edgeworth" else None
        self.c1 = config.get("c_1", 0.6) if self.environment_type == "edgeworth" else None

        # linear
        self.mc_linear = config.get("mc_linear", 1.0) if self.environment_type == "linear" else None
        self.min_price_linear = config.get("min_price_linear", 0) if self.environment_type == "linear" else None
        self.max_price_linear = config.get("max_price_linear", 10) if self.environment_type == "linear" else None

        # -------- 按类型初始化（未改核心逻辑）--------
        if self.environment_type == "simple":
            self.demand = self.demand_simple
            self.nash = self.mc
            print('Nash Price:', self.nash)
            self.monopoly = float(self.market_size/2)
            print('Monopoly Price:', self.monopoly)
            self.nash_profit = (self.nash - self.mc) * self.demand([self.nash, self.nash], 0)
            print('Nash Profit:', self.nash_profit)
            self.monopoly_profit = (self.monopoly - self.mc) * self.demand([self.monopoly, self.monopoly], 0)
            print('Monopoly Profit:', self.monopoly_profit)
            self.low_price = self.min_price
            self.high_price = self.max_price

        elif self.environment_type == "calvano":
            self.demand = self.demand_calvano

            def nash_func(p):
                g_x = np.exp(self.a_0 / self.mu)
                for i in range(self.num_agents):
                    g_x += np.exp((self.a[i] - p[i]) / self.mu)
                function_list = []
                for i in range(self.num_agents):
                    f_x = np.exp((self.a[i] - p[i]) / self.mu)
                    f_x_d = f_x*(-1/self.mu)
                    g_x_d = f_x_d
                    demand = f_x / g_x
                    demand_derivative = (f_x_d*g_x - g_x_d*f_x)/(g_x*g_x)
                    function_list.append(demand + (p[i] - self.c_i) * demand_derivative)
                return function_list

            nash_sol = optimize.root(nash_func, np.array([1.5, 1.5]))
            self.nash = nash_sol.x[0]
            print('Nash Price:', self.nash)

            def monopoly_func(p):
                return -(p[0] - self.c_i) * self.demand(self.a, p, self.mu, 0)

            monopoly_sol = optimize.minimize(monopoly_func, np.array([0]))
            self.monopoly = monopoly_sol.x[0]
            print('Monopoly Price:', self.monopoly)

            self.nash_profit = (self.nash - self.c_i) * self.demand(self.a, [self.nash, self.nash], self.mu, 0)
            print('Nash Profit:', self.nash_profit)
            self.monopoly_profit = (self.monopoly - self.c_i) * self.demand(self.a, [self.monopoly, self.monopoly], self.mu, 0)
            print('Monopoly Profit:', self.monopoly_profit)

            self.low_price = self.nash - self.xi * (self.monopoly - self.nash)
            print("Low price: ", self.low_price)
            self.high_price = self.monopoly + self.xi * (self.monopoly - self.nash)
            print("High price: ", self.high_price)

        elif self.environment_type == "edgeworth":
            self.demand = self.demand_edgeworth
            self.nash = self.mc
            print('Nash Price:', self.nash)
            self.monopoly = float(self.market_size/2)
            print('Monopoly Price:', self.monopoly)
            self.nash_profit = (self.nash - self.mc) * self.demand([self.nash, self.nash], [self.c0, self.c1], 0)
            print('Nash Profit:', self.nash_profit)
            self.monopoly_profit = (self.monopoly - self.mc) * self.demand([self.monopoly, self.monopoly], [self.c0, self.c1], 0)
            print('Monopoly Profit:', self.monopoly_profit)
            self.low_price = self.min_price
            self.high_price = self.max_price

        elif self.environment_type == "linear":
            self.demand = self.demand_linear
            self.nash = self.mc_linear
            print('Nash Price:', self.nash)

            def monopoly_func(p):
                q = (10 - p) / 2
                return -(p * q - q)

            monopoly_sol = optimize.minimize(monopoly_func, np.array([1.0]))
            monopoly = round(monopoly_sol.x[0], 3)
            self.monopoly = monopoly
            print('Monopoly Price:', self.monopoly)

            self.nash_profit = (self.nash - self.mc_linear) * self.demand([self.nash, self.nash], 0)
            print('Nash Profit:', self.nash_profit)
            self.monopoly_profit = (self.monopoly - self.mc_linear) * self.demand([self.monopoly, self.monopoly], 0)
            print('Monopoly Profit:', self.monopoly_profit)

            self.low_price = self.min_price_linear
            self.high_price = self.max_price_linear

        self.reward_range = (-float('inf'), float('inf'))
        self.current_step = 0
        self.max_steps = config.get("max_steps", 10000)
        self.action_history = {}

        # ---- 根据观测模式决定观测长度 ----
        self._obs_hist_len = self.k if self.observation_mode in {"self", "opponent"} else (2 * self.k)

        # ---- 定义 spaces，并在下方进行 seed ----
        if self.space_type == "discrete":
            self.m = config.get("m", 15)
            self.action_price_space = np.linspace(self.low_price, self.high_price, self.m)
            print("action choices: ", len(self.action_price_space))
            print(self.action_price_space)

            # 若你在外部用到 q_table，需要它与观测长度保持一致：
            shape = tuple([self.m] * (self._obs_hist_len + 1))
            self.q_table_agent_0 = np.zeros(shape)
            self.q_table_agent_1 = np.zeros(shape)

            self.observation_space = Dict({
                "agent0": MultiDiscrete([self.m] * self._obs_hist_len),
                "agent1": MultiDiscrete([self.m] * self._obs_hist_len),
            })
            self.action_space = Dict({
                "agent0": Discrete(self.m),
                "agent1": Discrete(self.m),
            })

        elif self.space_type == "continuous":
            self.observation_space = Dict({
                "agent0": Box(low=self.low_price, high=self.high_price, shape=(self._obs_hist_len,)),
                "agent1": Box(low=self.low_price, high=self.high_price, shape=(self._obs_hist_len,)),
            })
            self.action_space = Dict({
                "agent0": Box(low=self.low_price, high=self.high_price, shape=(1,)),
                "agent1": Box(low=self.low_price, high=self.high_price, shape=(1,)),
            })
            # print(self.observation_space["agent0"])
            # print(self.observation_space["agent0"])

        # ---- 关键：为各子空间设置可复现的 seed ----
        self._seed_spaces(self.seed)

        # 初次 reset（尊重 seed）
        self.reset(seed=self.seed)


    def _debug_print_obs(self, observation, actions_dict=None):


        """只在前 debug_obs_steps 步打印观测与对应价格（含三种模式的还原）。"""
        if not self.debug_obs:
            return
        # 注意：reset 后 self.current_step 仍为 0；step 里会 ++
        t = self.current_step
        if t >= self.debug_obs_steps:
            return

        print(f"\n[DEBUG][t={t}] observation_mode={self.observation_mode!r} space={self.space_type!r}")

        def idx_to_price_seq(idx_seq):
            # 将离散索引序列映射为价格序列；连续则原样返回
            if self.space_type == "discrete":
                return [float(self.action_price_space[int(i)]) for i in idx_seq]
            else:
                return [float(x) for x in idx_seq]

        for aid in self._agent_ids:
            # 本 agent 的 obs（按模式生成的）
            obs_vec = np.array(observation[aid]).reshape(-1)
            print(f"  {aid} | obs = {obs_vec}")

            # 为了核对：把 obs 拆成 self/opponent 对应的价格序列
            if self.observation_mode == "self":
                own_hist = self.price_history[aid]
                print(f"       own_hist(idx)= {own_hist}")
                print(f"       own_hist(price)= {idx_to_price_seq(own_hist)}")

            elif self.observation_mode == "opponent":
                opp = "agent1" if aid == "agent0" else "agent0"
                opp_hist = self.price_history[opp]
                print(f"       opp_hist(idx)= {opp_hist}")
                print(f"       opp_hist(price)= {idx_to_price_seq(opp_hist)}")

            elif self.observation_mode == "both":
                opp = "agent1" if aid == "agent0" else "agent0"
                own_hist = self.price_history[aid]
                opp_hist = self.price_history[opp]
                print(f"       own_hist(idx)= {own_hist}")
                print(f"       own_hist(price)= {idx_to_price_seq(own_hist)}")
                print(f"       opp_hist(idx)= {opp_hist}")
                print(f"       opp_hist(price)= {idx_to_price_seq(opp_hist)}")

        # 若在 step 中调用，顺便打印“当前动作→价格”
        if actions_dict is not None:
            if self.space_type == "discrete":
                a0, a1 = int(actions_dict["agent0"]), int(actions_dict["agent1"])
                p0 = float(self.action_price_space[a0])
                p1 = float(self.action_price_space[a1])
            else:
                p0, p1 = float(actions_dict["agent0"][0]), float(actions_dict["agent1"][0])
                a0, a1 = p0, p1  # 连续动作与价格相同

            print(f"  actions → prices: agent0: {a0} → {p0:.4f} | agent1: {a1} → {p1:.4f}")


    # ---------------------- 新增：对 spaces 做逐子空间 seed ----------------------
    def _seed_spaces(self, seed):
        """给 Dict 中每个子空间设定各自的 seed（稳定地派生）。"""
        if seed is None:
            return
        for i, aid in enumerate(self._agent_ids):
            s_a = int(seed) + 100 * i + 1
            s_o = int(seed) + 100 * i + 2
            if isinstance(self.action_space, Dict) and aid in self.action_space.spaces:
                try:
                    self.action_space[aid].seed(s_a)
                except Exception:
                    pass
            if isinstance(self.observation_space, Dict) and aid in self.observation_space.spaces:
                try:
                    self.observation_space[aid].seed(s_o)
                except Exception:
                    pass

    # ---------------------- 工具：根据模式构造观测 ----------------------
    # def _build_obs_for(self, agent_id):
    #     """返回单个 agent 的观测（长度 = self._obs_hist_len）"""
    #     if self.observation_mode == "self":
    #         hist = np.array(self.price_history[agent_id])
    #         return hist.reshape(-1)
    #     elif self.observation_mode == "opponent":
    #         opp = "agent1" if agent_id == "agent0" else "agent0"
    #         hist = np.array(self.price_history[opp])
    #         return hist.reshape(-1)
    #     else:  # "both"
    #         opp = "agent1" if agent_id == "agent0" else "agent0"
    #         hist_self = np.array(self.price_history[agent_id])
    #         hist_opp  = np.array(self.price_history[opp])
    #         return np.concatenate([hist_self, hist_opp]).reshape(-1)


    def _build_obs_for(self, agent_id):
        """返回单个 agent 的观测（长度 = self._obs_hist_len）"""
        if self.observation_mode == "self":
            # 仍然是“只看自己”的历史，不变
            hist = np.array(self.price_history[agent_id])
            return hist.reshape(-1)

        elif self.observation_mode == "opponent":
            # 仍然是“只看对手”的历史，不变
            opp = "agent1" if agent_id == "agent0" else "agent0"
            hist = np.array(self.price_history[opp])
            return hist.reshape(-1)

        else:  # "both"
            # ✅ 新逻辑：不管是谁，统一按 (agent0, agent1) 顺序拼接
            hist_0 = np.array(self.price_history["agent0"])
            hist_1 = np.array(self.price_history["agent1"])
            return np.concatenate([hist_0, hist_1]).reshape(-1)


    # ---------------------- step（未改核心逻辑，仅改观测构造） ----------------------
    def step(self, actions_dict: dict):
        if self.space_type == "discrete":
            # --- 0) 写动作前，先构造“用于当前决策”的 obs_pre（只含过去K步）
            obs_pre = {aid: self._build_obs_for(aid) for aid in self._agent_ids}

            for agent_id in self._agent_ids:
                actions_dict[agent_id] = int(actions_dict[agent_id])
                self.price_history[agent_id] = np.roll(self.price_history[agent_id], -1)
                self.price_history[agent_id][-1] = actions_dict[agent_id]

            # 构造 obs_post：用于“下一步决策”的观测（包含本步）
            observation = {agent_id: self._build_obs_for(agent_id) for agent_id in self._agent_ids}

            self.current_step += 1

            price_agent0 = self.action_price_space[actions_dict["agent0"]]
            price_agent1 = self.action_price_space[actions_dict["agent1"]]
            self.price_agent0 = price_agent0
            self.price_agent1 = price_agent1
            self.prices = [self.price_agent0, self.price_agent1]
            for i, agent in enumerate(self.agents):
                self.action_history[agent].append(self.prices[i])

            rewards = {}
            if self.environment_type == "simple":
                for i, agent in enumerate(self.agents):
                    rewards[agent] = (self.prices[i] - self.mc) * self.demand(self.prices, i)
            elif self.environment_type == "calvano":
                for i, agent in enumerate(self.agents):
                    rewards[agent] = (self.prices[i] - self.c_i) * self.demand(self.a, self.prices, self.mu, i)
            elif self.environment_type == "edgeworth":
                for i, agent in enumerate(self.agents):
                    rewards[agent] = (self.prices[i] - self.mc) * self.demand(self.prices, [self.c0, self.c1], i)
            elif self.environment_type == "linear":
                for i, agent in enumerate(self.agents):
                    rewards[agent] = (self.prices[i] - self.mc_linear) * self.demand(self.prices, i)

        elif self.space_type == "continuous":

            # --- 0) 写动作前，先构造“用于当前决策”的 obs_pre（只含过去K步）
            obs_pre = {aid: self._build_obs_for(aid) for aid in self._agent_ids}

            for agent_id in self._agent_ids:
                self.price_history[agent_id] = np.roll(self.price_history[agent_id], -1)
                self.price_history[agent_id][-1] = actions_dict[agent_id][0]

            observation = {agent_id: self._build_obs_for(agent_id) for agent_id in self._agent_ids}

            self.current_step += 1
            self.price_agent0 = actions_dict["agent0"][0]
            self.price_agent1 = actions_dict["agent1"][0]
            self.prices = [self.price_agent0, self.price_agent1]
            print("self.prices: ", self.prices)

            for i, agent in enumerate(self.agents):
                self.action_history[agent].append(self.prices[i])

            rewards = {}
            if self.environment_type == "simple":
                for i, agent in enumerate(self.agents):
                    rewards[agent] = (self.prices[i] - self.mc) * self.demand(self.prices, i)
            elif self.environment_type == "calvano":
                for i, agent in enumerate(self.agents):
                    rewards[agent] = (self.prices[i] - self.c_i) * self.demand(self.a, self.prices, self.mu, i)
            elif self.environment_type == "edgeworth":
                for i, agent in enumerate(self.agents):
                    rewards[agent] = (self.prices[i] - self.mc) * self.demand(self.prices, [self.c0, self.c1], i)
            elif self.environment_type == "linear":
                for i, agent in enumerate(self.agents):
                    rewards[agent] = (self.prices[i] - self.mc_linear) * self.demand(self.prices, i)


        # ====== 这里加入“原始调试打印” ======
        if self.debug_obs and self.current_step <= self.debug_obs_steps:
            print(f"\n[STEP DEBUG t={self.current_step}] mode={self.observation_mode!r}, space={self.space_type!r}")
            for aid in self._agent_ids:
                s_prev = np.array(obs_pre[aid]).reshape(-1)
                s_next = np.array(observation[aid]).reshape(-1)

                if self.space_type == "discrete":
                    idx_prev = [int(i) for i in s_prev]
                    idx_next = [int(i) for i in s_next]
                    prices_prev = [float(self.action_price_space[i]) for i in idx_prev]
                    prices_next = [float(self.action_price_space[i]) for i in idx_next]
                    a_idx = int(actions_dict[aid])
                    a_price = float(self.action_price_space[a_idx])
                else:
                    prices_prev = [float(x) for x in s_prev]
                    prices_next = [float(x) for x in s_next]
                    a_idx = actions_dict[aid][0]
                    a_price = float(a_idx)

                print(f"  {aid}:")
                print(f"    state_prev(idx)   = {s_prev}")
                print(f"    state_prev(price) = {prices_prev}")
                print(f"    action(idx)       = {a_idx}")
                print(f"    action(price)     = {a_price:.4f}")
                print(f"    state_next(idx)   = {s_next}")
                print(f"    state_next(price) = {prices_next}")
            # 也可以顺便打印 reward：
            print(f"  rewards: {{aid: {rewards[aid]} for aid in self._agent_ids}}")
        # ====== 调试打印结束 ======



        reach_limit = self.current_step == self.max_steps
        terminated = {}
        truncated = {}
        for i, agent in enumerate(self.agents):
            terminated[agent] = False
            truncated[agent]  = reach_limit
        terminated["__all__"] = False
        truncated["__all__"] = reach_limit





        info = dict(zip(
            self.agents,
            [
                {
                    "action": self.prices[i],
                    "reward": rewards[agent],
                    "nash": self.nash,
                    "monopoly": self.monopoly,
                    "nash_profit": self.nash_profit,
                    "monopoly_profit": self.monopoly_profit,
                    "low_price": self.low_price,
                    "high_price": self.high_price,
                    "low_profit": 0,
                    "high_profit": 2 * self.monopoly_profit
                }
                for i, agent in enumerate(self.agents)
            ]
        ))

        return observation, rewards, terminated, truncated, info

    def render(self, mode='human'):
        pass

    # ---------------------- reset（重点：复现性） ----------------------
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(int(seed))
            self._seed_spaces(int(seed))

        if self.space_type == "discrete":
            self.price_history = {}
            for i, agent_id in enumerate(self._agent_ids):
                sub_seed = (int(seed) + 100 * i + 123) if seed is not None else None
                rng = np.random.default_rng(sub_seed) if sub_seed is not None else None
                random_actions = []
                for _ in range(self.k):
                    if rng is None:
                        a = self.action_space[agent_id].sample()
                    else:
                        a = int(rng.integers(self.m))
                    random_actions.append(a)

                self.price_history[agent_id] = random_actions
                random_prices = [self.action_price_space[a] for a in random_actions]
                self.action_history[agent_id] = random_prices

            observation = {agent_id: self._build_obs_for(agent_id) for agent_id in self._agent_ids}
            self.current_step = 0
            return observation, {}

        elif self.space_type == "continuous":
            self.price_history = {}
            for i, agent_id in enumerate(self._agent_ids):
                sub_seed = (int(seed) + 100 * i + 456) if seed is not None else None
                rng = np.random.default_rng(sub_seed) if sub_seed is not None else None
                random_actions = []
                for _ in range(self.k):
                    if rng is None:
                        a = self.action_space[agent_id].sample()[0]
                    else:
                        low = self.action_space[agent_id].low[0]
                        high = self.action_space[agent_id].high[0]
                        a = float(rng.uniform(low, high))
                    random_actions.append(a)

                self.price_history[agent_id] = random_actions
                self.action_history[agent_id] = random_actions

            observation = {agent_id: self._build_obs_for(agent_id) for agent_id in self._agent_ids}

            # ...已有代码生成 observation 之后
            self.current_step = 0  # 你原来就有；保证 t=0 可打印

            
            # self._debug_print_obs(observation, actions_dict=None)

            return observation, {}
