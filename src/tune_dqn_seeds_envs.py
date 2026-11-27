# tune_dqn_search.py
# 顶部，必须在 import ray 之前
import os, sys
import pandas as pd, numpy as np

if len(sys.argv) > 1:
    RUN_NAME = sys.argv[1]
else:
    RUN_NAME = "default_run"

BASE_DIR = os.path.abspath("ray_tmp")
STORAGE_BASE = os.path.join(BASE_DIR, "logs", RUN_NAME, "ray")
os.makedirs(STORAGE_BASE, exist_ok=True)

import csv, json, time, getpass
from statistics import mean
import ray
from ray import tune, air
from ray.tune import Tuner
from ray.tune.schedulers import ASHAScheduler, PopulationBasedTraining
from ray.tune import register_env
from ray.tune import CLIReporter
from ray.tune.stopper import CombinedStopper, TrialPlateauStopper, FunctionStopper

from ray.rllib.policy.policy import PolicySpec
from ray.rllib.algorithms.dqn import DQNConfig   # ← 改为 DQN
# ★ 使用你新的环境文件名/类名
from all_in_one_env_tuning import BertrandEnvironment_All
# 回调（只保留 BR 指标落盘）
from br_price_callback_tuning import BROnlyCallback

# 回调配置
BROnlyCallback.SUBDIR_NAME = ""                # 不建 artifacts 子目录
BROnlyCallback.SAVE_UNDER_TRIAL_ROOT = True    # 保存到 trial 根目录（与 checkpoint 同级）

# ====== 早停配置 ======
MIN_STEPS = 1_000
PATIENCE_ITERS = 5
MAX_ENV_STEPS = 50_000

def max_env_steps_stop(trial_id, result):
    steps = (result.get("num_env_steps_sampled")
             or result.get("env_steps_total")
             or 0)
    return steps >= MAX_ENV_STEPS

stopper = CombinedStopper(
    TrialPlateauStopper(
        metric="metric_eval_last5_mean",
        mode="max",
        std=0.0,
        num_results=PATIENCE_ITERS,
        grace_period=MIN_STEPS,
    ),
    FunctionStopper(max_env_steps_stop),
)

# # ====== Reporter（参数列改为 DQN 关键项）======
# reporter = CLIReporter(
#     metric_columns=["metric_eval_last5_mean", "custom_metrics/br_ratio_mean", "training_iteration", "timesteps_total"],
#     parameter_columns=[
#         "env_tag", "seed", "lr", "train_batch_size",
#         "target_network_update_freq", "epsilon_timesteps"
#     ],
#     max_report_frequency=30,
# )


# ====== Reporter（仅展示被调的关键项）======
reporter = CLIReporter(
    metric_columns=["metric_eval_last5_mean", "custom_metrics/br_ratio_mean", "training_iteration", "timesteps_total"],
    parameter_columns=[
        "env_tag", "seed", "lr", "replay_buffer_config/capacity", "target_network_update_freq"
    ],
    max_report_frequency=30,
)


# ====== 基础 DQN 配置 ======
def make_base_cfg(env_cfg):
    cfg = (
        DQNConfig()
        .framework("torch")
        .resources(num_gpus=0, num_cpus_per_worker=1)
        .rollouts(
            num_rollout_workers=0,             # 本地串行；有核可设 >0
            num_envs_per_worker=1,
            rollout_fragment_length=100,       # DQN 建议短片段
            batch_mode="truncate_episodes",
            enable_connectors=False,
        )
        .environment(env="bertrand", env_config=env_cfg)
        .callbacks(BROnlyCallback)
        .training(
            gamma=0.95,
            lr=1e-3,                           # 会被搜索覆盖
            train_batch_size=256,              # minibatch size M (fixed)
            target_network_update_freq=1000,   # 会被搜索覆盖
            num_steps_sampled_before_learning_starts=5000,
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
                "epsilon_timesteps": 50_000,   # 会被搜索覆盖/按环境调整
            },
        )
        .reporting(
            min_sample_timesteps_per_iteration=1000,
            keep_per_episode_custom_metrics=True,
        )
        .evaluation(
            evaluation_interval=1,
            evaluation_num_workers=0,
            evaluation_duration=1,
            evaluation_config={
                "explore": False,
                "env_config": None,            # 下面 run_tune 里填 eval 的 env_config
            },
        )
        # ============== 关键：只训练 learner ==============
        .multi_agent(
            policies={
                "scripted": PolicySpec(),      # env 会覆盖 agent0 的动作，策略占位即可
                "learner":  PolicySpec(),
            },
            policy_mapping_fn=lambda aid, *a, **k: "scripted" if aid == "agent0" else "learner",
            policies_to_train=["learner"],     # ★ 只训练 learner
        )
        .update_from_dict({"log_level": "ERROR", "_enable_new_api_stack": False})
    )
    return cfg

def run_tune(env_cfg, total_steps=100_000, use_pbt=False):
    # 本机启动 Ray：临时目录必须很短，避免 AF_UNIX 107 字节限制
    short_tmp = BASE_DIR #"/tmp/rsd" 
    os.makedirs(short_tmp, exist_ok=True)

    ray.init(ignore_reinit_error=True, include_dashboard=False, _temp_dir=short_tmp)
    register_env("bertrand", lambda c: BertrandEnvironment_All(c))

    base = make_base_cfg(env_cfg).to_dict()

    SEEDS = [11, 22, 33, 44, 55, 66, 77, 88, 99, 110]
    ENV_TAGS = ["simple", "edgeworth", "calvano"]

    # ====== DQN 搜索空间（用 DQN 关键稳定超参）======
    param_space = make_base_cfg(env_cfg).to_dict() | {
        # ① 统一随机种子
        "seed": tune.grid_search(SEEDS),

        # ② 要调的 4 个超参
        "lr": tune.grid_search([5e-5, 1e-4, 5e-4, 1e-3]),
        "replay_buffer_config": {
            "type": "MultiAgentReplayBuffer",
            "capacity": tune.grid_search([5_000, 10_000, 20_000, 50_000]),
            "replay_sequence_length": 1,
            "worker_side_prioritization": False,
        },
        "target_network_update_freq": tune.grid_search([500, 1_000, 2_000, 5_000]),

        # 新增：环境类型作为一个维度
        "env_tag": tune.grid_search(ENV_TAGS),

        # 训练/评估环境绑定 env_tag 与 seed；评估 seed 用 +12345
        "env_config": tune.sample_from(
            lambda spec: env_cfg | {
                "environment_type": spec.config["env_tag"],
                "seed": int(spec.config["seed"]),
            }
        ),
        "evaluation_config": {
            "explore": False,
            "env_config": tune.sample_from(
                lambda spec: env_cfg | {
                    "environment_type": spec.config["env_tag"],
                    "seed": int(spec.config["seed"]) + 12345,
                    "eval_mode": True,
                }
            ),
        },
    }

    # # —— ASHA 早停（可选）。网格不大时也可设为 None —— 
    # scheduler = ASHAScheduler(
    #     max_t=total_steps,
    #     grace_period=2_000,
    #     reduction_factor=2,
    #     time_attr="num_env_steps_sampled",
    # )

    # 小网格可不开 ASHA；保留占位（如需可改为 scheduler=ASHAScheduler(...))
    scheduler = None


    def _short_trial_name(trial):
        return f"{trial.trial_id}"

    storage_base = STORAGE_BASE

    tuner = Tuner(
        "DQN",  # ← 算法名改为 DQN
        param_space=param_space,
        run_config=air.RunConfig(
            name="dqn_single_learner_br_30k",
            storage_path=storage_base,
            stop=stopper,
            verbose=0,
            checkpoint_config=air.CheckpointConfig(checkpoint_at_end=True, checkpoint_frequency=0),
            log_to_file=True,
            progress_reporter=reporter,
        ),
        tune_config=tune.TuneConfig(
            metric="metric_eval_last5_mean",
            mode="max",
            max_concurrent_trials=6,
            scheduler=scheduler,  # 网格较小可不开 ASHA；需要早停可替换为 `scheduler=scheduler`
            trial_name_creator=_short_trial_name,
            trial_dirname_creator=_short_trial_name,
        ),
    )

    results = tuner.fit()

    # —— 采分（沿用你的逻辑）——
    def trial_score(t):
        df = t.metrics_dataframe
        if "metric_eval_last5_mean" in df:
            col = df["metric_eval_last5_mean"].dropna()
            if len(col): return float(col.iloc[-1])
        key = "evaluation/custom_metrics/br_ratio_mean"
        if key in df:
            col = df[key].dropna()
            if len(col): return float(col.tail(5).mean())
        return None

    rows = []
    for t in results:
        sc = trial_score(t)
        if sc is None:
            continue
        cfg = t.config or {}

        rows.append({
            "env_tag": cfg.get("env_tag"),
            "seed": cfg.get("seed"),
            "lr": cfg.get("lr"),
            "buffer_capacity": (cfg.get("replay_buffer_config") or {}).get("capacity"),
            "target_network_update_freq": cfg.get("target_network_update_freq"),
            "score": sc,
        })

        # rows.append({
        #     "env_tag": cfg.get("env_tag"),
        #     "seed": cfg.get("seed"),
        #     "lr": cfg.get("lr"),
        #     "train_batch_size": cfg.get("train_batch_size"),
        #     "target_network_update_freq": cfg.get("target_network_update_freq"),
        #     "epsilon_timesteps": (cfg.get("exploration_config") or {}).get("epsilon_timesteps"),
        #     "score": sc,
        # })


    exp_dir = STORAGE_BASE
    raw_df = pd.DataFrame(rows)
    raw_df.to_csv(os.path.join(exp_dir, "dqn_all_trials_raw.csv"), index=False)

    # 先对 seed 聚合（每个超参×env 的均值）
    keys_full = ["env_tag", "lr", "buffer_capacity", "target_network_update_freq"]
    per_env = (raw_df
        .groupby(keys_full, dropna=False)["score"]
        .agg(env_mean="mean", env_std="std", env_n="count")
        .reset_index())

    # 再跨 env 聚合（去掉 env_tag，只按超参组合）
    keys_hparams = ["lr", "buffer_capacity", "target_network_update_freq"]
    pivot = per_env.pivot_table(index=keys_hparams, columns="env_tag", values="env_mean")
    pivot = pivot.rename_axis(None, axis=1).reset_index()

    # 计算鲁棒指标
    for col in ENV_TAGS:
        if col not in pivot.columns:
            pivot[col] = np.nan
    pivot["mean_over_envs"]  = pivot[ENV_TAGS].mean(axis=1, skipna=True)
    pivot["worst_over_envs"] = pivot[ENV_TAGS].min(axis=1, skipna=True)
    pivot["missing_envs"]    = pivot[ENV_TAGS].isna().sum(axis=1)

    agg_csv = os.path.join(exp_dir, "dqn_hparam_groups_agg_across_envs.csv")
    pivot.sort_values(["mean_over_envs","worst_over_envs"], ascending=False).to_csv(agg_csv, index=False)

    top = pivot.sort_values(["mean_over_envs","worst_over_envs"], ascending=False).head(5)
    print("\n[AGG][DQN] Top by mean_over_envs (with per-env means):")
    for _, r in top.iterrows():
        def _fmt(x):
            try: return f"{x:.4f}"
            except: return "nan"
        print(f"  mean={_fmt(r['mean_over_envs'])} worst={_fmt(r['worst_over_envs'])}  "
              f"simple={_fmt(r.get('simple'))} edgeworth={_fmt(r.get('edgeworth'))} calvano={_fmt(r.get('calvano'))}  "
              f"lr={r['lr']} buffer={int(r['buffer_capacity'])} tgt_upd={int(r['target_network_update_freq'])}")

    print(f"\n[INFO] Saved grouped CSV: {agg_csv}")

    ray.shutdown()

    # exp_dir = STORAGE_BASE
    # raw_df = pd.DataFrame(rows)
    # raw_df.to_csv(os.path.join(exp_dir, "dqn_all_trials_raw.csv"), index=False)

    # # 先对 seed 聚合（每个超参×env 的均值）
    # keys_full = ["env_tag","lr","train_batch_size","target_network_update_freq","epsilon_timesteps"]
    # per_env = (raw_df
    #         .groupby(keys_full, dropna=False)["score"]
    #         .agg(env_mean="mean", env_std="std", env_n="count")
    #         .reset_index())

    # # 再跨 env 聚合（去掉 env_tag，只按超参组合）
    # keys_hparams = ["lr","train_batch_size","target_network_update_freq","epsilon_timesteps"]

    # # 每种 env 的均值做 pivot
    # pivot = per_env.pivot_table(index=keys_hparams, columns="env_tag", values="env_mean")
    # pivot = pivot.rename_axis(None, axis=1).reset_index()

    # # 计算鲁棒指标
    # for col in ENV_TAGS:
    #     if col not in pivot.columns:
    #         pivot[col] = np.nan

    # pivot["mean_over_envs"]  = pivot[ENV_TAGS].mean(axis=1, skipna=True)
    # pivot["worst_over_envs"] = pivot[ENV_TAGS].min(axis=1, skipna=True)
    # pivot["missing_envs"]    = pivot[ENV_TAGS].isna().sum(axis=1)

    # # 按鲁棒目标排序
    # agg_csv = os.path.join(exp_dir, "dqn_hparam_groups_agg_across_envs.csv")
    # pivot.sort_values(["mean_over_envs","worst_over_envs"], ascending=False).to_csv(agg_csv, index=False)

    # # 打印前几名
    # top = pivot.sort_values(["mean_over_envs","worst_over_envs"], ascending=False).head(5)
    # print("\n[AGG][DQN] Top by mean_over_envs (with per-env means):")
    # for _, r in top.iterrows():
    #     def _fmt(x):
    #         try: return f"{x:.4f}"
    #         except: return "nan"
    #     # edgeworth/ calvano 列可能为空，统一格式化
    #     print(f"  mean={_fmt(r['mean_over_envs'])} worst={_fmt(r['worst_over_envs'])}  "
    #           f"simple={_fmt(r.get('simple'))} edgeworth={_fmt(r.get('edgeworth'))} calvano={_fmt(r.get('calvano'))}  "
    #           f"lr={r['lr']} batch={int(r['train_batch_size'])} "
    #           f"tgt_upd={int(r['target_network_update_freq'])} eps_ts={int(r['epsilon_timesteps'])}")

    # print(f"\n[INFO] Saved grouped CSV: {agg_csv}")

    # ray.shutdown()

if __name__ == "__main__":
    # ====== 与新环境对齐的配置（示例）======
    env_cfg = {
        "environment_type": "calvano",     # 或 simple/edgeworth/linear
        "k": 1,
        "m": 15,
        "xi": 0.1,
        "max_steps": 1000,                 # 每个 episode 步数
        "seed": 1,

        # 单学习者设定
        "role_map": {"agent0": "scripted", "agent1": "learner"},

        # 对手在 {nash, middle, monopoly} 内按比例轮换（每个 episode 重新按 ratio*max_steps 划段）
        "opponent_type": "cycle_nmm_ratio",
        "cycle_ratios": [0.333, 0.333, 0.334],  # 也可写成 [1/3,1/3,1/3]

        # 评估与 BR 相关
        "enforce_nonnegative": True,       # simple/edgeworth 防负价
        "br_delta_frac": 0.01,             # δ-最优集合（1%）
        "br_tolerance_bins": 1,            # BR命中±1 bin 容差
        "eval_mode": False,                # 训练期 False；评估期 True（上面 evaluation_config 会覆盖）
    }

    run_tune(env_cfg, total_steps=MAX_ENV_STEPS, use_pbt=False)
