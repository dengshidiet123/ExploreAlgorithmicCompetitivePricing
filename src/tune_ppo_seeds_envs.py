# tune_ppo_search.py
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
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.policy.policy import PolicySpec
from ray.tune import CLIReporter

# ★ 使用你新的环境文件名/类名
from all_in_one_env_tuning import BertrandEnvironment_All

# from br_price_callback import PriceAndBRCallback
from br_price_callback_tuning import BROnlyCallback

# # ← 就放在这里（在 ray.init / make_base_cfg / Tuner 之前）
# PriceAndBRCallback.SUBDIR_NAME = ""                # 不建 artifacts 子目录
# PriceAndBRCallback.SAVE_UNDER_TRIAL_ROOT = True    # 保存到 trial 根目录（与 checkpoint 同级）

# ← 就放在这里（在 ray.init / make_base_cfg / Tuner 之前）
BROnlyCallback.SUBDIR_NAME = ""                # 不建 artifacts 子目录
BROnlyCallback.SAVE_UNDER_TRIAL_ROOT = True    # 保存到 trial 根目录（与 checkpoint 同级）



from ray.tune.stopper import CombinedStopper, TrialPlateauStopper, FunctionStopper

MIN_STEPS = 1_000
PATIENCE_ITERS = 5   # 连续 8 次迭代没有提升就停（你 evaluation_interval=1，所以等于 8 次 eval）
MAX_ENV_STEPS   = 50_000    # 兜底最大步数


def max_env_steps_stop(trial_id, result):
    steps = (result.get("num_env_steps_sampled")
             or result.get("env_steps_total")
             or 0)
    return steps >= MAX_ENV_STEPS


stopper = CombinedStopper(
    TrialPlateauStopper(
        metric="metric_eval_last5_mean",
        mode="max",
        std=0.0,                 # 严格“无提升”，可改成 1e-3 作容忍
        num_results=PATIENCE_ITERS,
        grace_period=MIN_STEPS,  # 先至少跑到这么多 env steps 才判停
    ),
    FunctionStopper(max_env_steps_stop),  # ← 兜底最大步数
    # 兜底最大步数（防止极端情况）
    # 注意：Ray 里 stop={} 也能配，但我们这里直接用 CombinedStopper 统一管理
)





# reporter = CLIReporter(
#     metric_columns=["metric_eval_last5_mean", "custom_metrics/br_ratio_mean", "training_iteration", "timesteps_total"],
#     parameter_columns=["env_tag", "seed", "lr", "train_batch_size", "sgd_minibatch_size", "num_sgd_iter", "entropy_coeff", "clip_param"],
#     max_report_frequency=30,
# )

reporter = CLIReporter(
    metric_columns=["metric_eval_last5_mean", "custom_metrics/br_ratio_mean", "training_iteration", "timesteps_total"],
    parameter_columns=["env_tag", "seed", "lr", "clip_param"],   # ← 精简仅展示被调参
    max_report_frequency=30,
)



def make_base_cfg(env_cfg):
    # callback_factory = create_callback("PPO", env_cfg)
    cfg = (
        PPOConfig()
        .framework("torch")
        .resources(num_gpus=0, num_cpus_per_worker=1)
        .rollouts(
            num_rollout_workers=0,             # 本地串行；有核可设 >0
            num_envs_per_worker=1,
            rollout_fragment_length=1000,      # 建议与 env_cfg["max_steps"] 对齐
            batch_mode="truncate_episodes",
            enable_connectors=False,
        )
        .environment(env="bertrand", env_config=env_cfg)
        .callbacks(BROnlyCallback)  # ← 用新的
        .training(
            gamma=0.95,
            lr=3e-4,                           # 会被搜索覆盖
            train_batch_size=1000,             # 会被覆盖（示例）
            sgd_minibatch_size=100,            # 会被覆盖（示例）
            num_sgd_iter=5,                    # 会被覆盖（示例）
            vf_loss_coeff=0.5,
            entropy_coeff=0.01,                # 会被覆盖（示例）
            lambda_=0.95,
            clip_param=0.2,                    # 会被覆盖（示例）
            vf_clip_param=10.0,
            grad_clip=0.5,
            model={"fcnet_hiddens": [256, 256], "fcnet_activation": "tanh"},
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
    # ray.init(ignore_reinit_error=True, include_dashboard=False, _temp_dir=os.environ["RAY_TMPDIR"])

    # # 本机启动一个 Ray 实例（不会去连集群）
    # local_tmp = os.path.join(STORAGE_BASE, "ray_tmp")
    # os.makedirs(local_tmp, exist_ok=True)

    # 本机启动 Ray：临时目录必须很短，避免 AF_UNIX 107 字节限制
    # short_tmp = "/tmp/rsd"   # 或者 f"/tmp/r{os.getuid()}"
    short_tmp = BASE_DIR 
    os.makedirs(short_tmp, exist_ok=True)


    ray.init(ignore_reinit_error=True, include_dashboard=False, _temp_dir=short_tmp)
    register_env("bertrand", lambda c: BertrandEnvironment_All(c))

    base = make_base_cfg(env_cfg).to_dict()

    # # —— 搜索空间（示例）——
    # param_space = base | {
    #     "lr": tune.loguniform(1e-4, 1e-3),
    #     "clip_param": tune.choice([0.2]),
    #     "entropy_coeff": tune.choice([0.0, 0.01]),
    #     "num_sgd_iter": tune.choice([5, 10]),
    #     "sgd_minibatch_size": tune.choice([128, 256]),
    #     "train_batch_size": tune.choice([2000, 3000]),
    #     # 评估环境：seed 偏移 + eval_mode=True
    #     "evaluation_config": {
    #         "explore": False,
    #         "env_config": env_cfg | {
    #             "seed": env_cfg["seed"] + 12345,
    #             "eval_mode": True,
    #         },
    #     },
    # }


    SEEDS = [11, 22, 33, 44, 55, 66, 77, 88, 99, 110]   # 5 个独立种子
    ENV_TAGS = ["simple", "edgeworth", "calvano"]  # 三种需求
    # ENV_TAGS = ["simple", "calvano"]  # 三种需求

    param_space = make_base_cfg(env_cfg).to_dict() | {
        # ① 统一的随机种子（算法 & 环境跟随它）
        "seed": tune.grid_search(SEEDS),

        # ② 固定/默认项
        "entropy_coeff": 0.01,
        "num_sgd_iter": 5,
        "sgd_minibatch_size": 100,
        "train_batch_size": 1000,

        # ③ 要调的 4 个超参
        "lr": tune.grid_search([1e-4, 2e-4, 5e-4, 1e-3]),
        "clip_param": tune.grid_search([0.1, 0.2, 0.3]),
        # "train_batch_size": tune.choice([1000, 2000, 4000]),
        # "num_sgd_iter": tune.choice([5, 10]),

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


    # # —— ASHA 早停 ——（用 env 步作轴）
    # scheduler = ASHAScheduler(
    #     max_t=total_steps,
    #     grace_period=2_000,
    #     reduction_factor=2,
    #     time_attr="num_env_steps_sampled",
    # )

    # 小网格可不开 ASHA；保留占位
    scheduler = None


    # trial 命名精简
    def _short_trial_name(trial):
        return f"{trial.trial_id}"

    # # —— 可选：PBT ——（如需在线变异）
    # if use_pbt:
    #     scheduler = PopulationBasedTraining(
    #         time_attr="num_env_steps_sampled",
    #         perturbation_interval=20_000,
    #         hyperparam_mutations={
    #             "lr": tune.loguniform(1e-4, 1e-3),
    #             "clip_param": tune.choice([0.1, 0.2, 0.3]),
    #             # "entropy_coeff": tune.choice([0.0, 0.005, 0.01, 0.02]),
    #             # "num_sgd_iter": tune.choice([5, 10, 15]),
    #             # "sgd_minibatch_size": tune.choice([128, 256, 512]),
    #             # "train_batch_size": tune.choice([2000, 3000, 4000]),
    #         },
    #     )



    # 用统一的 STORAGE_BASE（已经在顶部创建）
    storage_base = STORAGE_BASE

    tuner = Tuner(
        "PPO",
        param_space=param_space,
        run_config=air.RunConfig(
            name="ppo_single_learner_br_30k",
            storage_path=storage_base,
            # stop={"num_env_steps_sampled": total_steps},
            stop=stopper,                     # ← 用 stopper，而不是 {"num_env_steps_sampled": total_steps}
            verbose=0,
            checkpoint_config=air.CheckpointConfig(checkpoint_at_end=True, checkpoint_frequency=0),
            log_to_file=True,
            progress_reporter=reporter,
        ),
        tune_config=tune.TuneConfig(
            # metric="metric_br_ratio_mean",   # 或用 "custom_metrics/br_ratio_mean" 也可
            # mode="max",
            metric="metric_eval_last5_mean",  # ← 用稳定指标做调度/排序
            mode="max",            
            max_concurrent_trials=6,   # 机器 CPU 足够时就会并发
            scheduler=scheduler,                  # 网格很小就不需要 ASHA；要早停再换回 ASHA
            trial_name_creator=_short_trial_name,
            trial_dirname_creator=_short_trial_name,
        ),
    )

    results = tuner.fit()




    # —— 采分 —— #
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
        # rows.append({
        #     "env_tag": cfg.get("env_tag"),
        #     "seed": cfg.get("seed"),
        #     "lr": cfg.get("lr"),
        #     "clip_param": cfg.get("clip_param"),
        #     "train_batch_size": cfg.get("train_batch_size"),
        #     "num_sgd_iter": cfg.get("num_sgd_iter"),
        #     "sgd_minibatch_size": cfg.get("sgd_minibatch_size"),
        #     "entropy_coeff": cfg.get("entropy_coeff"),
        #     "score": sc,
        # })

        rows.append({
            "env_tag": cfg.get("env_tag"),
            "seed": cfg.get("seed"),
            "lr": cfg.get("lr"),
            "clip_param": cfg.get("clip_param"),
            "score": sc,
        })


    exp_dir = STORAGE_BASE
    raw_df = pd.DataFrame(rows)
    raw_df.to_csv(os.path.join(exp_dir, "all_trials_raw.csv"), index=False)

    # 先对 seed 聚合（每个超参×env 的均值）
    keys_full = ["env_tag", "lr", "clip_param"]
    per_env = (raw_df
        .groupby(keys_full, dropna=False)["score"]
        .agg(env_mean="mean", env_std="std", env_n="count")
        .reset_index())

    # 再跨 env 聚合（去掉 env_tag，只按超参组合）
    keys_hparams = ["lr", "clip_param"]
    pivot = per_env.pivot_table(index=keys_hparams, columns="env_tag", values="env_mean")
    pivot = pivot.rename_axis(None, axis=1).reset_index()

    # 计算鲁棒指标
    for col in ENV_TAGS:
        if col not in pivot.columns:
            pivot[col] = np.nan
    pivot["mean_over_envs"]  = pivot[ENV_TAGS].mean(axis=1, skipna=True)
    pivot["worst_over_envs"] = pivot[ENV_TAGS].min(axis=1, skipna=True)
    pivot["missing_envs"]    = pivot[ENV_TAGS].isna().sum(axis=1)

    agg_csv = os.path.join(exp_dir, "hparam_groups_agg_across_envs.csv")
    pivot.sort_values(["mean_over_envs", "worst_over_envs"], ascending=False).to_csv(agg_csv, index=False)

    top = pivot.sort_values(["mean_over_envs", "worst_over_envs"], ascending=False).head(5)
    print("\n[AGG] Top by mean_over_envs (with per-env means):")
    for _, r in top.iterrows():
        def _fmt(x):
            try: return f"{x:.4f}"
            except: return "nan"
        print(f"  mean={_fmt(r['mean_over_envs'])} worst={_fmt(r['worst_over_envs'])}  "
              f"simple={_fmt(r.get('simple'))} edgeworth={_fmt(r.get('edgeworth'))} calvano={_fmt(r.get('calvano'))}  "
              f"lr={r['lr']} clip={r['clip_param']}")

    print(f"\n[INFO] Saved grouped CSV: {agg_csv}")

    ray.shutdown()

    # # 先对 seed 聚合（每个超参×env 的均值）
    # keys_full = ["env_tag","lr","clip_param","train_batch_size","num_sgd_iter","sgd_minibatch_size","entropy_coeff"]
    # per_env = (raw_df
    #         .groupby(keys_full, dropna=False)["score"]
    #         .agg(env_mean="mean", env_std="std", env_n="count")
    #         .reset_index())

    # # 再跨 env 聚合（去掉 env_tag，只按超参组合）
    # keys_hparams = ["lr","clip_param","train_batch_size","num_sgd_iter","sgd_minibatch_size","entropy_coeff"]

    # # 每种 env 的均值做 pivot，便于同时看三列
    # pivot = per_env.pivot_table(index=keys_hparams, columns="env_tag", values="env_mean")
    # pivot = pivot.rename_axis(None, axis=1).reset_index()  # 列索引扁平化

    # # 计算鲁棒指标
    # for col in ENV_TAGS:
    #     if col not in pivot.columns:
    #         pivot[col] = np.nan

    # pivot["mean_over_envs"]  = pivot[ENV_TAGS].mean(axis=1, skipna=True)
    # pivot["worst_over_envs"] = pivot[ENV_TAGS].min(axis=1, skipna=True)
    # pivot["missing_envs"]    = pivot[ENV_TAGS].isna().sum(axis=1)

    # # 按鲁棒目标排序（先看 mean，再看 worst 作为参考）
    # agg_csv = os.path.join(exp_dir, "hparam_groups_agg_across_envs.csv")
    # pivot.sort_values(["mean_over_envs","worst_over_envs"], ascending=False).to_csv(agg_csv, index=False)

    # # 打印前几名
    # top = pivot.sort_values(["mean_over_envs","worst_over_envs"], ascending=False).head(5)
    # print("\n[AGG] Top by mean_over_envs (with per-env means):")
    # for _, r in top.iterrows():
    #     print(f"  mean={r['mean_over_envs']:.4f} worst={r['worst_over_envs']:.4f}  "
    #         f"simple={r['simple']:.4f} edgeworth={r['edgeworth']:.4f} calvano={r['calvano']:.4f}  "
    #         f"lr={r['lr']} clip={r['clip_param']} batch={int(r['train_batch_size'])} iters={int(r['num_sgd_iter'])}")

    # print(f"\n[INFO] Saved grouped CSV: {agg_csv}")


    # ray.shutdown()







if __name__ == "__main__":
    # ====== 与新环境对齐的配置（示例）======
    env_cfg = {
        "environment_type": "calvano",     # 或 simple/edgeworth/linear
        "k": 1,
        "m": 15,                           # TQL 友好；PPO/DQN 可换 31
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
