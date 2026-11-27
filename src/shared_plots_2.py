# shared_plots.py
import os, numpy as np, pandas as pd, matplotlib.pyplot as plt
from typing import Dict, List, Optional, Tuple

PALETTE = ['#1f77b4','#ff7f0e','#2ca02c','#9467bd','#d62728','#8c564b','#e377c2','#7f7f7f','#bcbd22','#17becf']

def rolling_mean(x: List[float], w: int) -> np.ndarray:
    if not x: 
        return np.array([])
    return pd.Series(x, dtype=float).rolling(window=w, min_periods=1).mean().values

def last_k_mean(x: List[float], k: int) -> float:
    if not x: return float("nan")
    arr = x[-k:] if (k and len(x) > k) else x
    return float(np.mean(arr))

def save_csv(path: str, arr: List[float]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # Keep enough precision for later cross-seed aggregation.
    np.savetxt(path, np.asarray(arr, dtype=np.float64), fmt="%.10g", delimiter=",")

def non_overlapping_means(x: List[float], block_size: int) -> np.ndarray:
    """Return means of complete, non-overlapping blocks.

    With block_size=1000, output row k represents timesteps
    [1000*k, 1000*(k+1)).  An incomplete final block is deliberately omitted
    so that epochs from different seeds have the same statistical meaning.
    """
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    arr = np.asarray(x, dtype=np.float64)
    n_blocks = arr.size // block_size
    if n_blocks == 0:
        return np.array([], dtype=np.float64)
    return arr[:n_blocks * block_size].reshape(n_blocks, block_size).mean(axis=1)

def save_fig_close(fig, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)

def color_for(aid: str) -> str:
    try:
        return PALETTE[int(aid[-1]) % len(PALETTE)]
    except Exception:
        return PALETTE[0]

# ---------- 引用线（参考线） ----------
def refs_from_hist(hist: Dict) -> Dict[str, Optional[float]]:
    def _last(name): 
        arr = hist.get(name, [])
        return float(arr[-1]) if arr else None
    return dict(
        nash_price=_last("ref_nash_price"),
        monopoly_price=_last("ref_monopoly_price"),
        nash_profit=_last("ref_nash_profit"),
        monopoly_profit=_last("ref_monopoly_profit"),
        low_p=_last("ref_low_p"),
        high_p=_last("ref_high_p"),
        low_r=_last("ref_low_r"),
        high_r=_last("ref_high_r"),
    )

# ---------- 把 hist_stats 的“本迭代增量”并入累积缓冲 ----------
def append_hist_incremental(
    hist: Dict,
    actions_all: Dict[str, List[float]],
    rewards_all: Dict[str, List[float]],
    consumed: Dict[str, int]
) -> None:
    for key, arr in hist.items():
        prev = consumed.get(key, 0)
        if prev < len(arr):
            new = arr[prev:]
            if key.endswith("_prices_ep"):
                aid = key.replace("_prices_ep", "")
                actions_all.setdefault(aid, []).extend(map(float, new))
            elif key.endswith("_rewards_ep"):
                aid = key.replace("_rewards_ep", "")
                rewards_all.setdefault(aid, []).extend(map(float, new))
            consumed[key] = len(arr)

# ---------- 直接并入（不用增量表），用于“最终统一评估” ----------
def append_hist_concat(
    hist: Dict,
    actions_all: Dict[str, List[float]],
    rewards_all: Dict[str, List[float]],
) -> None:
    for k in list(hist.keys()):
        if k.endswith("_prices_ep"):
            aid = k.replace("_prices_ep", "")
            actions_all.setdefault(aid, []).extend(map(float, hist.get(k, [])))
        elif k.endswith("_rewards_ep"):
            aid = k.replace("_rewards_ep", "")
            rewards_all.setdefault(aid, []).extend(map(float, hist.get(k, [])))




def export_all(
    plot_dir: str,
    algo_name: str,
    actions_all: Dict[str, List[float]],
    rewards_all: Dict[str, List[float]],
    refs: Dict[str, Optional[float]],
    win_ma: int = 100,
    take_final: int = 100,
    take_mean_last: int = 1000,
    disp_window: Optional[int] = None,
    disp_eps: float = 1e-6,
    epoch_size: int = 1000,
    final_ts: int = 10_000,
) -> None:
    os.makedirs(plot_dir, exist_ok=True)

    agents = sorted(set(list(actions_all.keys()) + list(rewards_all.keys())))
    nash_p   = refs.get("nash_price")
    mono_p   = refs.get("monopoly_price")
    nash_pi  = refs.get("nash_profit")
    mono_pi  = refs.get("monopoly_profit")
    low_p    = refs.get("low_p")
    high_p   = refs.get("high_p")
    low_r    = refs.get("low_r", 0.0)
    high_r   = refs.get("high_r")

    # ---------- 工具：y 轴范围 ----------
    def ylim(data_dict, fallback=(0.0, 1.0)):
        if not any(len(v) > 0 for v in data_dict.values()):
            return fallback
        vals = np.concatenate(
            [np.asarray(v, dtype=float) for v in data_dict.values() if len(v) > 0],
            axis=0,
        )
        lo, hi = float(np.min(vals)), float(np.max(vals))
        pad = max((hi - lo) * 0.1, 1e-8)
        return [lo - pad, hi + pad]

    if low_p is not None and high_p is not None:
        pad_p = max((high_p - low_p) * 0.1, 1e-8)
        p_ylim = [low_p - pad_p, high_p + pad_p]
    else:
        p_ylim = ylim(actions_all, (0.0, 1.0))

    if high_r is not None:
        pad_r = max((high_r - low_r) * 0.1, 1e-8)
        r_ylim = [low_r - pad_r, high_r + pad_r]
    else:
        r_ylim = ylim(rewards_all, (0.0, 1.0))

    # ---------- Actions (MA) ----------
    fig, ax = plt.subplots(figsize=(10, 6)); drew = False
    for aid in agents:
        series = actions_all.get(aid, [])
        if series:
            ax.plot(rolling_mean(series, win_ma), label=aid, color=color_for(aid)); drew = True
    if nash_p is not None:
        ax.axhline(nash_p, ls="--", lw=2.5, label="Nash Price"); drew = True
    if mono_p is not None:
        ax.axhline(mono_p, ls="-.", lw=2.5, label="Monopoly Price"); drew = True
    ax.set_ylim(p_ylim)
    ax.set_xlabel("Timesteps (cumulative)")
    ax.set_ylabel(f"Price (MA{win_ma})")
    if drew:
        ax.legend()
    save_fig_close(fig, os.path.join(plot_dir, f"{algo_name}_actions_ma{win_ma}.png"))

    # ---------- Collusion Metric ----------
    fig, ax = plt.subplots(figsize=(10, 6)); drew = False
    denom = (mono_pi - nash_pi) if (mono_pi is not None and nash_pi is not None) else None
    for aid in agents:
        rws = rewards_all.get(aid, [])
        if not rws:
            continue
        if denom and denom != 0:
            metr = [(r - nash_pi) / denom for r in rws]
        else:
            metr = [np.nan] * len(rws)
        ax.plot(rolling_mean(metr, win_ma), label=f"{aid} Metric", color=color_for(aid)); drew = True
        last_mean = last_k_mean(metr, take_mean_last)
        ax.axhline(
            last_mean,
            ls="-.",
            lw=2.5,
            label=f"{aid} Last{min(take_mean_last, len(metr))} Mean: {last_mean:.2f}",
        ); drew = True
    ax.set_xlabel("Timesteps (cumulative)")
    ax.set_ylabel("Metric Value")
    if drew:
        ax.legend()
    save_fig_close(fig, os.path.join(plot_dir, f"{algo_name}_metrics_ma{win_ma}.png"))
    # ---------- CSV exports ----------
    # Per-agent files make it straightforward to align the same epoch across
    # independent seeds.  Epoch files contain one scalar per complete epoch;
    # final files retain timestep-level observations.
    for aid in agents:
        acts = actions_all.get(aid, [])
        rews = rewards_all.get(aid, [])

        save_csv(
            os.path.join(plot_dir, f"{algo_name}_price_epoch_mean_{aid}.csv"),
            non_overlapping_means(acts, epoch_size),
        )
        save_csv(
            os.path.join(plot_dir, f"{algo_name}_rewards_epoch_mean_{aid}.csv"),
            non_overlapping_means(rews, epoch_size),
        )
        save_csv(
            os.path.join(plot_dir, f"{algo_name}_price_last_{final_ts}ts_{aid}.csv"),
            acts[-final_ts:],
        )
        save_csv(
            os.path.join(plot_dir, f"{algo_name}_rewards_last_{final_ts}ts_{aid}.csv"),
            rews[-final_ts:],
        )


    # ========== 额外：若存在 agent0 和 agent1，则计算 Dispersion ==========
    if "agent0" in actions_all and "agent1" in actions_all:
        a0 = np.asarray(actions_all.get("agent0", []), dtype=float)
        a1 = np.asarray(actions_all.get("agent1", []), dtype=float)
        n = min(a0.size, a1.size)
        if n > 0:
            win = disp_window if (disp_window is not None and disp_window > 0) else n
            win = min(win, n)

            a0_tail = a0[-win:]
            a1_tail = a1[-win:]

            diff = np.abs(a0_tail - a1_tail)
            meanp = 0.5 * (a0_tail + a1_tail)
            sigma = diff / np.sqrt(2.0)
            cv = sigma / (meanp + float(disp_eps))

            mask_d = np.isfinite(diff)
            mask_c = np.isfinite(cv)
            diff = diff[mask_d]
            cv = cv[mask_c]
            L = min(diff.size, cv.size)

            if L > 0:
                diff = diff[:L]
                cv = cv[:L]

                # summary csv
                csv_path = os.path.join(plot_dir, f"{algo_name}_dispersion_summary.csv")
                with open(csv_path, "w", newline="") as f:
                    f.write("window_len,D_mean,CV_mean\n")
                    f.write(f"{L},{float(np.mean(diff))},{float(np.mean(cv))}\n")


def plot_phase_dynamics(
    output_path: str,
    training_rows: List[Dict],
    diagnostic_rows: List[Dict],
    test_episode_rows: List[Dict],
    refs: Dict[str, Optional[float]],
    test_summary: Optional[Dict] = None,
) -> None:
    """Write one compact visual comparing training, diagnostic, and test.

    This function intentionally creates only one image.  Inputs are already
    episode/checkpoint-level summaries; no timestep CSV or auxiliary plot is
    produced.
    """
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(16, 8), squeeze=False)
    phases = [
        ("Training (exploratory)", training_rows, "training_steps", "Train steps"),
        ("Diagnostic (deterministic)", diagnostic_rows, "training_steps", "Train steps"),
        ("Final test (frozen)", test_episode_rows, "test_episode", "Test episode"),
    ]

    def draw(ax, rows, x_key, y0, y1, ylabel, ref0, ref1):
        if rows:
            x = [row.get(x_key, i + 1) for i, row in enumerate(rows)]
            ax.plot(x, [row.get(y0, np.nan) for row in rows], marker="o",
                    ms=3, label="agent0", color=color_for("agent0"))
            ax.plot(x, [row.get(y1, np.nan) for row in rows], marker="o",
                    ms=3, label="agent1", color=color_for("agent1"))
        if ref0 is not None:
            ax.axhline(ref0, color="tab:red", ls="--", lw=1.5, label="Nash")
        if ref1 is not None:
            ax.axhline(ref1, color="black", ls="-.", lw=1.5, label="Monopoly")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)

    for col, (title, rows, x_key, xlabel) in enumerate(phases):
        draw(
            axes[0, col], rows, x_key,
            "mean_price_agent0", "mean_price_agent1", "Mean price",
            refs.get("nash_price"), refs.get("monopoly_price"),
        )
        draw(
            axes[1, col], rows, x_key,
            "mean_profit_agent0", "mean_profit_agent1", "Mean profit",
            refs.get("nash_profit"), refs.get("monopoly_profit"),
        )
        axes[0, col].set_title(title)
        axes[1, col].set_xlabel(xlabel)

    axes[0, 0].legend(fontsize=8)
    if test_summary:
        note = (
            f"Test metrics\n"
            f"Collusion: a0={test_summary.get('collusion_agent0', np.nan):.3f}, "
            f"a1={test_summary.get('collusion_agent1', np.nan):.3f}\n"
            f"RPDI: a0={test_summary.get('rpdi_agent0', np.nan):.3f}, "
            f"a1={test_summary.get('rpdi_agent1', np.nan):.3f}\n"
            f"Dispersion CV={test_summary.get('dispersion_cv', np.nan):.3f}"
        )
        axes[1, 2].text(
            0.02, 0.98, note, transform=axes[1, 2].transAxes,
            va="top", ha="left", fontsize=9,
            bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8},
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

