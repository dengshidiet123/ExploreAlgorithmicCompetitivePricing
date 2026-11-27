import os, csv, logging, argparse
import random, numpy as np, torch, ray
from typing import Dict, Any, Tuple



# ========= 设全局随机种子 =========
def set_global_seeds(seed: int):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ========= Ray init =========
def safe_ray_init():
    try:
        ray.shutdown()
    except Exception:
        pass
    os.environ.setdefault("RAY_DISABLE_DASHBOARD", "1")
    os.environ.setdefault("RAY_memory_monitor_refresh_ms", "0")
    os.environ.setdefault("AWS_EC2_METADATA_DISABLED", "true")
    use_gpu = torch.cuda.is_available()
    return ray.init(
        ignore_reinit_error=True,
        include_dashboard=False,
        local_mode=False,
        num_cpus=1,
        num_gpus=(1 if use_gpu else 0),
        _system_config={"worker_register_timeout_seconds": 60}
    )


# ========= 工具 =========
def _decode_obs_indices(obs: np.ndarray, m: int, k: int) -> Tuple[int, ...]:
    arr = np.asarray(obs).reshape(-1)
    if arr.size == 2 * k:
        return tuple(int(x) for x in arr)
    elif arr.size == 2 * k * m:
        idxs = []
        for i in range(2 * k):
            block = arr[i * m : (i + 1) * m]
            idxs.append(int(np.argmax(block)))
        return tuple(idxs)
    else:
        raise ValueError(f"Unexpected obs length={arr.size}, expected 2k={2*k} or 2km={2*k*m}.")