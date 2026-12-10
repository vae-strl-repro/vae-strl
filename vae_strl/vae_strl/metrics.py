from typing import Dict, List
import numpy as np


def compute_episode_summary(step_records: List[Dict[str, float]], burst_profile: str, core_perturbation: float) -> Dict[str, float]:
    p99_arr = np.array([r["p99_latency_ms"] * (1.0 + max(0.0, core_perturbation)) for r in step_records], dtype=np.float64)
    clat_arr = np.array([r["c_lat"] for r in step_records], dtype=np.float64)
    cnet_arr = np.array([r["c_net"] for r in step_records], dtype=np.float64)
    util_arr = np.array([r["gpu_utilization"] for r in step_records], dtype=np.float64)
    frag_arr = np.array([r["fragmentation"] for r in step_records], dtype=np.float64)
    rew_arr = np.array([r["reward"] for r in step_records], dtype=np.float64)

    return {
        "burst_profile": burst_profile,
        "core_perturbation": float(core_perturbation),
        "mean_p99_latency_ms": float(np.mean(p99_arr)),
        "peak_p99_latency_ms": float(np.max(p99_arr)),
        "arrival_sla_violation_rate": float(np.mean(clat_arr)),
        "peak_interval_violation_rate": float(np.max(clat_arr)),
        "network_violation_rate": float(np.mean(cnet_arr)),
        "mean_gpu_utilization": float(np.mean(util_arr)),
        "mean_fragmentation": float(np.mean(frag_arr)),
        "mean_reward": float(np.mean(rew_arr)),
    }


def aggregate_seed_runs(runs: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    if not runs:
        return {}
    numeric_keys = [
        k for k, v in runs[0].items()
        if isinstance(v, (int, float, np.number)) and not isinstance(v, bool)
    ]
    agg: Dict[str, Dict[str, float]] = {}
    for k in numeric_keys:
        vals = np.array([float(r[k]) for r in runs], dtype=np.float64)
        agg[k] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
        }
    return agg
