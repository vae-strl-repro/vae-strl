from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np


@dataclass
class BurstSpec:
    profile: str = "ramp"
    base_qps: float = 1000.0
    peak_qps: float = 8000.0
    ramp_steps: int = 10
    hold_steps: int = 20
    seed: int = 0

    def qps_at_step(self, step_idx: int) -> float:
        if self.profile == "ramp":
            if step_idx < self.ramp_steps:
                frac = (step_idx + 1) / max(1, self.ramp_steps)
                return self.base_qps + frac * (self.peak_qps - self.base_qps)
            return self.peak_qps
        elif self.profile == "step":
            return self.peak_qps if step_idx >= max(1, self.ramp_steps // 2) else self.base_qps
        elif self.profile == "double_peak":
            half = max(1, self.ramp_steps + self.hold_steps)
            if step_idx < half:
                return self.base_qps + 0.75 * (self.peak_qps - self.base_qps) * np.sin(np.pi * (step_idx + 1) / half)
            return self.base_qps + 0.875 * (self.peak_qps - self.base_qps) * np.sin(np.pi * (step_idx - half + 1) / half)
        elif self.profile == "sustained":
            return 6000.0
        return self.base_qps


class SpatioTemporalClusterEnv:
    """Episodic spatio-temporal CMDP environment for heterogeneous GPU cluster orchestration."""

    def __init__(
        self,
        num_nodes: int = 500,
        state_dim: int = 12500,
        history_window: int = 10,
        step_interval_sec: float = 30.0,
        episode_length: int = 60,
        latency_target_ms: float = 100.0,
        d_lat: float = 0.01,
        d_net: float = 0.05,
        eta_1: float = 1.0,
        eta_2: float = 0.5,
        heterogeneity_sigma: float = 0.25,
        bandwidth_capacity_gbps: float = 100.0,
        profiles_per_gpu: int = 4,
        burst_spec: Optional[BurstSpec] = None,
        trace_rates: Optional[np.ndarray] = None,
        seed: int = 0,
    ) -> None:
        self.num_nodes = num_nodes
        self.state_dim = state_dim
        self.history_window = history_window
        self.step_interval_sec = step_interval_sec
        self.episode_length = episode_length
        self.latency_target_ms = latency_target_ms
        self.d_lat = d_lat
        self.d_net = d_net
        self.eta_1 = eta_1
        self.eta_2 = eta_2
        self.heterogeneity_sigma = heterogeneity_sigma
        self.bandwidth_capacity_gbps = bandwidth_capacity_gbps
        self.profiles_per_gpu = max(1, int(profiles_per_gpu))
        self.burst_spec = burst_spec or BurstSpec(seed=seed)
        self.trace_rates = trace_rates
        self.rng = np.random.default_rng(seed)

        self.node_compute_scale = np.ones(self.num_nodes, dtype=np.float32)
        self.is_a100_node = np.zeros(self.num_nodes, dtype=bool)
        self.step_count = 0
        self.node_util = np.zeros(self.num_nodes, dtype=np.float32)
        self.queue_load = np.zeros(self.num_nodes, dtype=np.float32)
        self.history = np.zeros(self.history_window, dtype=np.float32)

    def get_action_mask(self, num_discrete_actions: int) -> np.ndarray:
        """Return boolean mask of valid discrete actions respecting MIG (A100) vs MPS/TS (V100) profiles."""
        mask = np.zeros(num_discrete_actions, dtype=bool)
        for idx in range(num_discrete_actions):
            node_idx = idx // self.profiles_per_gpu
            profile_idx = idx % self.profiles_per_gpu
            if node_idx >= self.num_nodes:
                continue
            # A100 supports all 4 MIG slices; V100 supports up to 3 active MPS/TS tiers unless queue load is light
            if self.is_a100_node[node_idx]:
                mask[idx] = True
            else:
                if profile_idx < 3 or self.queue_load[node_idx] < 0.35:
                    mask[idx] = True
        if not np.any(mask):
            mask[0] = True
        return mask

    def _build_state_vector(self) -> np.ndarray:
        hist_norm = np.clip(self.history / 10000.0, 0.0, 2.0)
        base_features = np.concatenate([
            self.node_util,
            np.clip(self.queue_load, 0.0, 2.0),
            self.node_compute_scale,
            np.tile(hist_norm, max(1, (self.num_nodes * 2) // self.history_window + 1))[: self.num_nodes * 2],
        ])
        repeats = (self.state_dim // max(1, len(base_features))) + 1
        tiled = np.tile(base_features, repeats)[: self.state_dim]
        noise = self.rng.normal(0.0, 0.01, size=self.state_dim).astype(np.float32)
        return np.clip(tiled + noise, -5.0, 5.0).astype(np.float32)

    def reset(self, burst_spec: Optional[BurstSpec] = None, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if burst_spec is not None:
            self.burst_spec = burst_spec
        self.step_count = 0
        raw_scales = self.rng.lognormal(mean=0.0, sigma=self.heterogeneity_sigma, size=self.num_nodes)
        self.node_compute_scale = np.clip(raw_scales, 0.5, 2.0).astype(np.float32)
        self.is_a100_node = self.node_compute_scale >= 1.0
        self.node_util = self.rng.uniform(0.25, 0.55, size=self.num_nodes).astype(np.float32)
        self.queue_load = self.rng.uniform(0.05, 0.25, size=self.num_nodes).astype(np.float32)
        init_rate = self.burst_spec.base_qps
        self.history = np.full(self.history_window, init_rate, dtype=np.float32)
        return self._build_state_vector()

    def step(self, action: Tuple[int, float]) -> Tuple[np.ndarray, float, bool, Dict[str, float]]:
        disc_idx, quota_r = action
        quota_r = float(np.clip(quota_r, 0.0, 1.0))
        target_node = (int(disc_idx) // self.profiles_per_gpu) % self.num_nodes
        profile_factor = 0.75 + 0.25 * ((int(disc_idx) % self.profiles_per_gpu) + 1) / float(self.profiles_per_gpu)

        if self.trace_rates is not None and len(self.trace_rates) > 0:
            trace_factor = float(self.trace_rates[self.step_count % len(self.trace_rates)])
        else:
            trace_factor = 1.0

        qps = self.burst_spec.qps_at_step(self.step_count) * trace_factor
        n_arrivals = max(1, int(self.rng.poisson(lam=max(1.0, qps * 0.05))))

        self.history = np.roll(self.history, -1)
        self.history[-1] = qps

        node_speed = float(self.node_compute_scale[target_node])
        allocated_boost = (0.14 + 0.42 * quota_r * profile_factor) * np.clip(node_speed, 0.7, 1.4)
        self.node_util[target_node] = np.clip(
            0.82 * self.node_util[target_node] + 0.18 * (0.45 + allocated_boost),
            0.05,
            0.99,
        )
        weighted_util = float(np.mean(self.node_util * self.node_compute_scale) / max(1e-6, np.mean(self.node_compute_scale)))
        mean_util = float(np.clip(weighted_util, 0.0, 1.0))

        burst_pressure = np.clip((qps - 2000.0) / 8000.0, 0.0, 1.5)
        self.queue_load = np.clip(
            0.75 * self.queue_load
            + 0.25 * (burst_pressure / np.clip(self.node_compute_scale, 0.6, 1.6))
            - 0.12 * quota_r
            + self.rng.normal(0.0, 0.02, self.num_nodes),
            0.0,
            2.0,
        )

        idle_cap = np.maximum(0.0, 1.0 - self.node_util)
        q_min = max(0.02, float(np.min(self.queue_load)) * 0.25)
        total_idle = float(np.sum(idle_cap))
        if total_idle > 1e-8:
            frag_t = float(np.sum(idle_cap * (idle_cap < q_min)) / total_idle)
        else:
            frag_t = 0.0

        goodput_ratio = float(np.clip(mean_util * (0.85 + 0.15 * quota_r), 0.0, 1.0))
        reward_t = float(self.eta_1 * goodput_ratio - self.eta_2 * frag_t)

        mean_q = float(np.mean(self.queue_load))
        base_lat_ms = 42.0 + 68.0 * mean_q - 18.0 * quota_r
        req_latencies = np.maximum(5.0, self.rng.normal(loc=base_lat_ms, scale=14.0, size=n_arrivals))
        c_lat_t = float(np.mean(req_latencies > self.latency_target_ms))
        p99_lat_ms = float(np.percentile(req_latencies, 99))

        bw_demand_gbps = max(1.0, (qps / 8000.0) * 65.0 + 25.0 * mean_util)
        bw_ratio = bw_demand_gbps / max(1.0, self.bandwidth_capacity_gbps)
        excess_cross_node = max(
            0.0,
            (bw_ratio - 0.65) * 0.14 + 0.015 * mean_q - 0.01 * quota_r + float(self.rng.normal(0.0, 0.004)),
        )
        c_net_t = float(np.clip(excess_cross_node, 0.0, 0.25))

        self.step_count += 1
        done = self.step_count >= self.episode_length
        next_state = self._build_state_vector()

        info = {
            "c_lat": c_lat_t,
            "c_net": c_net_t,
            "p99_latency_ms": p99_lat_ms,
            "gpu_utilization": mean_util,
            "goodput_ratio": goodput_ratio,
            "fragmentation": frag_t,
            "qps": qps,
            "bw_demand_gbps": bw_demand_gbps,
        }
        return next_state, reward_t, done, info
