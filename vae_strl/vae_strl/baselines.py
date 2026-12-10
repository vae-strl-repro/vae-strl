from typing import Tuple
import numpy as np


class BaselinePolicy:
    """Heuristic and rule-based cluster scheduling baselines for comparison."""

    def __init__(self, policy_name: str = "least_loaded", num_discrete_actions: int = 100, seed: int = 0) -> None:
        self.policy_name = policy_name
        self.num_discrete_actions = max(1, num_discrete_actions)
        self.rng = np.random.default_rng(seed)
        self._rr_idx = 0

    def act(self, state: np.ndarray) -> Tuple[int, float]:
        if self.policy_name == "random":
            disc = int(self.rng.integers(0, self.num_discrete_actions))
            quota = float(self.rng.uniform(0.2, 0.9))
            return disc, quota
        elif self.policy_name == "round_robin":
            disc = self._rr_idx % self.num_discrete_actions
            self._rr_idx += 1
            return disc, 0.55
        elif self.policy_name == "least_loaded":
            # State starts with node_util followed by queue_load; inspect first num_discrete_actions entries
            half = max(1, len(state) // 4)
            util_slice = state[: min(self.num_discrete_actions, half)]
            disc = int(np.argmin(util_slice))
            mean_u = float(np.mean(util_slice))
            quota = float(np.clip(0.35 + 0.55 * mean_u, 0.1, 0.95))
            return disc, quota
        elif self.policy_name == "burst_guard":
            half = max(1, len(state) // 4)
            util_slice = state[: min(self.num_discrete_actions, half)]
            disc = int(np.argmin(util_slice))
            return disc, 0.85
        raise ValueError(f"Unknown baseline policy: {self.policy_name}")


def build_baseline_policy(name: str, num_discrete_actions: int = 100, seed: int = 0) -> BaselinePolicy:
    return BaselinePolicy(policy_name=name, num_discrete_actions=num_discrete_actions, seed=seed)
