import argparse
import json
import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vae_strl.metrics import aggregate_seed_runs


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot aggregated policy evaluation metrics.")
    parser.add_argument("--input", type=str, required=True, help="Path to suite_results.json")
    parser.add_argument("--output-dir", type=str, default="outputs/plots")
    args = parser.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        suite = json.load(f)

    os.makedirs(args.output_dir, exist_ok=True)
    policies = list(suite.keys())
    if not policies:
        return

    metrics_to_plot = [
        ("mean_p99_latency_ms", "Mean P99 Latency (ms)", "p99_latency.png"),
        ("arrival_sla_violation_rate", "Arrival SLA Violation Rate", "sla_violation.png"),
        ("mean_reward", "Mean Episode Reward", "mean_reward.png"),
    ]

    for key, ylabel, fname in metrics_to_plot:
        means = []
        stds = []
        for p in policies:
            agg = aggregate_seed_runs(suite[p]).get(key, {"mean": 0.0, "std": 0.0})
            means.append(agg["mean"])
            stds.append(agg["std"])

        x = np.arange(len(policies))
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(x, means, yerr=stds, capsize=4, alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(policies, rotation=15)
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} by Policy")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(os.path.join(args.output_dir, fname), dpi=150)
        plt.close(fig)

    print(f"Saved plots to {args.output_dir}")


if __name__ == "__main__":
    main()
