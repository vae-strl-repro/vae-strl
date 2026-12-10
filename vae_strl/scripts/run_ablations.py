import argparse
import json
import os
import subprocess
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multi-policy & multi-seed evaluation suite.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--burst", type=str, default="ramp")
    parser.add_argument("--core-perturbation", type=float, default=0.2)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--policies", type=str, nargs="+", default=["vae_strl", "least_loaded", "round_robin", "burst_guard", "random"])
    parser.add_argument("--output-dir", type=str, default="outputs/suite")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    combined = {}

    for pol in args.policies:
        pol_runs = []
        for s in args.seeds:
            out_file = os.path.join(args.output_dir, f"{pol}_seed{s}.json")
            cmd = [
                sys.executable,
                "scripts/evaluate.py",
                "--config", args.config,
                "--policy", pol,
                "--burst", args.burst,
                "--core-perturbation", str(args.core_perturbation),
                "--seed", str(s),
                "--output", out_file,
            ]
            if pol == "vae_strl" and args.checkpoint:
                cmd.extend(["--checkpoint", args.checkpoint])
            subprocess.run(cmd, check=True)
            with open(out_file, "r", encoding="utf-8") as f:
                pol_runs.append(json.load(f)["summary"])
        combined[pol] = pol_runs

    summary_path = os.path.join(args.output_dir, "suite_results.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2)
    print(f"Saved suite results to {summary_path}")


if __name__ == "__main__":
    main()
