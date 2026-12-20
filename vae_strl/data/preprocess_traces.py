import argparse
import os
import numpy as np
import pandas as pd


def generate_synthetic_trace(steps: int = 10000, seed: int = 42) -> pd.DataFrame:
    """Generate a synthetic cluster trace CSV matching the schema of demo_trace.csv."""
    rng = np.random.default_rng(seed)
    timestamps = np.arange(steps, dtype=np.int64)
    # Multi-regime arrival rates (base ~1k-4k QPS with periodic bursts up to ~8k QPS)
    phase = (timestamps % 1200) / 1200.0
    burst_flag = ((phase >= 0.15) & (phase <= 0.35)).astype(np.int64)
    base_rate = 1200.0 + 1800.0 * (0.5 + 0.5 * np.sin(2.0 * np.pi * timestamps / 600.0))
    burst_boost = burst_flag * (3800.0 + 1200.0 * np.sin(np.pi * np.clip((phase - 0.15) / 0.20, 0.0, 1.0)))
    noise = rng.normal(0.0, 180.0, size=steps)
    arrival_rate = np.clip(np.round(base_rate + burst_boost + noise), 300, 9500).astype(np.int64)

    job_types = np.where(rng.random(steps) < 0.78, "inference", "training")
    requested_gpu = np.where(job_types == "inference", 1, rng.choice([2, 4, 8], size=steps))
    latency_slo_ms = np.where(job_types == "inference", 100, 0)

    return pd.DataFrame({
        "timestamp": timestamps,
        "arrival_rate": arrival_rate,
        "job_type": job_types,
        "requested_gpu": requested_gpu,
        "latency_slo_ms": latency_slo_ms,
        "burst_flag": burst_flag,
    })


def load_trace_csv(input_path: str, max_steps: int = 0) -> pd.DataFrame:
    """Load trace data from a CSV file and derive normalized arrival_rate_factor."""
    if not input_path or not os.path.exists(input_path):
        raise FileNotFoundError(f"Trace CSV file not found: {input_path}")
    df = pd.read_csv(input_path)
    if max_steps > 0 and len(df) > max_steps:
        df = df.iloc[:max_steps].copy().reset_index(drop=True)
    if "arrival_rate_factor" not in df.columns:
        if "arrival_rate" in df.columns and len(df) > 0:
            max_rate = float(df["arrival_rate"].max())
            if max_rate > 0:
                df["arrival_rate_factor"] = (df["arrival_rate"] / 2500.0).clip(0.2, 4.0).astype(np.float32)
            else:
                df["arrival_rate_factor"] = np.ones(len(df), dtype=np.float32)
        else:
            df["arrival_rate_factor"] = np.ones(len(df), dtype=np.float32)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess cluster trace CSV with chronological 70/30 split for VAE-STRL.")
    parser.add_argument("--input", type=str, default="", help="Path to input trace CSV (if omitted with --steps > 0, generates synthetic trace).")
    parser.add_argument("--output", type=str, default="data/processed_trace.npz", help="Output path for processed .npz trace (or .csv when generating synthetic CSV).")
    parser.add_argument("--steps", type=int, default=0, help="Row cap when reading CSV, or number of synthetic steps when --input is omitted.")
    parser.add_argument("--train-ratio", type=float, default=0.7, help="Chronological training split fraction (default: 0.7).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for synthetic trace generation.")
    args = parser.parse_args()

    if not args.input:
        n_steps = args.steps if args.steps > 0 else 10000
        df = generate_synthetic_trace(steps=n_steps, seed=args.seed)
        if args.output.endswith(".csv"):
            os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
            df.to_csv(args.output, index=False)
            print(f"Generated synthetic trace CSV at {args.output} ({len(df)} rows).")
            return
        max_rate = float(df["arrival_rate"].max())
        df["arrival_rate_factor"] = (df["arrival_rate"] / 2500.0).clip(0.2, 4.0).astype(np.float32)
    else:
        df = load_trace_csv(args.input, max_steps=args.steps)

    factors = df["arrival_rate_factor"].to_numpy(dtype=np.float32)
    n_total = len(factors)
    if n_total > 1:
        split_idx = int(n_total * float(np.clip(args.train_ratio, 0.1, 0.95)))
        split_idx = max(1, min(n_total - 1, split_idx))
        train_factors = factors[:split_idx]
        test_factors = factors[split_idx:]
    else:
        train_factors = factors
        test_factors = factors

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    np.savez(
        args.output,
        arrival_rate_factor=factors,
        train_arrival_rate_factor=train_factors,
        test_arrival_rate_factor=test_factors,
    )
    print(
        f"Saved preprocessed trace to {args.output} "
        f"(total={n_total}, train={len(train_factors)}, test={len(test_factors)})."
    )


if __name__ == "__main__":
    main()
