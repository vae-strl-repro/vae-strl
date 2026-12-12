import argparse
import os
import numpy as np
import pandas as pd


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
    parser.add_argument("--input", type=str, required=True, help="Path to input trace CSV.")
    parser.add_argument("--output", type=str, required=True, help="Output path for processed .npz trace.")
    parser.add_argument("--steps", type=int, default=0, help="Optional row cap when reading CSV (0 uses all rows).")
    parser.add_argument("--train-ratio", type=float, default=0.7, help="Chronological training split fraction (default: 0.7).")
    args = parser.parse_args()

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
