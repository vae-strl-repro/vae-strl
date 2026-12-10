import argparse
import os
import numpy as np
import pandas as pd


def load_or_synthesize_trace(input_path: str, num_steps: int = 500, seed: int = 0) -> pd.DataFrame:
    if input_path and os.path.exists(input_path):
        df = pd.read_csv(input_path)
        if "arrival_rate_factor" not in df.columns:
            df["arrival_rate_factor"] = 1.0
        return df

    rng = np.random.default_rng(seed)
    t = np.arange(num_steps, dtype=np.float32)
    factor = 1.0 + 0.15 * np.sin(2.0 * np.pi * t / 60.0) + rng.normal(0.0, 0.03, size=num_steps)
    factor = np.clip(factor, 0.5, 1.8)
    return pd.DataFrame({"step": np.arange(num_steps), "arrival_rate_factor": factor.astype(np.float32)})


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess cluster trace data for VAE-STRL.")
    parser.add_argument("--input", type=str, default="", help="Optional path to input trace CSV.")
    parser.add_argument("--output", type=str, required=True, help="Output path for processed .npz trace.")
    parser.add_argument("--steps", type=int, default=500, help="Number of trace intervals when synthesizing.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    args = parser.parse_args()

    df = load_or_synthesize_trace(args.input, num_steps=args.steps, seed=args.seed)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    np.savez(args.output, arrival_rate_factor=df["arrival_rate_factor"].to_numpy(dtype=np.float32))
    print(f"Saved preprocessed trace to {args.output} ({len(df)} steps).")


if __name__ == "__main__":
    main()
