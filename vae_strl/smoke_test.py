import os
import subprocess
import sys
import time


def main() -> None:
    t0 = time.time()
    repo_dir = os.path.dirname(os.path.abspath(__file__))
    py = sys.executable

    # 隐患修复：确保 outputs 目录存在
    outputs_dir = os.path.join(repo_dir, "outputs")
    os.makedirs(outputs_dir, exist_ok=True)

    print("[1/3] Preprocessing demo trace CSV with 70/30 chronological split...")
    subprocess.run(
        [
            py,
            os.path.join(repo_dir, "data", "preprocess_traces.py"),
            "--input", os.path.join(repo_dir, "data", "demo_trace.csv"),
            "--output", os.path.join(outputs_dir, "smoke_trace.npz"),
            # 删除了 --steps 200，直接读取全量 demo_trace
        ],
        check=True,
    )

    print("[2/3] Running CPU smoke training...")
    subprocess.run(
        [
            py,
            os.path.join(repo_dir, "scripts", "train.py"),
            "--config", os.path.join(repo_dir, "configs", "default.yaml"),
            "--trace", os.path.join(outputs_dir, "smoke_trace.npz"),
            "--episodes", "2",
            "--seed", "0",
            "--save-dir", os.path.join(outputs_dir, "smoke_ckpt"),
            "--log-json", os.path.join(outputs_dir, "smoke_train.json"),
            "--smoke",
        ],
        check=True,
    )

    print("[3/3] Running CPU smoke evaluation...")
    subprocess.run(
        [
            py,
            os.path.join(repo_dir, "scripts", "evaluate.py"),
            "--config", os.path.join(repo_dir, "configs", "default.yaml"),
            "--trace", os.path.join(outputs_dir, "smoke_trace.npz"),
            "--checkpoint", os.path.join(outputs_dir, "smoke_ckpt", "vae_strl_seed0.pt"),
            "--policy", "vae_strl",
            "--testbed",
            "--burst", "ramp",
            "--core-perturbation", "0.2",
            "--seed", "0",
            "--output", os.path.join(outputs_dir, "smoke_eval.json"),
            "--smoke",
        ],
        check=True,
    )

    print(f"[PASS] Full end-to-end smoke test completed in {time.time() - t0:.2f}s.")


if __name__ == "__main__":
    main()