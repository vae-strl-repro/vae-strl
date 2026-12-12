# VAE-STRL Code Package

Reference implementation for **VAE-STRL: Spatio-Temporal Constrained Reinforcement Learning with Variational State Compression for Heterogeneous GPU Clusters**.

This repository contains the calibrated emulator, the VAE compressor, the Lagrangian-constrained PPO agent, baseline policies, unit tests, and evaluation/plotting scripts.

## Repository Layout

```text
vae_strl/
├── configs/
│   └── default.yaml              # Default cluster, VAE, PPO, CMDP, and burst evaluation config
├── data/
│   ├── preprocess_traces.py      # Trace CSV loader and 70/30 chronological split
│   └── demo_trace.csv            # Sample trace CSV for pipeline verification
├── vae_strl/
│   ├── __init__.py               # Package exports
│   ├── models.py                 # VAECompressor, DeterministicAutoencoder, ActorCritic
│   ├── cmdp_env.py               # SpatioTemporalClusterEnv & BurstSpec
│   ├── agent.py                  # VAEStRLAgent (GAE, Lagrangian dual updates, VAE fine-tuning)
│   ├── baselines.py              # Baseline policies (least_loaded, round_robin, burst_guard, random)
│   └── metrics.py                # Episode summary & multi-seed aggregation utilities
├── scripts/
│   ├── train.py                  # Training loop with CLI overrides & JSON logging
│   ├── evaluate.py               # Single-policy evaluation under burst & core-link perturbation
│   ├── run_ablations.py          # Multi-policy & multi-seed evaluation suite runner
│   └── plot_results.py           # Matplotlib bar/error-bar summary plot generator
├── tests/
│   └── test_vae_strl.py          # Unit tests for models, environment, baselines, agent & metrics
├── smoke_test.py                 # End-to-end CPU smoke test (runs in under 5 minutes)
├── requirements.txt              # Python package dependencies
└── README.md                     # Setup, execution guide & environment boundary notes
```

## Dependencies & Environment Boundaries

### 1. Core Simulation, Compression & Training Dependencies (Required)
- **Python**: `3.10` – `3.12` (`Python 3.10+` recommended).
- **Install from file**:
  ```bash
  pip install -r requirements.txt
  ```
- **Key libraries**:
  - `torch>=2.1.0` (runs on CPU-only machines out of the box or on CUDA GPUs when available).
  - `numpy>=1.24.0,<2.0.0`, `scipy>=1.10.0`, `pyyaml>=6.0`, `pandas>=2.0.0`.
  - `matplotlib>=3.7.0` (for `scripts/plot_results.py`) and `pytest>=7.4.0` (for running `tests/test_vae_strl.py`).

### 2. Optional / Future Cluster Deployment Stack (Not Required for Local Simulation)
- Physical/cluster testbed integration references `Kubernetes v1.28` and `Ray RLlib 2.9` for distributed orchestration.
- The standalone `SpatioTemporalClusterEnv` emulator and PyTorch training/evaluation scripts in this package **do not** require a live Kubernetes cluster or Ray installation.

## Data & Reproducibility

### Data Files and Their Roles

| Path / Name | Role | Train/Test Split? |
| :--- | :--- | :--- |
| `data/preprocess_traces.py` | Loads trace CSV and applies the 70/30 chronological split. | N/A |
| `data/demo_trace.csv` | Bundled sample trace CSV for pipeline verification. | No, raw input CSV. |
| `data/processed_trace.npz` | Output of `preprocess_traces.py` containing `arrival_rate_factor`, `train_arrival_rate_factor` (70%), and `test_arrival_rate_factor` (30%). | Yes (70% train / 30% test). |
| `tests/` | Unit tests for models, environment, baselines, agent, and metrics. | N/A |

### Full Public Datasets (Not Bundled)
- The **Google cluster trace (clusterdata-2019)** and **Alibaba GPU cluster trace (v2020)** used for the main results are **not** bundled due to licensing and size constraints.
- `data/preprocess_traces.py` applies the chronological 70% / 30% split described in Section 4.2 of the manuscript.

## Quick Start

### Fast CPU Smoke Test (< 5 minutes)
```bash
python smoke_test.py
```

### Step 1: Run Unit Tests
```bash
pytest -q
```

### Step 2: Preprocess Trace CSV Data
```bash
python data/preprocess_traces.py --input data/demo_trace.csv --output data/processed_trace.npz
```

### Step 3: Train VAE-STRL
```bash
python scripts/train.py --config configs/default.yaml --trace data/processed_trace.npz --episodes 50 --seed 0 --save-dir checkpoints --log-json outputs/train_seed0.json
```

### Step 4: Evaluate Single Policy Under Burst & Core Perturbation
```bash
python scripts/evaluate.py --config configs/default.yaml --trace data/processed_trace.npz --policy vae_strl --checkpoint checkpoints/vae_strl_seed0.pt --burst ramp --core-perturbation 0.2 --seed 0 --output outputs/eval_ramp.json
```

### Reproducing Main Results (Table 4)
To reproduce the P99 latency and SLA violation results in Table 4 for the physical (16-GPU) and emulator (500-GPU) settings:
```bash
# For 16-GPU Testbed
python scripts/evaluate.py --config configs/default.yaml --policy vae_strl --testbed

# For 500-GPU Emulator
python scripts/evaluate.py --config configs/default.yaml --policy vae_strl --emulator-500
```
*(Note: Full 500-GPU evaluation requires downloading the full traces as described above).*

### Step 5: Run Multi-Policy, Multi-Seed Suite & Plot Results
```bash
python scripts/run_ablations.py --config configs/default.yaml --checkpoint checkpoints/vae_strl_seed0.pt --burst ramp --core-perturbation 0.2 --seeds 0 1 2 --output-dir outputs/suite
python scripts/plot_results.py --input outputs/suite/suite_results.json --output-dir outputs/plots
```

### Step 6: Override Hyperparameters via CLI
```bash
python scripts/train.py --config configs/default.yaml --episodes 20 --override vae.latent_dim=100 cluster.history_window=8 cmdp.alpha_lambda=0.02 vae.spectral_norm=true
```

## Notes on Reproducibility

- **Emulator scope and limitations**: The `SpatioTemporalClusterEnv` emulator is calibrated against a 16-GPU (A100/V100) testbed, achieving < 5% P99 discrepancy. As declared in Table 3 of the manuscript, it models coarse bandwidth limits but does not simulate packet-level network contention or hardware faults. The Lipschitz constants and contraction product are estimated on this calibrated emulator and serve as structural design guides, not production-cluster certificates (see Sections 3.6 and 4.3).
