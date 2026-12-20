# VAE-STRL Code Package

Reference implementation for **VAE-STRL: Spatio-Temporal Constrained Reinforcement Learning with Variational State Compression for Heterogeneous GPU Clusters** (Journal of Systems Architecture).

This repository contains the calibrated discrete-event emulator, the VAE state compressor, the primal-dual Lagrangian PPO agent, baseline policies, unit tests, and evaluation/plotting scripts.

## Repository Layout

```text
vae_strl/
├── configs/
│   └── default.yaml              # Default cluster (w=10, D=12500), VAE (d=100), PPO, CMDP (alpha_lambda=0.01) config
├── data/
│   ├── preprocess_traces.py      # Trace CSV loader, synthetic trace generator, and 70/30 chronological split
│   └── demo_trace.csv            # Bundled 10,000-step sample trace CSV for end-to-end pipeline verification
├── vae_strl/
│   ├── __init__.py               # Package exports
│   ├── models.py                 # VAECompressor (with optional spectral norm), DeterministicAutoencoder, ActorCritic
│   ├── cmdp_env.py               # SpatioTemporalClusterEnv & BurstSpec (ramp, step, double_peak, sustained)
│   ├── agent.py                  # VAEStRLAgent (GAE, primal-dual Lagrangian updates, periodic VAE fine-tuning)
│   ├── baselines.py              # Baseline policies (least_loaded, round_robin, burst_guard, random)
│   └── metrics.py                # Episode summary & multi-seed aggregation utilities
├── scripts/
│   ├── train.py                  # Training loop with CLI overrides & JSON logging
│   ├── evaluate.py               # Single-policy evaluation under burst & core-link perturbation
│   ├── run_ablations.py          # Multi-policy & multi-seed evaluation suite runner
│   └── plot_results.py           # Matplotlib bar/error-bar summary plot generator
├── tests/
│   └── test_vae_strl.py          # Unit tests for models, environment, baselines, agent & metrics
├── smoke_test.py                 # End-to-end CPU smoke test (runs in under 1 minute)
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

### 2. Optional / Physical Testbed Deployment Stack (Not Required for Local Simulation)
- Physical/cluster testbed integration references `Kubernetes v1.28` and `Ray RLlib 2.9` for distributed orchestration.
- The standalone `SpatioTemporalClusterEnv` emulator and PyTorch training/evaluation scripts in this package **do not** require a live Kubernetes cluster or Ray installation.

## Data & Reproducibility

### Data Files and Their Roles

| Path / Name | Role | Train/Test Split? |
| :--- | :--- | :--- |
| `data/preprocess_traces.py` | Loads trace CSV (or generates synthetic traces via `--steps 10000`) and applies the 70/30 chronological split. | N/A |
| `data/demo_trace.csv` | Bundled 10,000-step sample trace CSV for pipeline verification. | No, raw input CSV. |
| `data/processed_trace.npz` | Output of `preprocess_traces.py` containing `arrival_rate_factor`, `train_arrival_rate_factor` (70%), and `test_arrival_rate_factor` (30%). | Yes (70% train / 30% test). |
| `tests/` | Unit tests for models, environment, baselines, agent, and metrics. | N/A |

### Full Public Datasets (Not Bundled)
- The **Google cluster trace (clusterdata-2019)** and **Alibaba GPU cluster trace (v2020)** used for the main results are **not** bundled due to licensing and size constraints.
- `data/preprocess_traces.py` applies the chronological 70% / 30% split described in Section 4.2 of the manuscript.

## Quick Start

### Fast CPU Smoke Test (< 1 minute)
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
To regenerate a 10,000-step synthetic sample trace directly:
```bash
python data/preprocess_traces.py --steps 10000 --output data/demo_trace.csv
```

### Step 3: Train VAE-STRL
```bash
python scripts/train.py --config configs/default.yaml --trace data/processed_trace.npz --episodes 50 --seed 0 --save-dir checkpoints --log-json outputs/train_seed0.json
```

### Step 4: Evaluate Single Policy Under Burst & Core Perturbation
```bash
python scripts/evaluate.py --config configs/default.yaml --trace data/processed_trace.npz --policy vae_strl --checkpoint checkpoints/vae_strl_seed0.pt --burst ramp --core-perturbation 0.2 --seed 0 --output outputs/eval_ramp.json
```

### Reproducing Scale Checkpoints & Main Burst Results (Tables 5, 6, and 8)
To evaluate at the physical testbed scale (`16 GPUs, D = 400`) or full emulator scale (`500 GPUs, D = 12,500`) across the five seeds (`0..4`):
```bash
# 16-GPU Testbed Scale (D = 400)
python scripts/evaluate.py --config configs/default.yaml --trace data/processed_trace.npz --policy vae_strl --testbed

# 500-GPU Emulator Scale (D = 12,500)
python scripts/evaluate.py --config configs/default.yaml --trace data/processed_trace.npz --policy vae_strl --emulator-500
```
*(Note: Full 500-GPU campaign results reported in Table 8 require downloading the Google Borg and Alibaba GPU traces and training across seeds `0–4` for 1,500 episodes).*

### Step 5: Run Multi-Policy, Multi-Seed Suite & Plot Results
```bash
python scripts/run_ablations.py --config configs/default.yaml --checkpoint checkpoints/vae_strl_seed0.pt --burst ramp --core-perturbation 0.2 --seeds 0 1 2 3 4 --output-dir outputs/suite
python scripts/plot_results.py --input outputs/suite/suite_results.json --output-dir outputs/plots
```

### Step 6: Override Hyperparameters via CLI
```bash
python scripts/train.py --config configs/default.yaml --episodes 20 --override vae.latent_dim=100 cluster.history_window=10 cmdp.alpha_lambda=0.01 vae.spectral_norm=true
```

## Notes on Reproducibility

- **Emulator scope and limitations**: The `SpatioTemporalClusterEnv` emulator is calibrated against a 16-GPU (8 A100 + 8 V100) physical testbed, achieving < 5% relative error on P99 latency and GPU utilization (Table 5). As declared in Section 4.3.1 and Table 7 of the manuscript, it models coarse bandwidth limits and discrete-event queue dynamics, but does not simulate packet-level network contention, switch queueing, or hardware failures. The Lipschitz constants and contraction product reported in Table 3 are estimated on this calibrated emulator and serve as structural design guides rather than production-cluster certificates (see Sections 3.6 and 4.9).


## Alignment with Manuscript (v26)
- **State & Action Space**: `D = 25 * N_GPU` (`400` at 16 GPUs; `12,500` at 500 GPUs), compressed to `d = 100` latent `z_t`, with hardware-aware action masking across 4 MIG (A100) / MPS or time-slicing (V100) profiles.
- **Constrained Optimization**: Episode-boundary Lagrangian PPO using a single augmented-reward critic and dual multiplier step size `eta_lambda = 0.01` (`alpha_lambda` alias retained for CLI/config compatibility).

## Paper Alignment & Reconciliation (JSA Submission Ready)

- **Figure Naming & Captions**: Canonical names are `fig1_architecture.png`, `fig2_dual_multipliers.png`, `fig3_emulator_fidelity.png`, and `fig4_latent_sensitivity.png`; all titles are consolidated in manuscript captions.
- **Raw-State Baseline Reconciliation**:
  - Table 3 (`Lagrangian-PPO (Config-3)`): 104.8 ± 2.5 ms, 1.2 ± 0.2% SLA, 78.5 ± 1.0% util.
  - Table 6 (`Raw-state PPO`, 1,500×60): grad variance 2.48, 134.5 ms, 1.42% SLA.
  - Table 7 (`Matched-budget raw-state Lagrangian PPO`, 1,500×60): 115 ms, 1.1% SLA.
  - Table 8 (`w/o VAE ablation`, 750 episodes / 45,000 steps, standalone): 185 ms, 2.9% SLA.
- **Theorem 1 Conservative Proxy**: `η_λ = 0.01`, `B_c ≈ 1.8`, `η_λ B_c = 0.018`, proxy = `0.0991` (0.0667 + 0.0324).
