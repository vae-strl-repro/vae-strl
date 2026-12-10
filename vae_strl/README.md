# VAE-STRL Code Package

Reference implementation for **VAE-STRL: Spatio-Temporal Constrained Reinforcement Learning with Variational State Compression for Heterogeneous GPU Clusters**.

This repository contains the calibrated emulator, the VAE compressor, the Lagrangian-constrained PPO agent, heuristic/DRL baselines, and the scripts used to produce the evaluation tables and figures in the manuscript.

## Repository Layout

```text
vae_strl/
├── configs/
│   └── default.yaml              # Default cluster, VAE, PPO, CMDP, and burst evaluation config
├── data/
│   ├── preprocess_traces.py      # Trace CSV loader & synthetic arrival-rate generator (.npz)
│   └── demo_trace.csv            # 10,000-step synthetic trace for quick pipeline verification
├── vae_strl/
│   ├── __init__.py               # Package exports
│   ├── models.py                 # VAECompressor, DeterministicAutoencoder, ActorCritic
│   ├── cmdp_env.py               # SpatioTemporalClusterEnv & BurstSpec
│   ├── agent.py                  # VAEStRLAgent (GAE, Lagrangian dual updates, VAE fine-tuning)
│   ├── baselines.py              # Heuristic/rule baselines (least_loaded, round_robin, burst_guard, random)
│   └── metrics.py                # Episode summary & multi-seed aggregation utilities
├── scripts/
│   ├── train.py                  # Training loop with CLI overrides & JSON logging
│   ├── evaluate.py               # Single-policy evaluation under burst & core-link perturbation
│   ├── run_ablations.py          # Multi-policy & multi-seed evaluation suite runner
│   └── plot_results.py           # Matplotlib bar/error-bar summary plot generator
├── tests/
│   └── test_vae_strl.py          # Unit tests for models, environment, baselines, agent & metrics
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
  - `torch>=2.1.0` (`torch==2.1.0` used as reference; on GPU machines, install the wheel matching your CUDA toolkit from PyTorch if needed; on CPU-only machines, standard CPU wheels run out of the box).
  - `numpy>=1.24.0,<2.0.0`, `scipy>=1.10.0`, `pyyaml>=6.0`, `pandas>=2.0.0`.
  - `matplotlib>=3.7.0` (for `scripts/plot_results.py`) and `pytest>=7.4.0` (for running `tests/test_vae_strl.py`).

### 2. Optional / Future Cluster Deployment Stack (Not Required for Local Simulation)
- Physical/cluster testbed integration references `Kubernetes v1.28` and `Ray RLlib 2.9` for distributed orchestration.
- The standalone `SpatioTemporalClusterEnv` emulator and PyTorch training/evaluation scripts in this package **do not** require a live Kubernetes cluster or Ray installation.

## Data & Reproducibility

### Data Files and Their Roles (Crucial for Reviewers)

| Path / Name | Role | Train/Test Split? |
| :--- | :--- | :--- |
| `data/preprocess_traces.py` | Script to load CSV and apply the 70/30 split. | N/A |
| `data/demo_trace.csv` | **10,000-step synthetic trace** for pipeline verification only. It mimics the 8k-QPS burst and mixed-workload scenario described in Section 4.5. | No, it is the raw input. |
| `data/processed_trace.npz` | Output of the preprocessing script. | Yes, contains both train (70%) and test (30%) segments. |
| `tests/` | Unit tests for the code (e.g., `test_vae_strl.py`). | N/A (code testing, not data). |

### Full Public Datasets (Not Bundled)
- The original **Google Cluster Trace** and **Alibaba GPU Trace** used for the main results (Table 5, Table 6) are **not** included due to licensing and size constraints.
- To reproduce the full experiments, download the official traces from their public repositories and format them with the same column names as `data/demo_trace.csv` (`timestamp`, `arrival_rate`, `job_type`, `requested_gpu`, `latency_slo_ms`, `burst_flag`).
- The preprocessing script respects the **70% / 30% train-test split** described in Section 4.2 of the manuscript.

## Quick Start

### Step 1: Run Unit Tests (Smoke Check)
```bash
pytest -q
```

### Step 2: Preprocess or Synthesize Trace Data
**(a) Quick verification with the included 10k-step demo trace:**
```bash
python data/preprocess_traces.py --input data/demo_trace.csv --output data/processed_trace.npz
```

**(b) Synthetic generation (no CSV required):**
```bash
python data/preprocess_traces.py --output data/processed_trace.npz --steps 500 --seed 0
```

### Step 3: Train VAE-STRL
```bash
python scripts/train.py --config configs/default.yaml --trace data/processed_trace.npz --episodes 50 --seed 0 --save-dir checkpoints --log-json outputs/train_seed0.json
```

### Step 4: Evaluate Single Policy Under Burst & Core Perturbation
```bash
python scripts/evaluate.py --config configs/default.yaml --policy vae_strl --checkpoint checkpoints/vae_strl_seed0.pt --burst ramp --core-perturbation 0.2 --seed 0 --output outputs/eval_ramp.json
```

### Step 5: Run Multi-Policy, Multi-Seed Suite & Plot Results
```bash
python scripts/run_ablations.py --config configs/default.yaml --checkpoint checkpoints/vae_strl_seed0.pt --burst ramp --core-perturbation 0.2 --seeds 0 1 2 --output-dir outputs/suite
python scripts/plot_results.py --input outputs/suite/suite_results.json --output-dir outputs/plots
```

### Step 6: Override Hyperparameters via CLI
```bash
python scripts/train.py --config configs/default.yaml --episodes 20 --override vae.latent_dim=100 cluster.history_window=10 cmdp.alpha_lambda=0.01 vae.spectral_norm=true
```

## Notes on Reproducibility

- **Data availability**: The anonymized code repository, the calibrated emulator, the trace preprocessing scripts, the 10k-step demo trace, and the configuration files are available at `https://github.com/vae-strl-repro/vae-strl/tree/main/vae_strl`.
- **Figure consistency**: Figure 3 of the manuscript shows the single-run Gandiva latency (150 ms), while Table 7 reports the five-seed mean (165 ms). Both are generated by `scripts/plot_results.py` from the JSON logs; the five-seed mean is computed by `scripts/run_ablations.py`.
- **Emulator scope**: The `SpatioTemporalClusterEnv` emulator is calibrated against a 16-GPU (A100/V100) testbed. The Lipschitz constants and the contraction product (γ Lp Lg) are verified on this calibrated emulator only; they are not claimed as certificates for a production 500-node cluster (see Section 3.6.1 of the manuscript).
