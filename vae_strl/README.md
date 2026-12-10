# VAE-STRL Code Package (v2 Complete Edition)

Reference implementation for **VAE-STRL: Spatio-Temporal Constrained Reinforcement Learning with Variational State Compression for Heterogeneous GPU Clusters**.

## Repository Layout

```text
vae_strl_v2/
├── configs/
│   └── default.yaml              # Default cluster, VAE, PPO, CMDP, and burst evaluation config
├── data/
│   └── preprocess_traces.py      # Trace CSV loader & synthetic arrival-rate generator (.npz)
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

## Quick Start

### Step 1: Run Unit Tests (Smoke Check)
```bash
pytest -q
```

### Step 2: Preprocess or Synthesize Trace Data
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
