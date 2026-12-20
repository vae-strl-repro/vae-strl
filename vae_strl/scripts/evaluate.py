import argparse
import json
import os
import sys
import yaml
import numpy as np
import torch

# Ensure vae_strl package is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vae_strl.models import VAECompressor, ActorCritic
from vae_strl.cmdp_env import SpatioTemporalClusterEnv, BurstSpec
from vae_strl.agent import VAEStRLAgent, AgentConfig
from vae_strl.baselines import build_baseline_policy
from vae_strl.metrics import compute_episode_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained VAE-STRL or baseline policy.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--policy", type=str, default="vae_strl", choices=["vae_strl", "least_loaded", "round_robin", "burst_guard", "random"])
    parser.add_argument("--burst", type=str, default="ramp", choices=["ramp", "step", "double_peak", "sustained"])
    parser.add_argument("--core-perturbation", type=float, default=0.0, help="Additional core-link queueing factor.")
    parser.add_argument("--trace", type=str, default="")
    parser.add_argument("--testbed", action="store_true", help="Evaluate at 16-GPU physical testbed scale.")
    parser.add_argument("--emulator-500", "--emulator_500", dest="emulator_500", action="store_true", help="Evaluate at 500-GPU emulator scale.")
    parser.add_argument("--output", type=str, default="eval_results.json")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke", action="store_true", help="Run a fast CPU smoke evaluation.")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.testbed:
        cfg["cluster"]["num_nodes"] = 16
        cfg["cluster"]["state_dim"] = 400
    elif args.emulator_500:
        cfg["cluster"]["num_nodes"] = 500
        cfg["cluster"]["state_dim"] = 12500

    # Compact dimensions for fast CPU smoke test (matching train.py)
    if args.smoke:
        cfg["cluster"]["num_nodes"] = 16
        cfg["cluster"]["state_dim"] = 128
        cfg["vae"]["latent_dim"] = 16
        cfg["vae"]["encoder_hidden"] = [64, 32]
        cfg["vae"]["decoder_hidden"] = [32, 64]
        cfg["ppo"]["actor_hidden"] = [64]
        cfg["ppo"]["critic_hidden"] = [64]
        cfg["ppo"]["episode_length"] = 6

    trace_rates = None
    if args.trace and os.path.exists(args.trace):
        tdata = np.load(args.trace)
        trace_rates = tdata["test_arrival_rate_factor"] if "test_arrival_rate_factor" in tdata else tdata["arrival_rate_factor"]

    burst_spec = BurstSpec(profile=args.burst, seed=args.seed)
    env = SpatioTemporalClusterEnv(
        num_nodes=int(cfg["cluster"]["num_nodes"]),
        state_dim=int(cfg["cluster"]["state_dim"]),
        history_window=int(cfg["cluster"]["history_window"]),
        step_interval_sec=float(cfg["cluster"]["step_interval_sec"]),
        episode_length=int(cfg["ppo"]["episode_length"]),
        latency_target_ms=float(cfg["cmdp"]["latency_target_ms"]),
        d_lat=float(cfg["cmdp"]["d_lat"]),
        d_net=float(cfg["cmdp"]["d_net"]),
        eta_1=float(cfg["reward"]["eta_1"]),
        eta_2=float(cfg["reward"]["eta_2"]),
        heterogeneity_sigma=float(cfg["cluster"].get("heterogeneity_sigma", 0.25)),
        bandwidth_capacity_gbps=float(cfg["cluster"].get("bandwidth_capacity_gbps", 100.0)),
        burst_spec=burst_spec,
        trace_rates=trace_rates,
        seed=args.seed,
    )

    num_disc_actions = min(100, int(cfg["cluster"]["num_nodes"]))
    agent = None
    baseline = None

    if args.policy == "vae_strl":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        vae = VAECompressor(
            state_dim=int(cfg["cluster"]["state_dim"]),
            latent_dim=int(cfg["vae"]["latent_dim"]),
            encoder_hidden=cfg["vae"]["encoder_hidden"],
            decoder_hidden=cfg["vae"]["decoder_hidden"],
            use_spectral_norm=bool(cfg["vae"].get("spectral_norm", False)),
            spectral_bound=float(cfg["vae"].get("spectral_bound_c", 1.0)),
        )
        ac = ActorCritic(
            latent_dim=int(cfg["vae"]["latent_dim"]),
            num_discrete_actions=num_disc_actions,
            actor_hidden=cfg["ppo"]["actor_hidden"],
            critic_hidden=cfg["ppo"]["critic_hidden"],
        )
        eta_val = float(cfg["cmdp"].get("eta_lambda", cfg["cmdp"].get("alpha_lambda", 0.01)))
        agent_cfg = AgentConfig(
            d_lat=float(cfg["cmdp"]["d_lat"]),
            d_net=float(cfg["cmdp"]["d_net"]),
            eta_lambda=eta_val,
            alpha_lambda=eta_val,
            lambda_max=float(cfg["cmdp"]["lambda_max"]),
        )
        agent = VAEStRLAgent(vae, ac, agent_cfg, device)
        
        # Load checkpoint if provided
        if args.checkpoint and os.path.exists(args.checkpoint):
            ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
            vae.load_state_dict(ckpt["vae"])
            ac.load_state_dict(ckpt["actor_critic"])
        else:
            print(f"[Warning] Checkpoint not found at {args.checkpoint}. Using random weights.")
    else:
        baseline = build_baseline_policy(args.policy, num_discrete_actions=num_disc_actions, seed=args.seed)

    state = env.reset(burst_spec=burst_spec, seed=args.seed)
    step_records = []
    for t_idx in range(int(cfg["ppo"]["episode_length"])):
        if agent is not None:
            action_mask = env.get_action_mask(num_disc_actions)
            action_tuple, _, _, _, _ = agent.select_action(state, deterministic=True, action_mask=action_mask)
        else:
            action_tuple = baseline.act(state)
        next_state, rew, done, info = env.step(action_tuple)
        rec = dict(info)
        rec["step"] = t_idx
        rec["reward"] = rew
        step_records.append(rec)
        state = next_state
        if done:
            break

    summary = compute_episode_summary(step_records, burst_profile=args.burst, core_perturbation=args.core_perturbation)
    summary["policy"] = args.policy
    summary["seed"] = args.seed

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "steps": step_records}, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()