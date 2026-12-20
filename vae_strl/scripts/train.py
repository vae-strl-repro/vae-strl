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


def parse_overrides(override_list):
    overrides = {}
    for item in override_list or []:
        if "=" in item:
            k, v = item.split("=", 1)
            try:
                parsed_v = yaml.safe_load(v)
            except Exception:
                parsed_v = v
            overrides[k.strip()] = parsed_v
    return overrides


def main() -> None:
    parser = argparse.ArgumentParser(description="Train VAE-STRL scheduler.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--trace", type=str, default="")
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--save-dir", type=str, default="checkpoints")
    parser.add_argument("--log-json", type=str, default="")
    parser.add_argument("--override", nargs="*", default=[])
    parser.add_argument("--smoke", action="store_true", help="Run a fast CPU smoke test (2 episodes, compact dims).")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    overrides = parse_overrides(args.override)
    for k, v in overrides.items():
        parts = k.split(".")
        if len(parts) == 2 and parts[0] in cfg and isinstance(cfg[parts[0]], dict) and parts[1] in cfg[parts[0]]:
            cfg[parts[0]][parts[1]] = v

    if "cluster.num_nodes" in overrides and "cluster.state_dim" not in overrides:
        cfg["cluster"]["state_dim"] = int(cfg["cluster"]["num_nodes"]) * 25

    seed = args.seed if args.seed is not None else int(cfg["seed"])

    # Compact dimensions for fast CPU smoke test
    if args.smoke:
        cfg["cluster"]["num_nodes"] = 16
        cfg["cluster"]["state_dim"] = 128
        cfg["vae"]["latent_dim"] = 16
        cfg["vae"]["encoder_hidden"] = [64, 32]
        cfg["vae"]["decoder_hidden"] = [32, 64]
        cfg["vae"]["pretrain_epochs"] = 1
        cfg["ppo"]["actor_hidden"] = [64]
        cfg["ppo"]["critic_hidden"] = [64]
        cfg["ppo"]["update_epochs"] = 2
        cfg["ppo"]["batch_size"] = 32
        cfg["ppo"]["episode_length"] = 6
        max_episodes = args.episodes if args.episodes is not None else 2
    else:
        max_episodes = args.episodes if args.episodes is not None else int(cfg["ppo"]["max_episodes"])

    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    trace_rates = None
    if args.trace and os.path.exists(args.trace):
        data = np.load(args.trace)
        if "train_arrival_rate_factor" in data:
            trace_rates = data["train_arrival_rate_factor"]
        else:
            trace_rates = data["arrival_rate_factor"]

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
        burst_spec=BurstSpec(seed=seed),
        trace_rates=trace_rates,
        seed=seed,
    )

    vae = VAECompressor(
        state_dim=int(cfg["cluster"]["state_dim"]),
        latent_dim=int(cfg["vae"]["latent_dim"]),
        encoder_hidden=cfg["vae"]["encoder_hidden"],
        decoder_hidden=cfg["vae"]["decoder_hidden"],
        use_spectral_norm=bool(cfg["vae"].get("spectral_norm", False)),
        spectral_bound=float(cfg["vae"].get("spectral_bound_c", 1.0)),
    )
    num_disc_actions = min(100, int(cfg["cluster"]["num_nodes"]))
    ac = ActorCritic(
        latent_dim=int(cfg["vae"]["latent_dim"]),
        num_discrete_actions=num_disc_actions,
        actor_hidden=cfg["ppo"]["actor_hidden"],
        critic_hidden=cfg["ppo"]["critic_hidden"],
    )
    agent_cfg = AgentConfig(
        d_lat=float(cfg["cmdp"]["d_lat"]),
        d_net=float(cfg["cmdp"]["d_net"]),
        eta_lambda=float(cfg["cmdp"].get("eta_lambda", cfg["cmdp"].get("alpha_lambda", 0.01))),
        alpha_lambda=float(cfg["cmdp"].get("alpha_lambda", cfg["cmdp"].get("eta_lambda", 0.01))),
        lambda_max=float(cfg["cmdp"]["lambda_max"]),
        gamma=float(cfg["ppo"]["gamma"]),
        gae_lambda=float(cfg["ppo"]["gae_lambda"]),
        clip_epsilon=float(cfg["ppo"]["clip_epsilon"]),
        ppo_lr=float(cfg["ppo"]["lr"]),
        vae_lr=float(cfg["vae"]["lr"]),
        ppo_epochs=int(cfg["ppo"]["update_epochs"]),
        ppo_batch_size=int(cfg["ppo"]["batch_size"]),
        vae_batch_size=int(cfg["vae"]["batch_size"]),
        finetune_epochs=int(cfg["vae"]["finetune_epochs"]),
        entropy_coef=float(cfg["ppo"]["entropy_coef"]),
    )
    agent = VAEStRLAgent(vae, ac, agent_cfg, device)

    hist_states = []
    s_init = env.reset(seed=seed)
    hist_states.append(s_init)
    for _ in range(min(300, int(cfg["ppo"]["episode_length"]) * 5)):
        nxt, _, done, _ = env.step((0, 0.5))
        hist_states.append(nxt)
        if done:
            env.reset(seed=seed)
    agent.train_vae_on_states(np.array(hist_states, dtype=np.float32), epochs=int(cfg["vae"]["pretrain_epochs"]))

    replay_states = []
    history_log = []
    k_ft = int(cfg["vae"]["finetune_interval_episodes"])

    for ep in range(1, max_episodes + 1):
        state = env.reset(seed=seed + ep)
        z_list, disc_list, cont_list, lp_list, rew_list, clat_list, cnet_list, val_list, mask_list = (
            [], [], [], [], [], [], [], [], []
        )
        for _ in range(int(cfg["ppo"]["episode_length"])):
            replay_states.append(state)
            action_mask = env.get_action_mask(num_disc_actions)
            action_tuple, z_t, lp, val, a_disc_val = agent.select_action(state, deterministic=False, action_mask=action_mask)
            next_state, rew, done, info = env.step(action_tuple)

            z_list.append(z_t.cpu().numpy())
            disc_list.append(a_disc_val)
            cont_list.append(action_tuple[1])
            lp_list.append(lp)
            rew_list.append(rew)
            clat_list.append(info["c_lat"])
            cnet_list.append(info["c_net"])
            val_list.append(val)
            mask_list.append(action_mask)
            state = next_state
            if done:
                break

        last_val = float(agent.ac.get_value(agent.encode_state(state, deterministic=False).unsqueeze(0)).item())
        traj = {
            "z": np.array(z_list, dtype=np.float32),
            "a_disc": np.array(disc_list, dtype=np.float32),
            "a_cont": np.array(cont_list, dtype=np.float32),
            "log_prob": np.array(lp_list, dtype=np.float32),
            "reward": np.array(rew_list, dtype=np.float32),
            "c_lat": np.array(clat_list, dtype=np.float32),
            "c_net": np.array(cnet_list, dtype=np.float32),
            "value": np.array(val_list, dtype=np.float32),
            "last_value": last_val,
            "action_mask": np.array(mask_list, dtype=bool),
        }
        metrics = agent.update_policy_and_multipliers(traj)
        metrics["episode"] = ep
        history_log.append(metrics)

        if k_ft > 0 and ep % k_ft == 0:
            recent_raw = np.array(replay_states[-4096:], dtype=np.float32)
            agent.train_vae_on_states(recent_raw, epochs=agent_cfg.finetune_epochs)

        if ep == 1 or ep % 25 == 0 or ep == max_episodes:
            print(
                f"Episode {ep}/{max_episodes} | Reward={metrics['mean_reward']:.4f} | "
                f"C_lat={metrics['mean_c_lat']:.4f} | C_net={metrics['mean_c_net']:.4f} | "
                f"lambda_lat={metrics['lambda_lat']:.3f}"
            )

    os.makedirs(args.save_dir, exist_ok=True)
    ckpt_path = os.path.join(args.save_dir, f"vae_strl_seed{seed}.pt")
    torch.save({"vae": vae.state_dict(), "actor_critic": ac.state_dict(), "config": cfg}, ckpt_path)
    print(f"Saved checkpoint to {ckpt_path}")

    if args.log_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.log_json)), exist_ok=True)
        with open(args.log_json, "w", encoding="utf-8") as f:
            json.dump({"seed": seed, "episodes": history_log}, f, indent=2)


if __name__ == "__main__":
    main()