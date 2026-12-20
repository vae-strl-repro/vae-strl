import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vae_strl.models import VAECompressor, DeterministicAutoencoder, ActorCritic
from vae_strl.cmdp_env import SpatioTemporalClusterEnv, BurstSpec
from vae_strl.agent import VAEStRLAgent, AgentConfig
from vae_strl.baselines import build_baseline_policy
from vae_strl.metrics import aggregate_seed_runs


def test_vae_and_actor_critic_shapes():
    state_dim = 64
    latent_dim = 16
    vae = VAECompressor(state_dim=state_dim, latent_dim=latent_dim, encoder_hidden=[32], decoder_hidden=[32], use_spectral_norm=True)
    x = torch.randn(4, state_dim)
    recon, mu, logvar, z = vae(x, deterministic=False)
    assert recon.shape == (4, state_dim)
    assert mu.shape == (4, latent_dim)
    assert logvar.shape == (4, latent_dim)
    assert z.shape == (4, latent_dim)

    loss, rec_l, kl_l = vae.elbo_loss(x)
    assert torch.isfinite(loss) and torch.isfinite(rec_l) and torch.isfinite(kl_l)

    dae = DeterministicAutoencoder(state_dim=state_dim, latent_dim=latent_dim, encoder_hidden=[32], decoder_hidden=[32])
    d_recon, d_z = dae(x)
    assert d_recon.shape == (4, state_dim) and d_z.shape == (4, latent_dim)

    ac = ActorCritic(latent_dim=latent_dim, num_discrete_actions=10, actor_hidden=[32], critic_hidden=[32])
    a_disc, a_cont, lp, ent, val = ac.act(z, deterministic=False)
    assert a_disc.shape == (4,) and a_cont.shape == (4,)
    assert torch.all((a_cont >= 0.0) & (a_cont <= 1.0))
    ev_lp, ev_ent, ev_val = ac.evaluate_actions(z, a_disc, a_cont)
    assert ev_lp.shape == (4,) and ev_ent.shape == (4,) and ev_val.shape == (4,)


def test_env_step_and_baselines():
    env = SpatioTemporalClusterEnv(num_nodes=20, state_dim=120, episode_length=5, seed=0)
    s = env.reset(burst_spec=BurstSpec(profile="ramp", seed=0), seed=0)
    assert s.shape == (120,)
    for name in ["least_loaded", "round_robin", "burst_guard", "random"]:
        pol = build_baseline_policy(name, num_discrete_actions=10, seed=0)
        act = pol.act(s)
        nxt, rew, done, info = env.step(act)
        assert nxt.shape == (120,)
        assert isinstance(rew, float)
        assert "c_lat" in info and "c_net" in info and "p99_latency_ms" in info


def test_agent_update_and_metrics():
    device = torch.device("cpu")
    vae = VAECompressor(state_dim=64, latent_dim=12, encoder_hidden=[32], decoder_hidden=[32])
    ac = ActorCritic(latent_dim=12, num_discrete_actions=8, actor_hidden=[32], critic_hidden=[32])
    agent = VAEStRLAgent(vae, ac, AgentConfig(ppo_epochs=2, ppo_batch_size=8), device)
    s = np.random.randn(64).astype(np.float32)
    act, z_t, lp, val, disc_v = agent.select_action(s, deterministic=False)
    assert isinstance(act[0], int) and 0.0 <= act[1] <= 1.0

    traj = {
        "z": np.random.randn(8, 12).astype(np.float32),
        "a_disc": np.zeros(8, dtype=np.float32),
        "a_cont": np.full(8, 0.5, dtype=np.float32),
        "log_prob": np.full(8, lp, dtype=np.float32),
        "reward": np.ones(8, dtype=np.float32),
        "c_lat": np.full(8, 0.02, dtype=np.float32),
        "c_net": np.full(8, 0.01, dtype=np.float32),
        "value": np.full(8, val, dtype=np.float32),
        "last_value": val,
    }
    res = agent.update_policy_and_multipliers(traj)
    assert "mean_reward" in res and "lambda_lat" in res

    agg = aggregate_seed_runs([{"mean_reward": 0.5}, {"mean_reward": 0.7}])
    assert np.isclose(agg["mean_reward"]["mean"], 0.6)


def test_hardware_action_masking():
    env = SpatioTemporalClusterEnv(num_nodes=4, state_dim=100, profiles_per_gpu=4, seed=0)
    env.reset(seed=0)
    env.is_a100_node = np.array([True, False, True, False])
    env.queue_load = np.array([0.8, 0.8, 0.1, 0.1], dtype=np.float32)
    mask = env.get_action_mask(16)
    assert mask.shape == (16,)
    # Node 1 (index 4..7, V100 with high queue_load=0.8) must mask profile index 3 (action index 7)
    assert mask[4] and mask[5] and mask[6] and (not mask[7])
    # Node 3 (index 12..15, V100 with low queue_load=0.1) allows profile index 3 (action index 15)
    assert mask[15]


def test_eq8_hinge_penalty_in_dual_update():
    device = torch.device("cpu")
    vae = VAECompressor(state_dim=16, latent_dim=4, encoder_hidden=[8], decoder_hidden=[8])
    ac = ActorCritic(latent_dim=4, num_discrete_actions=4, actor_hidden=[8], critic_hidden=[8])
    cfg = AgentConfig(d_lat=0.01, d_net=0.05, eta_lambda=0.01, ppo_epochs=1, ppo_batch_size=4)
    agent = VAEStRLAgent(vae, ac, cfg, device)
    agent.lambda_lat = 2.0
    agent.lambda_net = 1.0
    traj = {
        "z": np.zeros((4, 4), dtype=np.float32),
        "a_disc": np.zeros(4, dtype=np.float32),
        "a_cont": np.full(4, 0.5, dtype=np.float32),
        "log_prob": np.full(4, -1.0, dtype=np.float32),
        "reward": np.ones(4, dtype=np.float32),
        "c_lat": np.array([0.0, 0.005, 0.01, 0.0], dtype=np.float32),
        "c_net": np.array([0.0, 0.02, 0.05, 0.0], dtype=np.float32),
        "value": np.zeros(4, dtype=np.float32),
        "last_value": 0.0,
    }
    res = agent.update_policy_and_multipliers(traj)
    # Since all c_lat <= d_lat and c_net <= d_net, multipliers must not increase
    assert res["lambda_lat"] <= 2.0 + 1e-9
    assert res["lambda_net"] <= 1.0 + 1e-9
