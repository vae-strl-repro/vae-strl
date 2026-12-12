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
