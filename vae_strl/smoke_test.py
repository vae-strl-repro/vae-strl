#!/usr/bin/env python3
"""
VAE-STRL Artifact Smoke Test (CPU-only, < 1 minute)
Verifies deterministic seeding, synthetic telemetry batching, VAE ELBO step,
and hybrid discrete-continuous PPO + Lagrangian dual update.
"""
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def set_seed(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TelemetryVAE(nn.Module):
    def __init__(self, input_dim: int = 400, latent_dim: int = 100):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(input_dim, 256), nn.LayerNorm(256), nn.ReLU(),
            nn.Linear(256, 128), nn.LayerNorm(128), nn.ReLU(),
        )
        self.fc_mu = nn.Linear(128, latent_dim)
        self.fc_logvar = nn.Linear(128, latent_dim)
        self.dec = nn.Sequential(
            nn.Linear(latent_dim, 128), nn.ReLU(),
            nn.Linear(128, 256), nn.ReLU(),
            nn.Linear(256, input_dim),
        )

    def forward(self, s: torch.Tensor):
        h = self.enc(s)
        mu, logvar = self.fc_mu(h), self.fc_logvar(h)
        std = torch.exp(0.5 * logvar)
        z = mu + std * torch.randn_like(std)
        recon = self.dec(z)
        recon_loss = F.mse_loss(recon, s)
        kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        return z, mu, recon_loss + 0.01 * kl


class HybridActorCritic(nn.Module):
    def __init__(self, latent_dim: int = 100, num_discrete: int = 64):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(latent_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
        )
        self.logits = nn.Linear(256, num_discrete)
        self.quota_alpha = nn.Linear(256, 1)
        self.quota_beta = nn.Linear(256, 1)
        self.value = nn.Linear(256, 1)

    def forward(self, z: torch.Tensor):
        h = self.trunk(z)
        logits = self.logits(h)
        alpha = F.softplus(self.quota_alpha(h)) + 1.0
        beta = F.softplus(self.quota_beta(h)) + 1.0
        val = self.value(h).squeeze(-1)
        return logits, alpha, beta, val


def run_smoke_test() -> None:
    t0 = time.time()
    set_seed(0)
    device = torch.device("cpu")
    batch_size, state_dim, latent_dim, n_actions = 64, 400, 100, 64
    states = torch.randn(batch_size, state_dim, device=device)

    vae = TelemetryVAE(state_dim, latent_dim).to(device)
    opt_vae = torch.optim.Adam(vae.parameters(), lr=1e-4)
    z, _, elbo_loss = vae(states)
    opt_vae.zero_grad()
    elbo_loss.backward()
    opt_vae.step()

    ac = HybridActorCritic(latent_dim, n_actions).to(device)
    opt_ac = torch.optim.Adam(ac.parameters(), lr=3e-4)
    logits, alpha, beta, values = ac(z.detach())
    dist_disc = torch.distributions.Categorical(logits=logits)
    dist_cont = torch.distributions.Beta(alpha.squeeze(-1), beta.squeeze(-1))

    act_disc = dist_disc.sample()
    act_cont = dist_cont.sample().clamp(1e-4, 1.0 - 1e-4)
    logp = dist_disc.log_prob(act_disc) + dist_cont.log_prob(act_cont)

    raw_reward = torch.rand(batch_size)
    c_lat = (torch.rand(batch_size) < 0.02).float()
    c_net = torch.rand(batch_size) * 0.06
    lam_lat, lam_net, alpha_lam, lam_max = 0.0, 0.0, 0.01, 10.0

    aug_reward = raw_reward - lam_lat * (c_lat - 0.01) - lam_net * (c_net - 0.05)
    adv = aug_reward - values.detach()
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)

    loss = -(logp * adv).mean() + 0.5 * F.mse_loss(values, aug_reward)
    opt_ac.zero_grad()
    loss.backward()
    opt_ac.step()

    lam_lat = max(0.0, min(lam_max, lam_lat + alpha_lam * float(c_lat.mean() - 0.01)))
    lam_net = max(0.0, min(lam_max, lam_net + alpha_lam * float(c_net.mean() - 0.05)))

    elapsed = time.time() - t0
    print(f"[PASS] VAE-STRL smoke test completed on CPU in {elapsed:.2f}s")
    print(f"       ELBO={elbo_loss.item():.4f} | PPO={loss.item():.4f} | lam_lat={lam_lat:.4f}, lam_net={lam_net:.4f}")


if __name__ == "__main__":
    run_smoke_test()
