from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .models import VAECompressor, ActorCritic


@dataclass
class AgentConfig:
    d_lat: float = 0.01
    d_net: float = 0.05
    alpha_lambda: float = 0.01
    lambda_max: float = 10.0
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    ppo_lr: float = 3e-4
    vae_lr: float = 1e-4
    ppo_epochs: int = 10
    ppo_batch_size: int = 4096
    vae_batch_size: int = 256
    finetune_epochs: int = 5
    entropy_coef: float = 0.01
    use_lagrangian: bool = True
    fixed_lambda_lat: float = 0.0
    fixed_lambda_net: float = 0.0


class VAEStRLAgent:
    """Latent-space Lagrangian PPO scheduler with periodic VAE fine-tuning."""

    def __init__(
        self,
        vae: VAECompressor,
        actor_critic: ActorCritic,
        config: AgentConfig,
        device: torch.device,
    ) -> None:
        self.vae = vae.to(device)
        self.ac = actor_critic.to(device)
        self.cfg = config
        self.device = device

        self.vae_optimizer = torch.optim.Adam(self.vae.parameters(), lr=self.cfg.vae_lr)
        self.ac_optimizer = torch.optim.Adam(self.ac.parameters(), lr=self.cfg.ppo_lr)

        self.lambda_lat = float(config.fixed_lambda_lat) if not config.use_lagrangian else 0.0
        self.lambda_net = float(config.fixed_lambda_net) if not config.use_lagrangian else 0.0

    def encode_state(self, state: np.ndarray, deterministic: bool = False) -> torch.Tensor:
        s_t = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        single = s_t.ndim == 1
        if single:
            s_t = s_t.unsqueeze(0)
        with torch.no_grad():
            mu, logvar = self.vae.encode(s_t)
            z = self.vae.reparameterize(mu, logvar, deterministic=deterministic)
        return z.squeeze(0) if single else z

    def select_action(
        self, state: np.ndarray, deterministic: bool = False
    ) -> Tuple[Tuple[int, float], torch.Tensor, float, float, float]:
        z_t = self.encode_state(state, deterministic=deterministic)
        with torch.no_grad():
            a_disc, a_cont, log_prob, _, value = self.ac.act(z_t.unsqueeze(0), deterministic=deterministic)
        action_tuple = (int(a_disc.item()), float(a_cont.item()))
        return (
            action_tuple,
            z_t.detach(),
            float(log_prob.item()),
            float(value.item()),
            float(a_disc.item()),
        )

    def compute_gae(
        self,
        aug_rewards: np.ndarray,
        values: np.ndarray,
        last_value: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        n = len(aug_rewards)
        advantages = np.zeros(n, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(n)):
            next_val = last_value if t == n - 1 else values[t + 1]
            delta = aug_rewards[t] + self.cfg.gamma * next_val - values[t]
            gae = delta + self.cfg.gamma * self.cfg.gae_lambda * gae
            advantages[t] = gae
        returns = advantages + values
        return advantages, returns

    def update_policy_and_multipliers(self, trajectory: Dict[str, np.ndarray]) -> Dict[str, float]:
        z_arr = trajectory["z"]
        a_disc_arr = trajectory["a_disc"].astype(np.int64)
        a_cont_arr = trajectory["a_cont"].astype(np.float32)
        old_log_probs = trajectory["log_prob"].astype(np.float32)
        rewards = trajectory["reward"].astype(np.float32)
        c_lat = trajectory["c_lat"].astype(np.float32)
        c_net = trajectory["c_net"].astype(np.float32)
        values = trajectory["value"].astype(np.float32)
        last_value = float(trajectory["last_value"])

        aug_rewards = (
            rewards
            - self.lambda_lat * (c_lat - self.cfg.d_lat)
            - self.lambda_net * (c_net - self.cfg.d_net)
        ).astype(np.float32)

        advantages, returns = self.compute_gae(aug_rewards, values, last_value)
        adv_norm = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        z_tensor = torch.as_tensor(z_arr, dtype=torch.float32, device=self.device)
        disc_tensor = torch.as_tensor(a_disc_arr, dtype=torch.long, device=self.device)
        cont_tensor = torch.as_tensor(a_cont_arr, dtype=torch.float32, device=self.device)
        old_lp_tensor = torch.as_tensor(old_log_probs, dtype=torch.float32, device=self.device)
        adv_tensor = torch.as_tensor(adv_norm, dtype=torch.float32, device=self.device)
        ret_tensor = torch.as_tensor(returns, dtype=torch.float32, device=self.device)

        total_samples = z_tensor.shape[0]
        batch_size = min(self.cfg.ppo_batch_size, total_samples)

        for _ in range(self.cfg.ppo_epochs):
            perm = torch.randperm(total_samples, device=self.device)
            for start in range(0, total_samples, batch_size):
                idx = perm[start : start + batch_size]
                new_lp, entropy, new_val = self.ac.evaluate_actions(
                    z_tensor[idx], disc_tensor[idx], cont_tensor[idx]
                )
                ratio = torch.exp(new_lp - old_lp_tensor[idx])
                surr1 = ratio * adv_tensor[idx]
                surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_epsilon, 1.0 + self.cfg.clip_epsilon) * adv_tensor[idx]
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = F.mse_loss(new_val, ret_tensor[idx])
                loss = policy_loss + 0.5 * value_loss - self.cfg.entropy_coef * entropy.mean()

                self.ac_optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.ac.parameters(), max_norm=0.5)
                self.ac_optimizer.step()

        mean_c_lat = float(np.mean(c_lat))
        mean_c_net = float(np.mean(c_net))
        if self.cfg.use_lagrangian:
            self.lambda_lat = float(
                np.clip(self.lambda_lat + self.cfg.alpha_lambda * (mean_c_lat - self.cfg.d_lat), 0.0, self.cfg.lambda_max)
            )
            self.lambda_net = float(
                np.clip(self.lambda_net + self.cfg.alpha_lambda * (mean_c_net - self.cfg.d_net), 0.0, self.cfg.lambda_max)
            )

        return {
            "mean_reward": float(np.mean(rewards)),
            "mean_c_lat": mean_c_lat,
            "mean_c_net": mean_c_net,
            "lambda_lat": self.lambda_lat,
            "lambda_net": self.lambda_net,
        }

    def train_vae_on_states(self, raw_states: np.ndarray, epochs: int = 5) -> Tuple[float, float]:
        if len(raw_states) == 0:
            return 0.0, 0.0
        dataset = torch.as_tensor(raw_states, dtype=torch.float32, device=self.device)
        n = dataset.shape[0]
        bs = min(self.cfg.vae_batch_size, n)
        last_rec, last_kl = 0.0, 0.0
        for _ in range(epochs):
            perm = torch.randperm(n, device=self.device)
            for start in range(0, n, bs):
                idx = perm[start : start + bs]
                loss, rec_l, kl_l = self.vae.elbo_loss(dataset[idx])
                self.vae_optimizer.zero_grad()
                loss.backward()
                self.vae_optimizer.step()
                last_rec = float(rec_l.item())
                last_kl = float(kl_l.item())
        return last_rec, last_kl
