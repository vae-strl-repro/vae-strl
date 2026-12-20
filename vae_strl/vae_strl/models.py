from typing import List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Beta
from torch.nn.utils.parametrizations import spectral_norm


def _maybe_sn(layer: nn.Module, enabled: bool, bound: float = 1.0) -> nn.Module:
    if not enabled:
        return layer
    sn_layer = spectral_norm(layer)
    with torch.no_grad():
        if hasattr(sn_layer, "weight_orig") and hasattr(sn_layer, "weight_u") and hasattr(sn_layer, "weight_v"):
            u = sn_layer.weight_u
            v = sn_layer.weight_v
            w = sn_layer.weight_orig
            sigma = torch.dot(u, torch.mv(w, v))
            if sigma > bound and sigma > 0:
                w.mul_(bound / sigma)
    return sn_layer


class VAECompressor(nn.Module):
    """Variational AutoEncoder compressing high-dimensional cluster telemetry into latent z_t."""

    def __init__(
        self,
        state_dim: int,
        latent_dim: int = 100,
        encoder_hidden: List[int] = None,
        decoder_hidden: List[int] = None,
        use_spectral_norm: bool = False,
        spectral_bound: float = 1.0,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.latent_dim = latent_dim
        self.use_spectral_norm = use_spectral_norm
        self.spectral_bound = spectral_bound

        enc_dims = encoder_hidden or [2048, 512, 256]
        dec_dims = decoder_hidden or [256, 512, 2048]

        enc_layers: List[nn.Module] = []
        in_d = state_dim
        for h in enc_dims:
            enc_layers.append(_maybe_sn(nn.Linear(in_d, h), use_spectral_norm, spectral_bound))
            if not use_spectral_norm:
                enc_layers.append(nn.LayerNorm(h, eps=1e-5))
            enc_layers.append(nn.ReLU())
            in_d = h
        self.encoder_trunk = nn.Sequential(*enc_layers)
        self.fc_mu = _maybe_sn(nn.Linear(in_d, latent_dim), use_spectral_norm, spectral_bound)
        self.fc_logvar = _maybe_sn(nn.Linear(in_d, latent_dim), use_spectral_norm, spectral_bound)

        dec_layers: List[nn.Module] = []
        in_d = latent_dim
        for h in dec_dims:
            dec_layers.append(_maybe_sn(nn.Linear(in_d, h), use_spectral_norm, spectral_bound))
            if not use_spectral_norm:
                dec_layers.append(nn.LayerNorm(h, eps=1e-5))
            dec_layers.append(nn.ReLU())
            in_d = h
        dec_layers.append(_maybe_sn(nn.Linear(in_d, state_dim), use_spectral_norm, spectral_bound))
        self.decoder_net = nn.Sequential(*dec_layers)

    def encode(self, s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder_trunk(s)
        mu = self.fc_mu(h)
        logvar = torch.clamp(self.fc_logvar(h), min=-10.0, max=10.0)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        if deterministic:
            return mu
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + std * eps

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder_net(z)

    def forward(self, s: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(s)
        z = self.reparameterize(mu, logvar, deterministic=deterministic)
        recon = self.decode(z)
        return recon, mu, logvar, z

    def elbo_loss(self, s: torch.Tensor, beta_kl: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        recon, mu, logvar, _ = self.forward(s, deterministic=False)
        recon_loss = F.mse_loss(recon, s, reduction="mean") * self.state_dim
        kl_per_sample = -0.5 * torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=-1)
        kl_loss = kl_per_sample.mean()
        total_loss = recon_loss + beta_kl * kl_loss
        return total_loss, recon_loss.detach(), kl_loss.detach()


class DeterministicAutoencoder(nn.Module):
    """Deterministic Autoencoder baseline for ablation against variational compression."""

    def __init__(
        self,
        state_dim: int,
        latent_dim: int = 100,
        encoder_hidden: List[int] = None,
        decoder_hidden: List[int] = None,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.latent_dim = latent_dim
        enc_dims = encoder_hidden or [2048, 512, 256]
        dec_dims = decoder_hidden or [256, 512, 2048]

        enc_layers: List[nn.Module] = []
        in_d = state_dim
        for h in enc_dims:
            enc_layers.append(nn.Linear(in_d, h))
            enc_layers.append(nn.LayerNorm(h, eps=1e-5))
            enc_layers.append(nn.ReLU())
            in_d = h
        enc_layers.append(nn.Linear(in_d, latent_dim))
        self.encoder = nn.Sequential(*enc_layers)

        dec_layers: List[nn.Module] = []
        in_d = latent_dim
        for h in dec_dims:
            dec_layers.append(nn.Linear(in_d, h))
            dec_layers.append(nn.LayerNorm(h, eps=1e-5))
            dec_layers.append(nn.ReLU())
            in_d = h
        dec_layers.append(nn.Linear(in_d, state_dim))
        self.decoder = nn.Sequential(*dec_layers)

    def encode(self, s: torch.Tensor) -> torch.Tensor:
        return self.encoder(s)

    def forward(self, s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(s)
        recon = self.decoder(z)
        return recon, z


class ActorCritic(nn.Module):
    """Hybrid discrete (hardware-masked profile/node) + continuous (quota r in [0, 1]) actor and augmented critic."""

    def __init__(
        self,
        latent_dim: int = 100,
        num_discrete_actions: int = 100,
        actor_hidden: List[int] = None,
        critic_hidden: List[int] = None,
    ) -> None:
        super().__init__()
        self.num_discrete_actions = num_discrete_actions
        a_dims = actor_hidden or [256, 256]
        c_dims = critic_hidden or [256, 256]

        a_layers: List[nn.Module] = []
        in_d = latent_dim
        for h in a_dims:
            a_layers.append(nn.Linear(in_d, h))
            a_layers.append(nn.ReLU())
            in_d = h
        self.actor_trunk = nn.Sequential(*a_layers)
        self.discrete_head = nn.Linear(in_d, num_discrete_actions)
        self.beta_alpha_head = nn.Linear(in_d, 1)
        self.beta_beta_head = nn.Linear(in_d, 1)

        c_layers: List[nn.Module] = []
        in_c = latent_dim
        for h in c_dims:
            c_layers.append(nn.Linear(in_c, h))
            c_layers.append(nn.ReLU())
            in_c = h
        self.critic_trunk = nn.Sequential(*c_layers)
        self.value_head = nn.Linear(in_c, 1)

    def _masked_logits(self, h: torch.Tensor, action_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        logits = self.discrete_head(h)
        if action_mask is not None:
            mask_bool = action_mask.to(device=logits.device, dtype=torch.bool)
            if mask_bool.ndim == 1:
                mask_bool = mask_bool.unsqueeze(0).expand_as(logits)
            # Ensure at least one valid action per row
            has_valid = mask_bool.any(dim=-1, keepdim=True)
            safe_mask = torch.where(has_valid, mask_bool, torch.ones_like(mask_bool))
            logits = torch.where(safe_mask, logits, torch.tensor(-1e9, device=logits.device, dtype=logits.dtype))
        return logits

    def _beta_params(self, trunk_out: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        alpha = F.softplus(self.beta_alpha_head(trunk_out)).squeeze(-1) + 1.0
        beta = F.softplus(self.beta_beta_head(trunk_out)).squeeze(-1) + 1.0
        return alpha, beta

    def get_value(self, z: torch.Tensor) -> torch.Tensor:
        return self.value_head(self.critic_trunk(z)).squeeze(-1)

    def act(
        self,
        z: torch.Tensor,
        deterministic: bool = False,
        action_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.actor_trunk(z)
        logits = self._masked_logits(h, action_mask=action_mask)
        cat_dist = Categorical(logits=logits)
        if deterministic:
            a_disc = torch.argmax(logits, dim=-1)
        else:
            a_disc = cat_dist.sample()

        alpha, beta = self._beta_params(h)
        beta_dist = Beta(alpha, beta)
        if deterministic:
            a_cont = torch.clamp((alpha - 1.0) / torch.clamp(alpha + beta - 2.0, min=1e-3), 1e-4, 1.0 - 1e-4)
        else:
            a_cont = torch.clamp(beta_dist.sample(), 1e-4, 1.0 - 1e-4)

        log_prob = cat_dist.log_prob(a_disc) + beta_dist.log_prob(a_cont)
        entropy = cat_dist.entropy() + beta_dist.entropy()
        value = self.get_value(z)
        return a_disc, a_cont, log_prob, entropy, value

    def evaluate_actions(
        self,
        z: torch.Tensor,
        a_disc: torch.Tensor,
        a_cont: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.actor_trunk(z)
        logits = self._masked_logits(h, action_mask=action_mask)
        cat_dist = Categorical(logits=logits)
        alpha, beta = self._beta_params(h)
        beta_dist = Beta(alpha, beta)
        a_cont_clamped = torch.clamp(a_cont, 1e-4, 1.0 - 1e-4)
        log_prob = cat_dist.log_prob(a_disc) + beta_dist.log_prob(a_cont_clamped)
        entropy = cat_dist.entropy() + beta_dist.entropy()
        value = self.get_value(z)
        return log_prob, entropy, value
