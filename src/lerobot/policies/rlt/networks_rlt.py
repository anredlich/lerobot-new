"""RLT networks: TD3+BC chunk actor + twin critic over a frozen VLA's reference chunk.

Reuses lerobot's GaussianActorObservationEncoder (shared image+state encoder) and MLP, so
the raw image/state path matches dsrl/SAC. All chunks are in the VLA's NORMALIZED action
space (what predict_action_chunk returns); denormalization happens at execution only.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from lerobot.configs import PolicyFeature
from lerobot.configs.types import FeatureType
from lerobot.policies.gaussian_actor.configuration_gaussian_actor import GaussianActorConfig
from lerobot.policies.gaussian_actor.modeling_gaussian_actor import (
    MLP,
    GaussianActorObservationEncoder,
    orthogonal_init,
)
from lerobot.policies.utils import get_device_from_parameters
from lerobot.utils.constants import ACTION, OBS_STATE

def make_rlt_encoder_config(
    input_features: dict[str, PolicyFeature],
    *,
    latent_dim: int = 256,
    image_encoder_hidden_dim: int = 32,
    freeze_vision_encoder: bool = False,
    device: str = "cuda",
) -> GaussianActorConfig:
    """Config used only to build the shared image+state encoder (DefaultImageEncoder, like dsrl)."""
    cfg = GaussianActorConfig(
        device=device,
        vision_encoder_name=None,                       # DefaultImageEncoder (4-conv CNN)
        freeze_vision_encoder=freeze_vision_encoder,    # False: the critic trains the encoder
        shared_encoder=True,
        latent_dim=latent_dim,
        image_encoder_hidden_dim=image_encoder_hidden_dim,
    )
    cfg.input_features = input_features
    # Only needs ACTION present to pass validate_features; the heads below own the real dims.
    cfg.output_features = {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(1,))}
    return cfg

class ZRLFeatureEncoder(nn.Module):
    """Drop-in for GaussianActorObservationEncoder when encoder_backbone='z_rl'.

    Replaces the raw-image CNN with the frozen RL token: maps z_rl (+ proprio state)
    to a feature of `output_dim`. Matches the encoder interface used by ChunkActor /
    TwinCritic -- forward(obs, cache=None, detach=False) -> [B, output_dim] -- so the
    heads need no change. z_rl is a frozen input (precomputed by ZRLExtractor); only
    these projections train. Proprio is fed separately because the cached prefix is
    image-only, so z_rl carries no joint state.
    """

    def __init__(self, z_dim, state_dim, *, latent_dim=256, z_proj_dim=256,
                 state_proj_dim=64, z_key="z_rl", state_key=OBS_STATE):
        super().__init__()
        self.z_key, self.state_key = z_key, state_key
        self.z_proj = nn.Sequential(nn.Linear(int(z_dim), z_proj_dim), nn.LayerNorm(z_proj_dim), nn.Tanh())
        self.state_proj = nn.Sequential(nn.Linear(int(state_dim), state_proj_dim), nn.LayerNorm(state_proj_dim), nn.Tanh())
        self.combine = nn.Sequential(nn.Linear(z_proj_dim + state_proj_dim, latent_dim), nn.LayerNorm(latent_dim), nn.Tanh())
        self.output_dim = int(latent_dim)

    def forward(self, obs, cache=None, detach: bool = False):
        z = obs[self.z_key].reshape(obs[self.z_key].shape[0], -1)   # [B, num_rl_tokens*embed_dim]
        s = obs[self.state_key]
        feat = self.combine(torch.cat([self.z_proj(z), self.state_proj(s)], dim=-1))
        return feat.detach() if detach else feat

class ChunkActor(nn.Module):
    """Fixed-std Gaussian over a (C, action_dim) chunk, conditioned on the reference chunk."""

    def __init__(
        self,
        encoder: GaussianActorObservationEncoder,
        *,
        chunk_len: int,
        action_dim: int,
        hidden_dims: list[int],
        ref_embed_dim: int = 256,
        fixed_std: float = 0.05,
        encoder_is_shared: bool = True,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.chunk_len = int(chunk_len)
        self.action_dim = int(action_dim)
        self.fixed_std = float(fixed_std)
        self.encoder_is_shared = bool(encoder_is_shared)
        flat = self.chunk_len * self.action_dim
        self.ref_proj = nn.Sequential(nn.Linear(flat, ref_embed_dim), nn.LayerNorm(ref_embed_dim), nn.Tanh())
        self.trunk = MLP(input_dim=encoder.output_dim + ref_embed_dim, hidden_dims=list(hidden_dims), activate_final=True)
        self.mean_layer = nn.Linear(list(hidden_dims)[-1], flat)
        orthogonal_init()(self.mean_layer.weight)

    def mean(self, obs, ref_chunk, obs_features=None):
        device = get_device_from_parameters(self)
        obs = {k: v.to(device) for k, v in obs.items()}
        bsz = ref_chunk.shape[0]
        # Actor detaches the shared encoder (trained by the critic), like lerobot SAC.
        feat = self.encoder(obs, cache=obs_features, detach=self.encoder_is_shared)
        ref_feat = self.ref_proj(ref_chunk.reshape(bsz, -1))
        hidden = self.trunk(torch.cat([feat, ref_feat], dim=-1))
        return self.mean_layer(hidden).reshape(bsz, self.chunk_len, self.action_dim)

    def sample(self, obs, ref_chunk, obs_features=None, *, deterministic: bool = False):
        mu = self.mean(obs, ref_chunk, obs_features)
        if deterministic:
            return mu
        return mu + self.fixed_std * torch.randn_like(mu)


class _QHead(nn.Module):
    def __init__(self, feat_dim, chunk_len, action_dim, hidden_dims, action_embed_dim=256):
        super().__init__()
        flat = int(chunk_len) * int(action_dim)
        self.action_proj = nn.Sequential(nn.Linear(flat, action_embed_dim), nn.LayerNorm(action_embed_dim), nn.Tanh())
        self.trunk = MLP(input_dim=feat_dim + action_embed_dim, hidden_dims=list(hidden_dims), activate_final=True)
        self.q_head = nn.Linear(list(hidden_dims)[-1], 1)
        orthogonal_init()(self.q_head.weight)

    def forward(self, feat, action_chunk):
        a_feat = self.action_proj(action_chunk.reshape(action_chunk.shape[0], -1))
        hidden = self.trunk(torch.cat([feat, a_feat], dim=-1))
        return self.q_head(hidden).squeeze(-1)


class TwinCritic(nn.Module):
    """Clipped double-Q over the chunk; encodes the obs once and feeds both heads."""

    def __init__(
        self,
        encoder: GaussianActorObservationEncoder,
        *,
        chunk_len: int,
        action_dim: int,
        hidden_dims: list[int],
        num_critics: int = 2,
        action_embed_dim: int = 256,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.heads = nn.ModuleList(
            [_QHead(encoder.output_dim, chunk_len, action_dim, hidden_dims, action_embed_dim) for _ in range(num_critics)]
        )

    def forward(self, obs, action_chunk, obs_features=None):
        device = get_device_from_parameters(self)
        obs = {k: v.to(device) for k, v in obs.items()}
        feat = self.encoder(obs, cache=obs_features)      # critic trains the encoder (no detach)
        return torch.stack([head(feat, action_chunk) for head in self.heads], dim=0)  # (num_critics, B)

def build_rlt_networks(input_features, algo_cfg, *, latent_dim=256, image_encoder_hidden_dim=32, device="cuda"):
    """Build the shared encoder + chunk actor + twin critic from an RLTAlgorithmConfig."""
    backbone = getattr(algo_cfg, "encoder_backbone", "cnn")
    if backbone == "z_rl":
        state_dim = int(input_features[OBS_STATE].shape[0])
        encoder = ZRLFeatureEncoder(
            z_dim=int(algo_cfg.z_rl_dim), state_dim=state_dim, latent_dim=latent_dim,
            z_proj_dim=int(algo_cfg.z_proj_dim), state_proj_dim=int(algo_cfg.state_proj_dim),
        )
    else:
        enc_cfg = make_rlt_encoder_config(
            input_features, latent_dim=latent_dim, image_encoder_hidden_dim=image_encoder_hidden_dim, device=device
        )
        encoder = GaussianActorObservationEncoder(enc_cfg)
    actor = ChunkActor(
        encoder,
        chunk_len=algo_cfg.chunk_len,
        action_dim=algo_cfg.action_dim,
        hidden_dims=[algo_cfg.actor_hidden_dim] * algo_cfg.actor_num_layers,
        fixed_std=algo_cfg.policy_std,
        encoder_is_shared=True,
    )
    critic = TwinCritic(
        encoder,
        chunk_len=algo_cfg.chunk_len,
        action_dim=algo_cfg.action_dim,
        hidden_dims=[algo_cfg.critic_hidden_dim] * algo_cfg.critic_num_layers,
        num_critics=algo_cfg.num_critics,
    )
    return encoder, actor, critic
