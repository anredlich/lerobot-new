"""DSRL configuration: builds the SAC noise-policy and algorithm configs (paper-matched
to dsrl_pi0 / Wagenmaker et al. 2025), and holds the env/decode settings."""
from __future__ import annotations

from dataclasses import dataclass

from lerobot.configs import PolicyFeature
from lerobot.configs.types import FeatureType
from lerobot.policies.gaussian_actor.configuration_gaussian_actor import (
    ActorNetworkConfig,
    CriticNetworkConfig,
    GaussianActorConfig,
    PolicyConfig,
)
from lerobot.rl.algorithms.sac import SACAlgorithmConfig
from lerobot.utils.constants import ACTION

# Paper-matched: Table 11 real-world (hidden 1024, 3 layers).
DSRL_HIDDEN_DIMS = [1024, 1024, 1024]


@dataclass
class DSRLConfig:
    """Env/decode settings consumed by the DSRL rollout (built next)."""

    vla_checkpoint: str                 # frozen flow VLA checkpoint (your pi0.5)
    vla_policy_type: str = "pi05"       # swap point: pi05 / groot / molmoact2
    noise_scheme: str = "repeat"        # "repeat" (default) or "full"
    action_magnitude: float = 2.5       # b_W; also the actor's action_scale
    use_vla_features: bool = False      # concat pi0.5 VLM prefix feature into SAC state
    n_action_steps: int = 20            # executed robot steps per noise decision (H)


def make_dsrl_actor_config(
    input_features: dict[str, PolicyFeature],
    *,
    noise_dim: int = 32,
    action_magnitude: float = 2.5,
    device: str = "cuda",
) -> GaussianActorConfig:
    """GaussianActorConfig for the DSRL noise policy (SAC actor over the VLA noise space)."""
    cfg = GaussianActorConfig(
        device=device,
        vision_encoder_name=None,       # DefaultImageEncoder (4-conv CNN, ~paper's (32,32,32,32))
        freeze_vision_encoder=False,    # SAC trains its own vision encoder
        shared_encoder=True,
        actor_network_kwargs=ActorNetworkConfig(hidden_dims=DSRL_HIDDEN_DIMS, activate_final=True),
        policy_kwargs=PolicyConfig(use_tanh_squash=True, action_scale=action_magnitude),
    )
    cfg.input_features = input_features
    cfg.output_features = {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(noise_dim,))}
    return cfg


def make_dsrl_sac_config(
    policy_cfg: GaussianActorConfig, *, discount: float = 0.95
) -> SACAlgorithmConfig:
    """SACAlgorithmConfig matching dsrl_pi0 real-world (Table 11)."""
    return SACAlgorithmConfig(
        policy_config=policy_cfg,
        num_critics=2,
        critic_reduction="mean",        # clipped double-Q OFF
        use_backup_entropy=False,
        discount=discount,              # per-decision (H=20 executed steps)
        critic_target_update_weight=0.005,
        temperature_init=1.0,
        target_entropy=0.0,
        utd_ratio=30,                   # multi_grad_step
        policy_update_freq=1,
        actor_lr=1e-4,
        critic_lr=3e-4,
        temperature_lr=3e-4,
        grad_clip_norm=40.0,
        critic_network_kwargs=CriticNetworkConfig(hidden_dims=DSRL_HIDDEN_DIMS, activate_final=True),
    )
