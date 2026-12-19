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

@dataclass
class DSRLRewardConfig:
    """Fully-configurable reward + termination for DSRL episodes.

    Each outcome maps to (reward, terminated, truncated). Defaults implement the
    'minimum-time + hard-fail' scheme for long-success / short-failure tasks:
    -1 per step, 0 on success (terminated), and a doomed-state penalty on a
    human-marked failure (terminated) so a quick failure can't look cheaper than
    a long success. ``discount`` is used only to size the doomed penalty and
    should match the SAC discount. Presets reproduce the paper's two schemes.
    """

    step_reward: float = -1.0
    success_reward: float = 0.0
    fail_reward: float | None = None  # None -> step_reward/(1-discount) if terminal, else step_reward
    discount: float = 0.95            # only used to resolve a terminal fail_reward
    success_terminates: bool = True
    fail_terminates: bool = True      # terminal + doomed penalty (recommended for long-success tasks)
    timeout_terminates: bool = False  # timeout truncates (bootstrap) by default

    def resolved_fail_reward(self) -> float:
        if self.fail_reward is not None:
            return self.fail_reward
        if self.fail_terminates:
            return self.step_reward / (1.0 - self.discount)  # value of paying step_reward forever
        return self.step_reward  # soft fail: a normal step that just truncates

    def outcome(self, kind: str) -> tuple[float, bool, bool]:
        if kind == "ongoing":
            return self.step_reward, False, False
        if kind == "success":
            return self.success_reward, self.success_terminates, not self.success_terminates
        if kind == "fail":
            return self.resolved_fail_reward(), self.fail_terminates, not self.fail_terminates
        if kind == "timeout":
            return self.step_reward, self.timeout_terminates, not self.timeout_terminates
        raise ValueError(f"unknown outcome {kind!r}")

    # --- presets -------------------------------------------------------
    @classmethod
    def hard_fail(cls, discount: float = 0.95) -> "DSRLRewardConfig":
        """Default: -1/step, success 0 (term), fail = doomed penalty (term)."""
        return cls(discount=discount, fail_terminates=True)

    @classmethod
    def pi0_minimum_time(cls, discount: float = 0.95) -> "DSRLRewardConfig":
        """Paper pi0 scheme: -1/step, 0 success; fail/timeout truncate (bootstrap)."""
        return cls(discount=discount, fail_terminates=False, timeout_terminates=False)

    @classmethod
    def widowx_zero_one(cls, discount: float = 0.95) -> "DSRLRewardConfig":
        """Paper WidowX scheme: 0/step, +1 success; fail/timeout truncate at 0."""
        return cls(step_reward=0.0, success_reward=1.0, fail_reward=0.0,
                   discount=discount, fail_terminates=False, timeout_terminates=False)
