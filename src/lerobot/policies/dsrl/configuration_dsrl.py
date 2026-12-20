"""DSRL configuration: builds the SAC noise-policy and algorithm configs (paper-matched
to dsrl_pi0 / Wagenmaker et al. 2025), and holds the env/decode settings."""
from __future__ import annotations

from dataclasses import dataclass, field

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


Outcome = tuple[float, bool, bool]  # (reward, terminated, truncated)


@dataclass
class DSRLRewardConfig:
    """Fully-configurable, table-driven reward + termination for DSRL episodes.

    `outcomes`     : human-labeled kind -> (reward, terminated, truncated).
    `key_kinds`    : controller key (event prefix success/fail/right/left) -> a kind in `outcomes`.
                     Changing this remaps the keyboard layout and its meaning.
    `step_reward`  : reward for an 'ongoing' (non-terminal) chunk.
    `timeout`      : (reward, term, trunc) when an episode hits max_steps with no human label.
    `success_kinds`: kinds that count as task success (for the info flag only).
    """

    outcomes: dict[str, Outcome] = field(
        default_factory=lambda: {"success": (1.0, True, False), "fail": (0.0, False, True)}
    )
    key_kinds: dict[str, str] = field(
        default_factory=lambda: {"success": "success", "fail": "fail"}
    )
    step_reward: float = 0.0
    timeout: Outcome = (0.0, False, True)
    success_kinds: tuple[str, ...] = ("success",)

    def outcome(self, kind: str) -> Outcome:
        if kind == "ongoing":
            return self.step_reward, False, False
        if kind == "timeout":
            return self.timeout
        if kind in self.outcomes:
            return self.outcomes[kind]
        raise ValueError(f"unknown outcome {kind!r}")

    def is_success(self, kind: str) -> bool:
        return kind in self.success_kinds

    # --- presets -------------------------------------------------------
    @classmethod
    def hard_fail(cls, discount: float = 0.95) -> "DSRLRewardConfig":
        """-1/step, success 0 (term), fail = doomed penalty -1/(1-g) (term). discount must match SAC."""
        doomed = -1.0 / (1.0 - discount)
        return cls(
            outcomes={"success": (0.0, True, False), "fail": (doomed, True, False)},
            key_kinds={"success": "success", "fail": "fail"},
            step_reward=-1.0,
            timeout=(-1.0, False, True),
            success_kinds=("success",),
        )

    @classmethod
    def pi0_minimum_time(cls, discount: float = 0.95) -> "DSRLRewardConfig":
        """-1/step, 0 success (term); fail/timeout truncate (bootstrap)."""
        return cls(
            outcomes={"success": (0.0, True, False), "fail": (-1.0, False, True)},
            key_kinds={"success": "success", "fail": "fail"},
            step_reward=-1.0,
            timeout=(-1.0, False, True),
            success_kinds=("success",),
        )

    @classmethod
    def widowx_zero_one(cls, discount: float = 0.95) -> "DSRLRewardConfig":
        """0/step, +1 success (term); fail/timeout truncate at 0."""
        return cls(
            outcomes={"success": (1.0, True, False), "fail": (0.0, False, True)},
            key_kinds={"success": "success", "fail": "fail"},
            step_reward=0.0,
            timeout=(0.0, False, True),
            success_kinds=("success",),
        )

    @classmethod
    def graded(cls, discount: float = 0.95,
               rewards: tuple[float, float, float, float] = (1.0, 0.7, 0.3, 0.0)) -> "DSRLRewardConfig":
        """Four graded human labels, all terminal; timeout truncates.

        rewards = (a, b, d, c) along the action-quality continuum c < d < b < a:
          a  UP     perfect grab (fingers through handle, strong hold)
          b  RIGHT  weak success (lines up, lifts, loose hold)
          d  LEFT   near-miss fail (lines up, no slide-through -> no lift)
          c  DOWN   complete fail (no line-up)
        a and b count as success (mug lifted). All four are terminal so the critic
        learns Q(pre-outcome, noise) = the graded value directly (no bootstrap).
        """
        a, b, d, c = rewards
        return cls(
            outcomes={
                "a": (a, True, False),
                "b": (b, True, False),
                "d": (d, True, False),
                "c": (c, True, False),
            },
            key_kinds={"success": "a", "right": "b", "left": "d", "fail": "c"},
            step_reward=0.0,
            timeout=(0.0, False, True),
            success_kinds=("a", "b"),
        )
