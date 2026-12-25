"""RLT configuration: a TD3+BC chunk actor-critic that edits a frozen VLA's reference
action chunk (RL Token, Xu et al. 2025). Stage 1 uses raw image+state input (the dsrl
SAC encoder); the compact RL-token state is a later step-up.

Mirrors configuration_dsrl.py so the two sit side by side. The actor edits the reference
in the VLA's *normalized* action space (what predict_action_chunk returns), so the existing
pi0.5 postprocessor handles denormalization and per-joint scaling -- no separate stats.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RLTConfig:
    """Env / decode / exploration settings consumed by the RLT rollout."""

    vla_checkpoint: str                     # frozen flow VLA checkpoint (your pi0.5)
    vla_policy_type: str = "pi05"           # swap point: pi05 / groot / ...
    action_dim: int = 12                    # executed action dims (arm + Surge hand)
    chunk_len: int = 20                     # C: RL edit horizon == executed steps per decision
    n_action_steps: int = 20               # executed robot steps per chunk (prefix of the VLA chunk)
    include_velocity: bool = False
    image_size: int = 128

    # --- exploration (added at rollout, in normalized action space -> per-joint scaled on denorm) ---
    explore_noise_scale: float = 0.15       # sigma of rollout exploration noise (0 -> deterministic rollout)
    explore_noise_correlated: bool = True   # True: one perturbation broadcast across the chunk (smooth, coherent);
                                            # False: iid per-step (jittery, tends to self-cancel)
    reference_dropout_prob: float = 0.5     # whole-chunk reference dropout on the actor INPUT during training

    # if set, RLTEnv adds z_rl to each observation (frozen RL-token encoder; reuses the loaded VLA).
    # None -> no z_rl in obs (Stage-1 raw-image path). Set this AND algo encoder_backbone="z_rl" together.
    rl_token_encoder_dir: str | None = None

@dataclass
class RLTAlgorithmConfig:
    """TD3+BC chunk actor-critic: clipped double-Q critic, delayed fixed-std actor, BC-to-reference."""

    chunk_len: int = 20
    action_dim: int = 12
    proprio_dim: int = 12                   # robot state dim fed alongside the encoder features
    gamma: float = 0.99                     # per-chunk discount (C-step return + gamma^C bootstrap)
    policy_std: float = 0.05                # fixed actor std for target smoothing + actor-loss sampling
    bc_weight: float = 1.0                  # beta: BC pull of the actor toward the reference chunk
    q_weight: float = 1.0
    smooth_weight: float = 0.0
    num_critics: int = 2                    # twin critic, clipped double-Q (min over critics)
    # heads sit on top of the shared image+state encoder; repo used 256x2 (rich z_rl),
    # dsrl used 1024x3 (raw image). 512x2 is a middle default for raw input -- tune.
    actor_hidden_dim: int = 512
    actor_num_layers: int = 2
    critic_hidden_dim: int = 512
    critic_num_layers: int = 2
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    target_tau: float = 5e-3                # soft target update
    actor_update_period: int = 2            # delayed policy updates (TD3)
    utd_ratio: int = 5                      # critic grad updates per env step (paper: 5)
    # --- RL-token (z_rl) state input; "cnn" keeps the Stage-1 raw image+state path ---
    encoder_backbone: str = "cnn"           # "z_rl" (frozen RL token) or "cnn" (raw image+state)
    z_rl_dim: int = 512                     # num_rl_tokens * embed_dim, from token_config.json
    z_proj_dim: int = 256
    state_proj_dim: int = 64
