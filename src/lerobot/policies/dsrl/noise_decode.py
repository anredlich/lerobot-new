"""DSRL noise-space decoding for flow/diffusion VLAs.

DSRL steers a frozen flow policy by choosing the *initial noise* of its denoising
process instead of drawing it from N(0, I). This maps a SAC "noise action" to the
initial-noise tensor the VLA's predict_action_chunk(batch, noise=...) hook expects,
then decodes the action chunk. The frozen VLA is a black box: observation + initial
noise -> action chunk.

Conventions (match dsrl_pi0 / Wagenmaker et al. 2025):
  * The SAC actor already outputs the noise in its final range (tanh-bounded to
    [-b_W, b_W], e.g. b_W=2.5), so NO scaling happens here -- `action` is injected
    as-is. Magnitude lives solely in the actor; scaling again here would push the
    noise outside the flow's N(0,1) training support.
  * Noise lives in the VLA's padded action space (max_action_dim, e.g. 32), not the
    real action dim -- that is what the flow sampler integrates over.
"""
from __future__ import annotations

import torch
from torch import Tensor

# How a per-step SAC noise action is lifted to the full (chunk_size, action_dim) noise.
#   "repeat": SAC emits one action_dim vector, repeated across every chunk row (the
#     reference pi0/pi0.5 scheme). RL action space = action_dim (e.g. 32); queries the
#     VLA with identical-per-row noise it never saw in training, but is expressive
#     enough in practice.
#   "full": SAC emits the entire chunk_size*action_dim noise, reshaped. On-distribution
#     (per-row i.i.d.) but a far larger RL action space (e.g. 1600).
NOISE_SCHEMES = ("repeat", "full")


def latent_dim_for(scheme: str, chunk_size: int, action_dim: int) -> int:
    """SAC action (per-decision noise) dimensionality for a given shaping scheme."""
    if scheme == "repeat":
        return action_dim
    if scheme == "full":
        return chunk_size * action_dim
    raise ValueError(f"unknown noise scheme {scheme!r}; expected one of {NOISE_SCHEMES}")


def shape_noise(latent: Tensor, scheme: str, chunk_size: int, action_dim: int) -> Tensor:
    """Lift a SAC noise action (B, D) to the VLA initial noise (B, chunk_size, action_dim)."""
    if latent.ndim != 2:
        raise ValueError(f"latent must be (B, D), got {tuple(latent.shape)}")
    b, d = latent.shape
    expected = latent_dim_for(scheme, chunk_size, action_dim)
    if d != expected:
        raise ValueError(f"scheme {scheme!r} expects latent dim {expected}, got {d}")
    latent = latent.to(dtype=torch.float32)
    if scheme == "repeat":
        noise = latent[:, None, :].expand(b, chunk_size, action_dim)
    else:  # "full"
        noise = latent.reshape(b, chunk_size, action_dim)
    # The VLA hook copies the trajectory into a same-stride buffer, so a broadcast
    # (non-contiguous) view would fail; materialize it.
    return noise.contiguous()


@torch.no_grad()
def decode_chunk(policy, batch: dict[str, Tensor], action: Tensor, *, scheme: str) -> Tensor:
    """Decode an action chunk from a SAC noise action via the frozen VLA's noise hook.

    `action` is the SAC actor output, already in its final noise range (no scaling
    here; see module docstring). It is shaped to the VLA's (chunk_size, action_dim)
    initial noise and injected; the returned chunk is unpadded to the real action dim.
    """
    chunk_size = policy.config.chunk_size
    action_dim = policy.config.max_action_dim
    noise = shape_noise(action, scheme, chunk_size, action_dim)
    return policy.predict_action_chunk(batch, noise=noise)
