"""Bridge between the frozen pi0.5 VLA and the RLT actor-critic.

reference_chunk(batch): the VLA's reference action chunk in NORMALIZED space -- exactly
what PI05Policy.predict_action_chunk returns before the postprocessor denormalizes it --
sliced to (B, chunk_len, action_dim). predict_action_chunk already unpads to the policy's
original_action_dim and returns config.chunk_size (e.g. 50) steps; we keep the first
chunk_len steps and action_dim dims, which is exactly what the env executes.

add_chunk_noise(chunk, scale, correlated): exploration noise in normalized space.
correlated=True draws ONE vector per action dim and holds it across the chunk's time steps
(temporally coherent; iid-per-step noise self-cancels under absolute position targets).

Denormalization to robot units is intentionally NOT done here: the pi0.5 postprocessor is
reset per episode and applied per timestep inside the env's closed-loop execute (mirroring
the DSRL env's _execute_chunk), so pre-denormalizing the whole chunk here could desync it.

Intended composition in the RLT env, per chunk step:
    ref = editor.reference_chunk(vla_batch)                      # (1, C, A) normalized
    if warmup:  exec_norm = add_chunk_noise(ref, scale)          # execute the VLA reference
    else:       exec_norm = add_chunk_noise(actor.mean(obs, ref), scale)
    # execute exec_norm per timestep via the postprocessor (closed loop), then store
    # transition (obs, ref, exec_norm, reward, next_obs, next_ref, done).
"""
from __future__ import annotations

import torch


def add_chunk_noise(chunk: torch.Tensor, scale: float, *, correlated: bool = True) -> torch.Tensor:
    """Add exploration noise to a normalized chunk (B, C, A). scale<=0 -> unchanged."""
    if scale is None or scale <= 0:
        return chunk
    if correlated:
        eps = torch.randn(chunk.shape[0], 1, chunk.shape[2], device=chunk.device, dtype=chunk.dtype)
    else:
        eps = torch.randn_like(chunk)
    return chunk + float(scale) * eps


class ReferenceEditor:
    """Thin wrapper over a frozen PI05Policy that yields normalized reference chunks."""

    def __init__(self, pi05, *, chunk_len: int, action_dim: int):
        self.pi05 = pi05
        self.chunk_len = int(chunk_len)
        self.action_dim = int(action_dim)

    @torch.no_grad()
    def reference_chunk(self, batch: dict, *, noise: torch.Tensor | None = None) -> torch.Tensor:
        """Normalized VLA reference chunk, shape (B, chunk_len, action_dim).

        noise is passed straight to predict_action_chunk (None -> fresh N(0,I)); we store the
        result per-transition, so the reference the actor conditions on and is BC-regularized
        toward is always the one actually produced at collection time.
        """
        chunk = self.pi05.predict_action_chunk(batch, noise=noise)   # (B, chunk_size, orig_action_dim)
        if chunk.shape[1] < self.chunk_len:
            raise ValueError(
                f"VLA returned {chunk.shape[1]} steps < chunk_len={self.chunk_len}"
            )
        if chunk.shape[2] < self.action_dim:
            raise ValueError(
                f"VLA returned action dim {chunk.shape[2]} < action_dim={self.action_dim}"
            )
        return chunk[:, : self.chunk_len, : self.action_dim].to(torch.float32)
