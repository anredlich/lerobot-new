# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""SAC observation builder for DSRL.

The DSRL SAC policy acts in pi0.5's initial-noise space, but it still needs a
Markov observation to condition on. That observation is the robot's own cameras
+ proprioceptive state -- the SAME raw signals pi0.5 sees, built independently
and left for the SAC's own normalizer to scale. We deliberately build it from
the *pre-normalization* obs frame (the frame ``send_next_action`` hands the
policy before its preprocessor runs), so the SAC never inherits pi0.5's
normalization on top of its own.

Two public pieces:

* ``resolve_sac_features(robot, ...)`` -- derive the SAC camera keys and the
  proprio state dim from ``robot.observation_features``, the same source
  ``build_rollout_context`` uses for pi0.5 (see context.py). Returns a
  ``SacObsSpec`` the env config and the GaussianActorConfig both read, so the
  observation space adapts to whatever robot the /rl env drives -- no hardcoded
  camera names or 12-vs-32 dims.

* ``build_sac_observation(obs_frame, spec)`` -- turn one pre-normalization robot
  obs frame into the SAC obs dict:
  ``{cam_key: (1, 3, S, S) float32 in [0,1]}`` plus
  ``{OBS_STATE: (1, state_dim) float32}``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from lerobot.utils.constants import OBS_STATE

# build_dataset_frame emits camera features under this prefix (context.py L484
# builds the same literal: f"observation.images.{k}").
IMAGE_KEY_PREFIX = "observation.images"


@dataclass(frozen=True)
class SacObsSpec:
    """Robot-derived description of the SAC observation space.

    Built once from the robot (``resolve_sac_features``) and shared by the DSRL
    env config and the GaussianActorConfig, so camera keys and state dim are
    resolved from hardware rather than hardcoded.
    """

    camera_keys: tuple[str, ...]  # full frame keys, e.g. "observation.images.cam_high"
    state_keys: tuple[str, ...]  # bare proprio keys, e.g. "waist.pos"
    state_dim: int
    image_size: int = 128


def resolve_sac_features(
    robot,
    *,
    image_size: int = 128,
    include_velocity: bool = False,
    checkpoint_order: list[str] | None = None,
) -> SacObsSpec:
    """Derive the SAC camera keys + proprio state dim from the robot.

    Mirrors ``build_rollout_context``'s feature selection (context.py L431-456):
    camera features are the tuple-valued entries of ``robot.observation_features``;
    the proprio state is the scalar ``.pos`` (and optionally ``.vel``) entries.
    Pass ``checkpoint_order`` (``policy_config.action_feature_names``) to line the
    SAC state up with the proprio order pi0.5 was trained on.
    """
    obs_features = robot.observation_features

    camera_names = [k for k, v in obs_features.items() if isinstance(v, tuple)]
    camera_keys = tuple(f"{IMAGE_KEY_PREFIX}.{k}" for k in camera_names)

    suffixes = (".pos", ".vel") if include_velocity else (".pos",)
    state_keys = [
        k for k, v in obs_features.items() if not isinstance(v, tuple) and k.endswith(suffixes)
    ]
    if checkpoint_order:
        # Keep checkpoint-ordered keys first, then any extras the robot has but
        # the checkpoint doesn't list (same lenient rule as _align_to_checkpoint_order).
        ordered = [k for k in checkpoint_order if k in state_keys]
        ordered += [k for k in state_keys if k not in ordered]
        state_keys = ordered

    return SacObsSpec(
        camera_keys=camera_keys,
        state_keys=tuple(state_keys),
        state_dim=len(state_keys),
        image_size=image_size,
    )


def _as_tensor(x) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.detach()
    if isinstance(x, np.ndarray):
        return torch.from_numpy(np.ascontiguousarray(x))
    return torch.as_tensor(x)


def _to_bchw_float01(img, image_size: int) -> torch.Tensor:
    """Normalise one camera image to ``(1, 3, image_size, image_size)`` float32 in [0,1].

    Accepts numpy or torch; HWC or CHW; with or without leading batch/time dims;
    uint8 [0,255] or float. Extra leading dims collapse to the most recent frame
    (the single-env / latest-step convention). Grayscale is expanded to 3ch.
    """
    img = _as_tensor(img)
    was_uint8 = img.dtype == torch.uint8

    # Collapse any leading batch/time dims to the latest frame -> 3 dims.
    while img.ndim > 3:
        img = img[-1]
    if img.ndim != 3:
        raise ValueError(f"expected a 3D image after squeezing, got shape {tuple(img.shape)}")

    # Channels-last -> channels-first: the size-1-or-3 axis is channels.
    if img.shape[0] not in (1, 3) and img.shape[-1] in (1, 3):
        img = img.permute(2, 0, 1)

    img = img.float()
    # uint8, or any tensor whose range exceeds [0,1], is scaled down; a tensor
    # already in [0,1] is left alone.
    if was_uint8 or torch.isfinite(img).any() and img.max() > 1.5:
        img = img / 255.0

    if img.shape[0] == 1:
        img = img.repeat(3, 1, 1)

    img = img.unsqueeze(0)  # (1, 3, H, W)
    if img.shape[-2:] != (image_size, image_size):
        img = F.interpolate(img, size=(image_size, image_size), mode="bilinear", align_corners=False)
    return img.contiguous()


def _extract_state(obs_frame: dict, spec: SacObsSpec) -> torch.Tensor:
    """Return the ``(1, state_dim)`` proprio tensor.

    Prefers an already-assembled ``observation.state`` vector (what
    build_dataset_frame produces); falls back to concatenating the individual
    ``spec.state_keys`` scalars in order.
    """
    if OBS_STATE in obs_frame:
        state = _as_tensor(obs_frame[OBS_STATE]).float().reshape(1, -1)
    elif spec.state_keys:
        vals = [float(obs_frame[k]) for k in spec.state_keys]
        state = torch.tensor(vals, dtype=torch.float32).reshape(1, -1)
    else:
        raise KeyError(f"no {OBS_STATE!r} in frame and no state_keys to assemble it from")

    if state.shape[1] != spec.state_dim:
        raise ValueError(
            f"state dim {state.shape[1]} != spec.state_dim {spec.state_dim}; "
            "robot proprio changed or checkpoint_order mismatch"
        )
    return state


def build_sac_observation(obs_frame: dict, spec: SacObsSpec, *, device=None) -> dict:
    """Build the SAC observation from one pre-normalization robot obs frame.

    ``obs_frame`` is the dataset-format frame from ``build_dataset_frame`` (the
    same object fed to pi0.5 *before* its preprocessor, see core.py L415): images
    are raw HWC uint8 and ``observation.state`` is the assembled proprio vector,
    neither pi0.5-normalized. The SAC's own normalizer runs downstream.

    Returns ``{cam_key: (1,3,S,S) float32 in [0,1]} | {OBS_STATE: (1,state_dim) float32}``.
    """
    out: dict[str, torch.Tensor] = {}
    for key in spec.camera_keys:
        if key not in obs_frame:
            raise KeyError(f"camera key {key!r} not in obs frame; have {sorted(obs_frame)}")
        out[key] = _to_bchw_float01(obs_frame[key], spec.image_size)

    out[OBS_STATE] = _extract_state(obs_frame, spec)

    if device is not None:
        out = {k: v.to(device) for k, v in out.items()}
    return out
