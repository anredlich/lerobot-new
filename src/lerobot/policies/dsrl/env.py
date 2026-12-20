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

"""DSRL environment: the frozen pi0.5 absorbed into a gym.Env.

One ``env.step(noise)`` decodes the noise through pi0.5 and runs the chunk on the
robot, so the actor's per-step loop maps to chunk-level (one select_action -> one
step -> one transition). Reward/termination are driven by a DSRLRewardConfig, and
episode control (start/label/stop) by an injected keyboard controller.
"""

from __future__ import annotations

import logging

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces

from lerobot.policies.utils import prepare_observation_for_inference
from lerobot.utils.constants import OBS_STATE, OBS_STR
from lerobot.utils.feature_utils import build_dataset_frame
from lerobot.utils.robot_utils import precise_sleep

from .configuration_dsrl import DSRLRewardConfig
from .noise_decode import decode_chunk, latent_dim_for
from .observation import build_sac_observation, resolve_sac_features

logger = logging.getLogger(__name__)

_LABEL_EVENTS = ("success", "fail", "right", "left")


class DSRLEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        ctx,            # lerobot.rollout RolloutContext
        dsrl_cfg,       # DSRLConfig
        reward_cfg: DSRLRewardConfig | None = None,
        *,
        task: str,
        max_steps: int = 30,
        image_size: int = 128,
        include_velocity: bool = False,
        dry_run: bool = False,
        controller=None,         # KeyboardEpisodeController | None
        wait_for_start: bool = True,
    ) -> None:
        super().__init__()

        self.robot = ctx.hardware.robot_wrapper
        self.initial_position = ctx.hardware.initial_position
        self.pi05 = ctx.policy.policy
        self.preprocessor = ctx.policy.preprocessor
        self.postprocessor = ctx.policy.postprocessor
        self.robot_observation_processor = ctx.processors.robot_observation_processor
        self.robot_action_processor = ctx.processors.robot_action_processor
        self.dataset_features = ctx.data.dataset_features
        self.ordered_action_keys = ctx.data.ordered_action_keys
        self.fps = ctx.runtime.cfg.fps
        self.device = ctx.runtime.cfg.device
        self.robot_type = getattr(self.robot.inner, "name", None)

        self.scheme = dsrl_cfg.noise_scheme
        self.action_magnitude = float(dsrl_cfg.action_magnitude)
        self.n_action_steps = int(dsrl_cfg.n_action_steps)
        self.reward_cfg = reward_cfg or DSRLRewardConfig()

        checkpoint_order = getattr(self.pi05.config, "action_feature_names", None)
        self.spec = resolve_sac_features(
            self.robot.inner,
            image_size=image_size,
            include_velocity=include_velocity,
            checkpoint_order=list(checkpoint_order) if checkpoint_order else None,
        )
        self.noise_dim = latent_dim_for(self.scheme, self.pi05.config.chunk_size, self.pi05.config.max_action_dim)

        self.task = task
        self.max_steps = int(max_steps)
        self.dry_run = bool(dry_run)
        self.controller = controller
        self.wait_for_start = bool(wait_for_start) and controller is not None
        self.step_count = 0

        obs_spaces = {
            key: spaces.Box(0.0, 1.0, shape=(3, image_size, image_size), dtype=np.float32)
            for key in self.spec.camera_keys
        }
        obs_spaces[OBS_STATE] = spaces.Box(-np.inf, np.inf, shape=(self.spec.state_dim,), dtype=np.float32)
        self.observation_space = spaces.Dict(obs_spaces)
        self.action_space = spaces.Box(
            -self.action_magnitude, self.action_magnitude, shape=(self.noise_dim,), dtype=np.float32
        )
        logger.info(
            "DSRLEnv ready: noise_dim=%d scheme=%s n_action_steps=%d state_dim=%d dry_run=%s reward=%s",
            self.noise_dim, self.scheme, self.n_action_steps, self.spec.state_dim, self.dry_run, self.reward_cfg,
        )

    # --- obs / decode / execute ---------------------------------------
    def _current_frame(self) -> dict:
        obs_raw = self.robot.get_observation()
        obs_processed = self.robot_observation_processor(obs_raw)
        return build_dataset_frame(self.dataset_features, obs_processed, prefix=OBS_STR)

    def _vla_batch(self, frame: dict) -> dict:
        obs = prepare_observation_for_inference(dict(frame), self.device, self.task, self.robot_type)
        return self.preprocessor(obs)

    def _sac_obs(self, frame: dict) -> dict:
        batched = build_sac_observation(frame, self.spec)
        return {k: v.squeeze(0) for k, v in batched.items()}

    def _label_or_stop_pressed(self) -> bool:
        c = self.controller
        if c is None:
            return False
        if c.stop_event.is_set():
            return True
        return any(getattr(c, p + "_event").is_set() for p in _LABEL_EVENTS)

    def _return_to_initial(self, duration_s: float = 3.0) -> None:
        if self.dry_run or not self.initial_position:
            return
        cur = {k: v for k, v in self.robot.get_observation().items() if k in self.initial_position}
        steps = max(int(duration_s * self.fps), 1)
        for s in range(1, steps + 1):
            t = s / steps
            self.robot.send_action({k: cur[k] * (1 - t) + self.initial_position[k] * t for k in cur})
            precise_sleep(1 / self.fps)

    def _execute_chunk(self, chunk_norm: torch.Tensor, obs_raw: dict) -> None:
        if self.dry_run:
            row0 = self.postprocessor(chunk_norm[:, 0, :]).squeeze(0).cpu()
            logger.info("[dry_run] chunk %s row0 %s", tuple(chunk_norm.shape), [round(x, 4) for x in row0.tolist()])
            return
        for t in range(chunk_norm.shape[1]):
            if self._label_or_stop_pressed():   # halt mid-chunk on any label or ESC
                return
            a = self.postprocessor(chunk_norm[:, t, :]).squeeze(0).cpu()
            action_dict = {k: a[i].item() for i, k in enumerate(self.ordered_action_keys)}
            processed = self.robot_action_processor((action_dict, obs_raw))
            self.robot.send_action(processed)
            precise_sleep(1 / self.fps)
            obs_raw = self.robot.get_observation()

    # --- episode outcome ----------------------------------------------
    def _episode_outcome(self) -> str:
        c = self.controller
        if c is not None:
            for prefix, kind in self.reward_cfg.key_kinds.items():
                ev = getattr(c, prefix + "_event", None)
                if ev is not None and ev.is_set():
                    ev.clear()
                    return kind
        if self.step_count >= self.max_steps:
            return "timeout"
        return "ongoing"

    # --- gym API -------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.pi05.reset()
        self.preprocessor.reset()
        self.postprocessor.reset()
        if self.controller is not None:
            for prefix in _LABEL_EVENTS:
                getattr(self.controller, prefix + "_event").clear()
        self._return_to_initial()
        if self.wait_for_start and not self.dry_run:
            print("\n>>> press SPACE for next episode   (UP=a  RIGHT=b  LEFT=d  DOWN=c  ESC=stop) <<<", flush=True)
            self.controller.start_event.clear()
            while not self.controller.start_event.is_set():
                if self.controller.stop_event.is_set():
                    break
                precise_sleep(0.05)
            self.controller.start_event.clear()
        self.step_count = 0
        return self._sac_obs(self._current_frame()), {}

    def step(self, action):
        self.step_count += 1

        obs_raw = self.robot.get_observation()
        obs_processed = self.robot_observation_processor(obs_raw)
        frame = build_dataset_frame(self.dataset_features, obs_processed, prefix=OBS_STR)

        batch = self._vla_batch(frame)
        noise = torch.as_tensor(np.asarray(action), dtype=torch.float32, device=self.device).reshape(1, -1)
        chunk = decode_chunk(self.pi05, batch, noise, scheme=self.scheme)

        n = min(self.n_action_steps, chunk.shape[1])
        self._execute_chunk(chunk[:, :n, :], obs_raw)

        kind = self._episode_outcome()
        reward, terminated, truncated = self.reward_cfg.outcome(kind)
        info = {"outcome": kind, "is_success": self.reward_cfg.is_success(kind), "step": self.step_count}
        return self._sac_obs(self._current_frame()), reward, terminated, truncated, info

    def close(self):
        if self.controller is not None:
            self.controller.stop()
