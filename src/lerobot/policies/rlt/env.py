# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use
# this file except in compliance with the License. You may obtain a copy of the
# License at http://www.apache.org/licenses/LICENSE-2.0

"""RLT environment: frozen pi0.5 reference + TD3+BC chunk editing, as a chunk-rollout env.

Adapted from the DSRL env. Differences:
  - Not a gym.Env: reset()/step() also return the pi0.5 REFERENCE chunk (and the next
    reference). RLT transitions are (obs, ref, action, reward, next_obs, next_ref, done);
    the training loop composes the executed chunk and owns the replay buffer.
  - step() takes the already-composed executed chunk (normalized), not a noise latent --
    no decode_chunk. Warmup-vs-actor selection and exploration noise live in the loop.
  - The reference chunk comes from ReferenceEditor.reference_chunk(vla_batch) in pi0.5's
    normalized space; execution denormalizes per timestep via the postprocessor, unchanged.

Observation timing: the RL observation (images + slow hand state) is read once per chunk
in _observe() -- that is the chunking speedup. The per-timestep obs re-read inside
_execute_chunk is a SEPARATE, action-processing concern controlled by reobserve_each_step:
True (default) = identical to the validated DSRL execution; False also skips the slow
mid-chunk hand read, at the cost of the action processor seeing the chunk-start obs for
the whole chunk (fine for absolute arm targets; verify the Surge hand mapping before trusting it).
"""

from __future__ import annotations

import logging

import torch

from lerobot.policies.dsrl.configuration_dsrl import DSRLRewardConfig
from lerobot.policies.dsrl.observation import build_sac_observation, resolve_sac_features
from lerobot.policies.utils import prepare_observation_for_inference
from lerobot.utils.constants import OBS_STR
from lerobot.utils.feature_utils import build_dataset_frame
from lerobot.utils.robot_utils import precise_sleep

from .reference_edit import ReferenceEditor
from .zrl_extractor import extract_prefix

logger = logging.getLogger(__name__)

_LABEL_EVENTS = ("success", "fail", "right", "left")


class RLTEnv:
    """Chunk-rollout env: one step = compose-and-execute one action chunk on the robot."""

    def __init__(
        self,
        ctx,            # lerobot.rollout RolloutContext
        rlt_cfg,        # RLTConfig (needs chunk_len, action_dim, image_size)
        reward_cfg: DSRLRewardConfig | None = None,
        *,
        task: str,
        max_steps: int = 30,
        image_size: int = 128,
        include_velocity: bool = False,
        dry_run: bool = False,
        controller=None,
        wait_for_start: bool = True,
        reobserve_each_step: bool = True,
    ) -> None:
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

        self.chunk_len = int(rlt_cfg.chunk_len)
        self.action_dim = int(rlt_cfg.action_dim)
        self.reward_cfg = reward_cfg or DSRLRewardConfig()
        self.reference_editor = ReferenceEditor(
            self.pi05, chunk_len=self.chunk_len, action_dim=self.action_dim
        )

        checkpoint_order = getattr(self.pi05.config, "action_feature_names", None)
        self.spec = resolve_sac_features(
            self.robot.inner,
            image_size=image_size,
            include_velocity=include_velocity,
            checkpoint_order=list(checkpoint_order) if checkpoint_order else None,
        )

        self.task = task
        self.max_steps = int(max_steps)
        self.dry_run = bool(dry_run)
        self.controller = controller
        self.wait_for_start = bool(wait_for_start) and controller is not None
        self.reobserve_each_step = bool(reobserve_each_step)
        self.step_count = 0
        self._obs_raw = None

        # optional RL-token encoder: if a dir is configured, add z_rl to each observation.
        # reuses self.pi05 + self.preprocessor (no second VLA load); frozen, eval-only.
        self._zrl_encoder = None
        enc_dir = getattr(rlt_cfg, "rl_token_encoder_dir", None)
        if enc_dir:
            import json
            from pathlib import Path
            from .rl_token import RLTokenEncoder
            tc = json.loads((Path(enc_dir) / "token_config.json").read_text())
            self._zrl_encoder = RLTokenEncoder(
                seq_len=tc["seq_len"], input_dim=tc["input_dim"], embed_dim=tc["embed_dim"],
                num_rl_tokens=tc["num_rl_tokens"], num_layers=tc["num_layers"],
                num_heads=tc["num_heads"]).to(self.device)
            self._zrl_encoder.load_state_dict(
                torch.load(Path(enc_dir) / "encoder_last.pt", map_location=self.device, weights_only=True))
            self._zrl_encoder.eval()
            logger.info("RLTEnv: z_rl encoder loaded (embed_dim=%d) from %s", tc["embed_dim"], enc_dir)

        logger.info(
            "RLTEnv ready: chunk_len=%d action_dim=%d state_dim=%d dry_run=%s reobserve_each_step=%s reward=%s",
            self.chunk_len, self.action_dim, self.spec.state_dim, self.dry_run,
            self.reobserve_each_step, self.reward_cfg,
        )

    # --- obs / reference / execute ------------------------------------
    def _vla_batch(self, frame: dict) -> dict:
        obs = prepare_observation_for_inference(dict(frame), self.device, self.task, self.robot_type)
        return self.preprocessor(obs)

    @torch.no_grad()
    def _encode_zrl(self, vla_batch: dict) -> torch.Tensor:
        """Frozen VLA image-only prefix -> trained RL-token encoder -> z_rl. Reuses self.pi05.
        Saves/restores the LM attn impl (extract_prefix forces 'eager' for the 4D-mask forward)
        so the per-step reference_chunk keeps its default implementation."""
        lm_cfg = self.pi05.model.paligemma_with_expert.paligemma.model.language_model.config
        prev_attn = lm_cfg._attn_implementation
        try:
            prefix = extract_prefix(self.pi05, vla_batch, image_only=True)
            z = self._zrl_encoder(prefix.float())
        finally:
            lm_cfg._attn_implementation = prev_attn
        return z

    def _observe(self) -> tuple[dict, torch.Tensor]:
        """Read one observation: (sac_obs batched B=1, normalized reference chunk (1, C, A))."""
        obs_raw = self.robot.get_observation()
        obs_processed = self.robot_observation_processor(obs_raw)
        frame = build_dataset_frame(self.dataset_features, obs_processed, prefix=OBS_STR)
        vla_batch = self._vla_batch(frame)                  # full-res -> 224^2; reused for ref AND z_rl
        ref = self.reference_editor.reference_chunk(vla_batch)
        sac_obs = build_sac_observation(frame, self.spec)   # batched (B=1), not squeezed
        if self._zrl_encoder is not None:
            sac_obs["z_rl"] = self._encode_zrl(vla_batch)   # (1, num_rl_tokens, embed_dim)
        self._obs_raw = obs_raw
        return sac_obs, ref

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
            if self.reobserve_each_step:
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

    # --- rollout API ---------------------------------------------------
    def reset(self) -> tuple[dict, torch.Tensor]:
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
        return self._observe()

    def step(self, exec_chunk_norm: torch.Tensor):
        """Execute a pre-composed normalized chunk (1, C, A); return the next chunk transition."""
        self.step_count += 1
        self._execute_chunk(exec_chunk_norm, self._obs_raw)
        kind = self._episode_outcome()
        reward, terminated, truncated = self.reward_cfg.outcome(kind)
        info = {"outcome": kind, "is_success": self.reward_cfg.is_success(kind), "step": self.step_count}
        next_sac_obs, next_ref = self._observe()
        return next_sac_obs, next_ref, reward, terminated, truncated, info

    def close(self):
        if self.controller is not None:
            self.controller.stop()
