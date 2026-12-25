#!/usr/bin/env python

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

"""Policy deployment engine with pluggable rollout strategies.

``lerobot-rollout`` is the single CLI for running trained policies on
real robots.

Strategies
----------
    --strategy.type=base       Autonomous rollout, no recording
    --strategy.type=sentry     Continuous recording with auto-upload
    --strategy.type=highlight  Ring buffer + keystroke save
    --strategy.type=dagger     Human-in-the-loop (DAgger / RaC)
    --strategy.type=episodic   Episode-oriented recording with reset phases
    --strategy.type=<name>     Any strategy from an installed ``lerobot_strategy_*``
                               package (see "Bring your own strategy" in the docs)

Inference backends
------------------
    --inference.type=sync      One policy call per control tick (default)
    --inference.type=rtc       Real-Time Chunking for slow VLA models

Usage examples
--------------
::

    # Base mode — quick evaluation with sync inference
    lerobot-rollout \\
        --strategy.type=base \\
        --policy.path=lerobot/act_koch_real \\
        --robot.type=koch_follower \\
        --robot.port=/dev/ttyACM0 \\
        --task="pick up cube" --duration=30

    # Interactive session: the robot stays idle until /start is typed, then /subtask,
    # /vqa, /autosteer, /reset and /stop drive the run from stdin. With
    # --strategy.type=sentry it also records, labeling frames with their task.
    lerobot-rollout \\
        --strategy.type=base \\
        --policy.path=lerobot/act_koch_real \\
        --robot.type=koch_follower \\
        --robot.port=/dev/ttyACM0 \\
        --task="pick up cube" \\
        --interactive=true

    # Base mode — RTC inference for slow VLAs (Pi0, Pi0.5, SmolVLA)
    lerobot-rollout \\
        --strategy.type=base \\
        --policy.path=lerobot/pi0_base \\
        --inference.type=rtc \\
        --inference.rtc.execution_horizon=10 \\
        --inference.rtc.max_guidance_weight=10.0 \\
        --robot.type=so100_follower \\
        --robot.port=/dev/ttyACM0 \\
        --robot.cameras="{ front: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}}" \\
        --task="pick up cube" --duration=60

    # Sentry mode — continuous recording with periodic upload
    lerobot-rollout \\
        --strategy.type=sentry \\
        --strategy.upload_every_n_episodes=5 \\
        --policy.path=lerobot/pi0_base \\
        --inference.type=rtc \\
        --robot.type=so100_follower \\
        --robot.port=/dev/ttyACM0 \\
        --dataset.repo_id=user/rollout_sentry_data \\
        --dataset.single_task="patrol" --duration=3600

    # Highlight mode — ring buffer, press 's' to save, 'h' to push
    lerobot-rollout \\
        --strategy.type=highlight \\
        --strategy.ring_buffer_seconds=30 \\
        --policy.path=lerobot/act_koch_real \\
        --robot.type=koch_follower \\
        --robot.port=/dev/ttyACM0 \\
        --dataset.repo_id=user/rollout_highlight_data \\
        --dataset.single_task="pick up cube"

    # DAgger mode — human-in-the-loop corrections only
    lerobot-rollout \\
        --strategy.type=dagger \\
        --strategy.num_episodes=20 \\
        --policy.path=outputs/pretrain/checkpoints/last/pretrained_model \\
        --robot.type=bi_openarm_follower \\
        --teleop.type=openarm_mini \\
        --dataset.repo_id=user/rollout_hil_data \\
        --dataset.single_task="Fold the T-shirt"

    # DAgger mode — continuous recording with RTC inference
    lerobot-rollout \\
        --strategy.type=dagger \\
        --strategy.record_autonomous=true \\
        --strategy.num_episodes=50 \\
        --inference.type=rtc \\
        --inference.rtc.execution_horizon=10 \\
        --policy.path=user/my_pi0_policy \\
        --robot.type=so100_follower \\
        --robot.port=/dev/ttyACM0 \\
        --teleop.type=so101_leader \\
        --teleop.port=/dev/ttyACM1 \\
        --dataset.repo_id=user/rollout_dagger_rtc_data \\
        --dataset.single_task="Grasp the block"

    # With Rerun visualization and torch.compile
    lerobot-rollout \\
        --strategy.type=base \\
        --policy.path=lerobot/act_koch_real \\
        --robot.type=koch_follower \\
        --robot.port=/dev/ttyACM0 \\
        --task="pick up cube" --duration=60 \\
        --display_data=true \\
        --use_torch_compile=true

    # Episodic mode — episode-oriented recording with reset phases
    lerobot-rollout \\
        --strategy.type=episodic \\
        --policy.path=user/my_policy \\
        --robot.type=so100_follower \\
        --robot.port=/dev/ttyACM0 \\
        --teleop.type=so100_leader \\
        --teleop.port=/dev/ttyACM1 \\
        --dataset.repo_id=user/rollout_episodic_data \\
        --dataset.num_episodes=20 \\
        --dataset.single_task="Grab the cube"

    # Resume a previous sentry recording session
    lerobot-rollout \\
        --strategy.type=sentry \\
        --policy.path=user/my_policy \\
        --robot.type=so100_follower \\
        --robot.port=/dev/ttyACM0 \\
        --dataset.repo_id=user/rollout_sentry_data \\
        --dataset.single_task="patrol" \\
        --resume=true

    # Rollout with custom video encoding parameters
    lerobot-rollout \\
        --strategy.type=base \\
        --policy.path=lerobot/act_koch_real \\
        --robot.type=koch_follower \\
        --robot.port=/dev/ttyACM0 \\
        --task="pick up cube" --duration=60 \\
        --display_data=true \\
        --dataset.rgb_encoder.vcodec=h264 \\
        --dataset.rgb_encoder.preset=fast \\
        --dataset.rgb_encoder.extra_options={"tune": "film", "profile:v": "high", "bf": 2}

    # Stream to Foxglove instead of Rerun:
    # add --display_mode=foxglove, then connect the Foxglove app to ws://127.0.0.1:8765.
"""

import logging
import threading

from lerobot.cameras.opencv import OpenCVCameraConfig  # noqa: F401
from lerobot.cameras.realsense import RealSenseCameraConfig  # noqa: F401
from lerobot.cameras.zmq import ZMQCameraConfig  # noqa: F401
from lerobot.configs import parser
from lerobot.robots import (  # noqa: F401
    Robot,
    RobotConfig,
    bi_openarm_follower,
    bi_rebot_b601_follower,
    bi_so_follower,
    earthrover_mini_plus,
    hope_jr,
    koch_follower,
    lekiwi,
    omx_follower,
    openarm_follower,
    reachy2,
    rebot_b601_follower,
    so_follower,
    unitree_g1 as unitree_g1_robot,
)
from lerobot.rollout import (
    InteractiveSession,
    LinkedEvent,
    RolloutConfig,
    build_rollout_context,
    create_strategy,
)
from lerobot.teleoperators import (  # noqa: F401
    Teleoperator,
    TeleoperatorConfig,
    bi_openarm_leader,
    bi_openarm_mini,
    bi_rebot_102_leader,
    bi_so_leader,
    homunculus,
    koch_leader,
    omx_leader,
    openarm_leader,
    openarm_mini,
    reachy2_teleoperator,
    rebot_102_leader,
    so_leader,
    unitree_g1,
)
from lerobot.utils.import_utils import register_third_party_plugins
from lerobot.utils.process import ProcessSignalHandler
from lerobot.utils.utils import init_logging
from lerobot.utils.visualization_utils import init_visualization, shutdown_visualization

logger = logging.getLogger(__name__)

# >>> keyboard controls for non-interactive rollout — SPACE advances the phases
# (start -> end & freeze -> return to staged); ESC aborts. Each phase sets the
# existing shutdown_event (the strategy loop polls it, like Ctrl-C), so the
# freeze is simply the entry waiting between strategy.run() and teardown. No
# strategy edits needed; interactive mode keeps its own stdin controller. -anr
def _space_gate(prompt: str) -> str:
    """Block until SPACE or ESC. Returns 'space', 'esc', or 'skip' (pynput absent)."""
    try:
        from pynput import keyboard as _kb
    except Exception as e:  # noqa: BLE001
        logger.warning("Keyboard controls unavailable (%s); continuing.", e)
        return "skip"
    result = {"key": None}

    def _on(key):
        if key == _kb.Key.space:
            result["key"] = "space"
            return False
        if key == _kb.Key.esc:
            result["key"] = "esc"
            return False

    logger.info(prompt)
    with _kb.Listener(on_press=_on) as _gl:
        _gl.join()
    return result["key"] or "skip"

# def _run_listener(shutdown_event, flags):
#     """During the run: SPACE ends the policy (then freeze), ESC aborts. Both set
#     shutdown_event so the strategy loop exits; ESC also flags abort so the caller
#     skips the freeze. Returns the listener, or None if pynput is absent."""
#     try:
#         from pynput import keyboard as _kb
#     except Exception:  # noqa: BLE001
#         return None

#     def _on(key):
#         if key == _kb.Key.space:
#             shutdown_event.set()
#             return False
#         if key == _kb.Key.esc:
#             flags["abort"] = True
#             shutdown_event.set()
#             return False

#     listener = _kb.Listener(on_press=_on)
#     listener.start()
#     logger.info("Running. SPACE = end & freeze | ESC = abort.")
#     return listener
# # <<< keyboard controls

def _run_listener(shutdown_event, flags):
    """During an episode: SPACE pauses (freeze in place), RIGHT ends this episode (return to
    staged), ESC ends the whole session. Each sets shutdown_event so strategy.run() exits;
    the flags tell the episode loop which happened. None if pynput is absent."""
    try:
        from pynput import keyboard as _kb
    except Exception:  # noqa: BLE001
        return None

    def _on(key):
        if key == _kb.Key.space:
            flags["pause"] = True
            shutdown_event.set()
            return False
        if key == _kb.Key.right:
            flags["stop"] = True
            shutdown_event.set()
            return False
        if key == _kb.Key.esc:
            flags["abort"] = True
            shutdown_event.set()
            return False

    listener = _kb.Listener(on_press=_on)
    listener.start()
    logger.info("Running. SPACE = pause (hold pose) | RIGHT = end episode (to staged) | ESC = end session.")
    return listener

def _return_to_initial(ctx, duration_s: float = 3.0) -> None:
    """Interpolate the robot back to its staged/initial pose (mirrors the DSRL env)."""
    robot = ctx.hardware.robot_wrapper
    initial = getattr(ctx.hardware, "initial_position", None)
    if not initial:
        logger.info("No staged/initial_position on ctx.hardware; skipping return-to-staged.")
        return
    from lerobot.utils.robot_utils import precise_sleep
    fps = ctx.runtime.cfg.fps
    cur = {k: v for k, v in robot.get_observation().items() if k in initial}
    steps = max(int(duration_s * fps), 1)
    for s in range(1, steps + 1):
        t = s / steps
        robot.send_action({k: cur[k] * (1 - t) + initial[k] * t for k in cur})
        precise_sleep(1 / fps)


def _reset_policy(ctx) -> None:
    """Clear the policy's action queue + I/O processors so the next episode starts fresh."""
    policy_ctx = getattr(ctx, "policy", None)
    for attr in ("policy", "preprocessor", "postprocessor"):
        obj = getattr(policy_ctx, attr, None)
        if obj is not None and callable(getattr(obj, "reset", None)):
            obj.reset()

# >>> EMA action smoothing for jerky VLA policies (GR00T N1.7). Wraps the robot's
# send_action so each commanded action is low-pass filtered:
#     smoothed = a*action + (1-a)*prev_smoothed
# Alpha from env ROLLOUT_EMA_ALPHA (1.0 = off/default, ~0.15-0.3 typical). Runs
# BEFORE the robot's max_relative_target clamp (we smooth, then call the original,
# which clamps). Handles dict{name:val} or tensor/ndarray actions. Opt-in: a no-op
# unless the env var is set, so it never changes behavior for ACT etc. -anr
def _install_ema_smoothing(ctx):
    import os
    from collections import deque
    try:
        alpha = float(os.environ.get("ROLLOUT_EMA_ALPHA", "1.0"))
    except ValueError:
        alpha = 1.0
    if alpha >= 1.0:
        logger.info("EMA smoothing OFF (ROLLOUT_EMA_ALPHA=%s).", os.environ.get("ROLLOUT_EMA_ALPHA"))
        return
    if not (0.0 < alpha < 1.0):
        logger.warning("ROLLOUT_EMA_ALPHA=%s not in (0,1); disabling.", alpha)
        return

    # Walk ctx.hardware / runtime / data (NOT policy/processors — huge module graphs)
    # for the first object exposing a callable send_action.
    def _find():
        starts = [(getattr(ctx, n, None), f"ctx.{n}", 0) for n in ("hardware", "runtime", "data")]
        seen, q = set(), deque([(o, p, d) for (o, p, d) in starts if o is not None])
        while q:
            obj, path, depth = q.popleft()
            if id(obj) in seen:
                continue
            seen.add(id(obj))
            if callable(getattr(obj, "send_action", None)):
                return obj, path
            if depth >= 4:
                continue
            dd = getattr(obj, "__dict__", None)
            if not isinstance(dd, dict):
                continue
            for name, child in dd.items():
                if name.startswith("_") or child is None or isinstance(child, (str, int, float, bool, bytes)):
                    continue
                if isinstance(child, dict):
                    for v in child.values():
                        if v is not None and not isinstance(v, (str, int, float, bool, bytes)):
                            q.append((v, f"{path}.{name}[*]", depth + 1))
                elif isinstance(child, (list, tuple)):
                    for v in child:
                        if v is not None and not isinstance(v, (str, int, float, bool, bytes)):
                            q.append((v, f"{path}.{name}[*]", depth + 1))
                else:
                    q.append((child, f"{path}.{name}", depth + 1))
        return None, None

    robot, where = _find()
    if robot is None:
        logger.warning("EMA: no send_action under ctx.hardware/runtime/data; upload context.py.")
        return

    orig_send = robot.send_action
    state = {"last": None, "n": 0}

    def _ema(action):
        last = state["last"]
        state["n"] += 1
        if isinstance(action, dict):
            new, new_last, maxd, sample = {}, {}, 0.0, None
            for k, v in action.items():
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    new[k] = v
                    continue
                pv = last.get(k) if isinstance(last, dict) else None
                sv = fv if pv is None else alpha * fv + (1.0 - alpha) * pv
                if abs(sv - fv) >= maxd:
                    maxd, sample = abs(sv - fv), (k, fv, sv)
                new[k] = sv
                new_last[k] = sv
            state["last"] = new_last
            if state["n"] % 15 == 1:
                logger.info("EMA n=%d max|raw-smoothed|=%.4f  e.g. %s %.4f->%.4f",
                            state["n"], maxd, sample[0] if sample else "-",
                            sample[1] if sample else 0.0, sample[2] if sample else 0.0)
            return orig_send(new)
        import numpy as _np
        is_t = hasattr(action, "detach")
        a = action.detach().to("cpu").numpy() if is_t else _np.asarray(action, dtype=_np.float32)
        sm = a.copy() if last is None else (alpha * a + (1.0 - alpha) * last)
        state["last"] = sm.copy()
        if state["n"] % 15 == 1:
            logger.info("EMA n=%d max|raw-smoothed|=%.4f", state["n"], float(_np.abs(sm - a).max()))
        if is_t:
            import torch as _torch
            return orig_send(_torch.from_numpy(sm).to(dtype=action.dtype, device=action.device))
        return orig_send(sm.astype(a.dtype))

    robot.send_action = _ema
    logger.info("EMA action smoothing ON (alpha=%.3f) — wrapped %s.send_action", alpha, where)
# <<< EMA action smoothing

def _probe_policy(ctx):
    from collections import deque
    seen, q = set(), deque([(getattr(ctx, n, None), 0) for n in ("policy", "runtime", "hardware", "data")])
    while q:
        obj, d = q.popleft()
        if obj is None or id(obj) in seen:
            continue
        seen.add(id(obj))
        cfg = getattr(obj, "config", None)
        if callable(getattr(obj, "select_action", None)) and cfg is not None and getattr(cfg, "chunk_size", None) is not None:
            logger.info(
                "PROBE policy=%s type=%s chunk_size=%s n_action_steps=%s temporal_ensemble_coeff=%s _action_queue_steps=%s",
                type(obj).__name__, getattr(cfg, "type", "?"),
                getattr(cfg, "chunk_size", "?"), getattr(cfg, "n_action_steps", "?"),
                getattr(cfg, "temporal_ensemble_coeff", None), getattr(obj, "_action_queue_steps", "n/a"),
            )
            return
        if d < 4 and isinstance(getattr(obj, "__dict__", None), dict):
            for nm, ch in vars(obj).items():
                if not nm.startswith("_") and ch is not None and not isinstance(ch, (str, int, float, bool, bytes)):
                    q.append((ch, d + 1))
    logger.warning("PROBE: policy not found on ctx")

def _install_inference_probe(ctx):
    import time as _t
    from collections import deque
    pol, seen, q = None, set(), deque([(getattr(ctx, n, None), 0) for n in ("policy", "runtime", "hardware", "data")])
    while q:
        obj, d = q.popleft()
        if obj is None or id(obj) in seen:
            continue
        seen.add(id(obj))
        if callable(getattr(obj, "predict_action_chunk", None)):
            pol = obj; break
        if d < 4 and isinstance(getattr(obj, "__dict__", None), dict):
            for nm, ch in vars(obj).items():
                if not nm.startswith("_") and ch is not None and not isinstance(ch, (str, int, float, bool, bytes)):
                    q.append((ch, d + 1))
    if pol is None:
        logger.warning("INFERPROBE: predict_action_chunk not found"); return
    orig, st = pol.predict_action_chunk, {"n": 0, "t": _t.perf_counter()}
    # def _w(*a, **k):
    #     import time as _t2
    #     now = _t2.perf_counter(); st["n"] += 1
    #     logger.info("INFERPROBE heavy inference #%d  (+%.2fs since last)", st["n"], now - st["t"]); st["t"] = now
    #     return orig(*a, **k)
    def _w(*a, **k):
        import time as _t2
        t0 = _t2.perf_counter()
        gap = t0 - st["t"]
        result = orig(*a, **k)          # the real GR00T forward
        dur = _t2.perf_counter() - t0
        st["n"] += 1
        logger.info("INFERPROBE #%d  dur=%.3fs  (+%.2fs since last)", st["n"], dur, gap)
        st["t"] = t0
        return result    
    pol.predict_action_chunk = _w

# >>> hand-observation-per-chunk (pi0.5): the Surge hand read (~100 ms, per_joint AT+GJA?)
# is the loop bottleneck, yet pi0.5's select_action IGNORES the observation on every tick
# except when its action queue is empty (the re-plan tick). So read the hand only then; on
# the other n_action_steps-1 ticks serve the hand keys from the robot's own last-good values
# (self._last_hand_deg), which get_observation already uses to build the dict. Arm + cameras
# still read fresh every tick. Opt-in via ROLLOUT_HAND_PER_CHUNK=1 so record/teleop (which
# need every hand read) are untouched. -anr
def _install_hand_per_chunk(ctx):
    import os
    from collections import deque
    if os.environ.get("ROLLOUT_HAND_PER_CHUNK", "0") not in ("1", "true", "True"):
        logger.info("Hand-per-chunk OFF (set ROLLOUT_HAND_PER_CHUNK=1 to enable).")
        return

    def _find(pred):
        seen, q = set(), deque((getattr(ctx, n, None), 0) for n in ("hardware", "policy", "runtime", "data"))
        while q:
            o, d = q.popleft()
            if o is None or id(o) in seen:
                continue
            seen.add(id(o))
            if pred(o):
                return o
            if d < 6 and isinstance(getattr(o, "__dict__", None), dict):
                for nm, ch in vars(o).items():
                    if nm.startswith("_") or ch is None or isinstance(ch, (str, int, float, bool, bytes)):
                        continue
                    if isinstance(ch, dict):
                        q.extend((v, d + 1) for v in ch.values())
                    elif isinstance(ch, (list, tuple)):
                        q.extend((v, d + 1) for v in ch)
                    else:
                        q.append((ch, d + 1))
        return None

    # The Surge robot (with _hand/_last_hand_deg) sits behind robot_wrapper.inner, and
    # `inner` is a property (not in __dict__), so the generic _find BFS can't reach it.
    # Chase the wrapper chain explicitly — getattr follows properties.
    robot = None
    _node = getattr(getattr(ctx, "hardware", None), "robot_wrapper", None)
    _seen = set()
    for _ in range(8):
        if _node is None or id(_node) in _seen:
            break
        _seen.add(id(_node))
        if hasattr(_node, "_hand") and hasattr(_node, "_last_hand_deg"):
            robot = _node
            break
        _node = getattr(_node, "inner", None)    
    policy = _find(lambda o: isinstance(getattr(o, "_action_queue", None), deque))
    if robot is None or policy is None:
        logger.warning("Hand-per-chunk NOT installed (robot=%s policy=%s).",
                       robot is not None, policy is not None)
        return

    hand = robot._hand
    orig_fast = hand.get_angle_fast
    orig_burst = getattr(hand, "get_angles_burst", None)
    st = {"reads": 0, "skips": 0}

    def _replan_now():
        # queue empty at obs time -> this tick's select_action re-plans and consumes the
        # hand; non-empty -> it pops a cached action and ignores the observation.
        return len(policy._action_queue) == 0

    def _log():
        if st["reads"] and st["reads"] % 60 == 0:
            logger.info("Hand-per-chunk: %d real reads / %d skipped (~1:%.0f).",
                        st["reads"], st["skips"], st["skips"] / max(st["reads"], 1))

    def _fast(code, *a, **k):
        if _replan_now():
            st["reads"] += 1; _log()
            return orig_fast(code, *a, **k)
        st["skips"] += 1
        return robot._last_hand_deg[code]          # cached deg, in-range -> robot holds it

    hand.get_angle_fast = _fast

    if callable(orig_burst):
        def _burst(codes, *a, **k):
            if _replan_now():
                st["reads"] += 1; _log()
                return orig_burst(codes, *a, **k)
            st["skips"] += 1
            return {c: robot._last_hand_deg[c] for c in codes}
        hand.get_angles_burst = _burst

    logger.info("Hand-per-chunk ON — hand read only when pi0.5 re-plans (action queue empty).")
# <<< hand-observation-per-chunk

@parser.wrap()
def rollout(cfg: RolloutConfig):
    """Main entry point for policy deployment."""
    init_logging()

    import logging as _lg
    class _NoSlowLoop(_lg.Filter):
        def filter(self, record):
            return "Control loop is running slower" not in record.getMessage()
    _f = _NoSlowLoop()
    for _h in _lg.getLogger().handlers:
        _h.addFilter(_f)
    _lg.getLogger("lerobot.utils.cycle_timer").addFilter(_f)

    if cfg.display_data:
        logger.info(
            "Initializing %s visualization (ip=%s, port=%s)",
            cfg.display_mode,
            cfg.display_ip,
            cfg.display_port,
        )
        init_visualization(cfg.display_mode, session_name="rollout", ip=cfg.display_ip, port=cfg.display_port)

    signal_handler = ProcessSignalHandler(use_threads=True, display_pid=False)
    shutdown_event = signal_handler.shutdown_event
    if not isinstance(shutdown_event, threading.Event):
        raise RuntimeError("ProcessSignalHandler(use_threads=True) must hand out a threading.Event")
    if cfg.interactive:
        # /reset and /stop end the control loop via the local flag; process signals still
        # propagate through the parent event.
        shutdown_event = LinkedEvent(shutdown_event)

    logger.info("Building rollout context...")
    ctx = build_rollout_context(cfg, shutdown_event)

    _install_ema_smoothing(ctx)  # EMA low-pass on commanded actions; env ROLLOUT_EMA_ALPHA
    _probe_policy(ctx)         # <-- add this diagnostics only: temp
    _install_inference_probe(ctx) #diagnostics
    _install_hand_per_chunk(ctx)  # hand read only on pi0.5 re-plan; env ROLLOUT_HAND_PER_CHUNK=1

    strategy = create_strategy(cfg.strategy)
    logger.info("Rollout strategy: %s", cfg.strategy.type)
    logger.info(
        "Robot: %s | FPS: %.0f | Duration: %s",
        cfg.robot.type if cfg.robot else "?",
        cfg.fps,
        f"{cfg.duration}s" if cfg.duration > 0 else "infinite",
    )

    try:
        strategy.setup(ctx)
        if cfg.interactive:
            logger.info("Rollout setup complete — starting interactive session (robot idle until /start)")
            InteractiveSession(strategy, ctx).run()
        else:
            # #logger.info("Rollout setup complete, starting rollout...")
            # #strategy.run(ctx)
            # # >>> SPACE-driven controls: start / end+freeze / park; ESC aborts. -anr
            # _k = _space_gate("Ready. Press SPACE to start the rollout (ESC to cancel).")
            # if _k == "esc":
            #     logger.info("Rollout cancelled before start.")
            #     return  # outer finally still runs teardown
            # _flags = {"abort": False}
            # _listener = _run_listener(shutdown_event, _flags) if _k == "space" else None
            # try:
            #     logger.info("Rollout setup complete, starting rollout...")
            #     strategy.run(ctx)
            # finally:
            #     if _listener is not None:
            #         _listener.stop()
            # if _k == "space" and not _flags["abort"]:
            #     try:
            #         ctx.policy.inference.pause()
            #     except Exception:  # noqa: BLE001
            #         pass
            #     _space_gate("Run finished — holding final pose. SPACE to return to staged (ESC to quit).")
            # # <<< SPACE-driven controls
            # >>> episode loop: SPACE starts each episode, RIGHT ends it and continues to the
            # next, ESC stops the session. Mirrors train_rlt's reset cadence. -anr
            # >>> episode loop. Idle: SPACE starts a new episode, ESC ends the session.
            # Running: SPACE pauses (freeze in place), RIGHT ends the episode (return to
            # staged, session continues), ESC ends the session wherever the robot is. -anr
            logger.info("Rollout setup complete.")
            at_staged = True          # strategy.setup leaves the robot at the staged pose
            episode = 0
            while True:
                _k = _space_gate(f"Idle. SPACE to start episode {episode}  (ESC = end session).")
                if _k == "esc":
                    logger.info("ESC: ending session.")
                    break
                if not at_staged:
                    _return_to_initial(ctx)        # came from a pause: re-stage before running
                _reset_policy(ctx)                 # fresh policy queue for the new episode
                at_staged = False
                shutdown_event.clear()
                _flags = {"abort": False, "pause": False, "stop": False}
                _listener = _run_listener(shutdown_event, _flags)
                try:
                    logger.info("Episode %d running...", episode)
                    strategy.run(ctx)
                finally:
                    if _listener is not None:
                        _listener.stop()
                if _flags["abort"]:
                    logger.info("ESC: ending session (robot holds current pose).")
                    break
                if _flags["pause"]:
                    logger.info("SPACE: paused, holding pose. SPACE to start the next episode.")
                    continue                       # at_staged stays False: next start re-stages
                if _flags["stop"]:
                    logger.info("RIGHT: episode %d ended, returning to staged.", episode)
                    _return_to_initial(ctx); at_staged = True
                    episode += 1
                    continue
                if shutdown_event.is_set():
                    logger.info("Shutdown signal: ending session.")
                    break
                if _k == "skip":
                    logger.warning("No keyboard (pynput) — ran one episode; stopping.")
                    break
                logger.info("Episode %d finished (duration), returning to staged.", episode)
                _return_to_initial(ctx); at_staged = True
                episode += 1
            # <<< episode loop           
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    finally:
        strategy.teardown(ctx)
        if cfg.display_data:
            shutdown_visualization(cfg.display_mode)

    logger.info("Rollout finished")


def main():
    """CLI entry point for ``lerobot-rollout``."""

    import os
    import sys
    # Pull our custom --ema_alpha out of argv before draccus parses RolloutConfig
    # (draccus rejects unknown keys). We stash it in the env var that
    # _install_ema_smoothing already reads, so nothing else changes. -anr
    _argv, i = [], 0
    while i < len(sys.argv):
        a = sys.argv[i]
        if a in ("--ema_alpha", "--ema-alpha") and i + 1 < len(sys.argv):
            os.environ["ROLLOUT_EMA_ALPHA"] = sys.argv[i + 1]
            i += 2
            continue
        if a.startswith("--ema_alpha=") or a.startswith("--ema-alpha="):
            os.environ["ROLLOUT_EMA_ALPHA"] = a.split("=", 1)[1]
            i += 1
            continue
        if a in ("--hand_per_chunk", "--hand-per-chunk") and i + 1 < len(sys.argv):
            os.environ["ROLLOUT_HAND_PER_CHUNK"] = sys.argv[i + 1]
            i += 2
            continue
        if a.startswith("--hand_per_chunk=") or a.startswith("--hand-per-chunk="):
            os.environ["ROLLOUT_HAND_PER_CHUNK"] = a.split("=", 1)[1]
            i += 1
            continue        
        _argv.append(a)
        i += 1
    sys.argv = _argv

    register_third_party_plugins()
    rollout()


if __name__ == "__main__":
    main()
