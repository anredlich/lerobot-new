#!/usr/bin/env python
"""RLT training (single process) with checkpoint save/resume.

Drives RLTEnv with the TD3+BC chunk actor-critic in one process. Each chunk step composes
the executed chunk = (warmup/explore ? pi0.5 reference : actor.mean) + correlated exploration
noise, runs it on the robot, stores the chunk transition, and does utd_ratio critic updates
(delayed actor + soft targets inside the algorithm). Checkpoints under
outputs/train_rlt/<run>/ capture the full algorithm state (nets + targets + optimizers).

Schedule (episode units), independent gates like DSRL:
  - start_learning_after_episodes: when algo.update() begins (critic/actor learn on warmup data)
  - warmup_episodes:               when the actor starts DRIVING (before this, execute reference)
explore_only forces reference+noise for the whole run and skips all learning -- the exploration
probe: does upping the (output-space, normalized) noise push the hand to succeed where pi0.5 won't.

Q logging: every chunk logs the reduced Q(obs, executed_chunk); every learning episode logs the
spread of Q over k noised-reference draws at the start obs (critic action-sensitivity).
"""
import json
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Event

import torch

import lerobot_robot_trossen_surge.config_widowxai_follower_surge  # noqa: F401
import lerobot.cameras.realsense  # noqa: F401

from lerobot.configs import parser
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.rollout.configs import RolloutConfig
from lerobot.rollout.context import build_rollout_context
from lerobot.utils.constants import OBS_STATE

from lerobot.policies.dsrl.configuration_dsrl import DSRLRewardConfig
from lerobot.policies.dsrl.controller import KeyboardEpisodeController

from lerobot.policies.rlt.configuration_rlt import RLTConfig, RLTAlgorithmConfig
from lerobot.policies.rlt.env import RLTEnv
from lerobot.policies.rlt.algorithm_rlt import RLTAlgorithm
from lerobot.policies.rlt.replay_buffer import ChunkReplayBuffer
from lerobot.policies.rlt.reference_edit import add_chunk_noise


REWARD_PRESETS = {
    "hard_fail": DSRLRewardConfig.hard_fail,
    "pi0_minimum_time": DSRLRewardConfig.pi0_minimum_time,
    "widowx_zero_one": DSRLRewardConfig.widowx_zero_one,
    # "graded" built in _build_reward_cfg so graded_rewards can be passed through
}

# fields that define the networks/env; locked to the checkpoint's values on resume
_MODEL_FIELDS = ("policy_path", "chunk_len", "action_dim", "n_action_steps",
                 "image_size", "discount", "reward_mode")


@dataclass
class RLTTrainConfig:
    # frozen VLA / env
    policy_path: str = "/home/trossen/lerobot_trossen/outputs/train/pi05_mug_bf16_full_03_inference_40"
    task: str = "pick up mug"
    action_dim: int = 12
    chunk_len: int = 20
    n_action_steps: int = 20
    image_size: int = 128
    episode_max_chunks: int = 15            # per-episode chunk cap (timeout -> truncate)
    reobserve_each_step: bool = True        # False -> read slow hand obs once per chunk (faster rollout)
    # reward
    reward_mode: str = "graded"
    graded_rewards: tuple = (1.0, 0.7, 0.3, 0.0)   # (a, b, d, c) = (UP, RIGHT, LEFT, DOWN)
    discount: float = 0.95                  # per chunk-step (matches DSRL)
    # RL / training
    batch_size: int = 256
    buffer_capacity: int = 20_000
    explore_noise_scale: float = 0.15       # normalized OUTPUT-space noise (the live exploration lever)
    explore_noise_correlated: bool = True   # per-dim draw held across the chunk (avoids iid self-cancel)
    persist_buffer: bool = False            # images make buffer.pt large; off by default
    bc_weight: float = 5.0
    q_weight: float = 1.0
    smooth_weight: float = 50.0
    utd_ratio: int = 2
    reference_dropout_prob: float = 0.0    
    # schedule (episode units)
    explore_only: bool = False              # reference+noise for the whole run, no actor, no learning
    warmup_episodes: int = 100              # reference drives before this; actor drives after
    start_learning_after_episodes: int | None = None   # None -> warmup_episodes // 2
    max_training_episodes: int = 300
    save_every_episodes: int = 10
    q_spread_samples: int = 16
    device: str = "cuda"
    # run / io
    dry_run: bool = True
    output_root: str = "/home/trossen/lerobot_trossen/outputs/train_rlt"
    run_name: str = ""
    resume_from: str = ""

    def __post_init__(self):
        if self.start_learning_after_episodes is None:
            self.start_learning_after_episodes = self.warmup_episodes // 2

# ============================ RUN MODE ============================
# Pick one. All three share the TRAIN defaults below; the dict overrides
# only the fields that differ, so there's nothing to cut/paste.
#   training   : actor drives after warmup, learning ON, exploration noise ON,
#                saves + persists buffer, resumes rlt_mug_01.
#   evaluation : actor drives DETERMINISTICALLY (noise 0), learning OFF, no save/persist
#                -> clean read of the learned actor.
#   vla_only   : reference (pi0.5) drives deterministically (noise 0), no actor,
#                no learning, no save -> the baseline to compare evaluation against.
MODE = "evaluation"        # "training" (default) | "evaluation" | "vla_only"
_MODE_OVERRIDES = {
    "training": {},
    "evaluation": dict(
        explore_only=False,
        explore_noise_scale=0.0,
        warmup_episodes=0,                     # actor drives from the first episode
        start_learning_after_episodes=10**9,   # learning OFF
        persist_buffer=False,
        save_every_episodes=10**9,             # don't checkpoint during eval
        max_training_episodes=10**9,           # run until ESC (episode_count resumes high)
        run_name="rlt_mug_eval",               # separate dir -> never clobbers training
    ),
    "vla_only": dict(
        explore_only=True,                     # reference drives, no actor, no learning
        explore_noise_scale=0.0,
        persist_buffer=False,
        save_every_episodes=10**9,
        max_training_episodes=10**9,
        run_name="rlt_mug_vla",
    ),
}

# >>> EDIT for a run <<<
# 1) First: dry_run=True to validate the whole loop against the real ctx without moving the robot.
# 2) Then exploration probe: dry_run=False, explore_only=True, sweep explore_noise_scale (0.15->0.25->0.35),
#    optionally reobserve_each_step=False to test the faster rollout.
# 3) Then a real run: explore_only=False with the warmup/learning schedule below.
TRAIN = RLTTrainConfig(
    # frozen VLA / env
    policy_path="/home/trossen/lerobot_trossen/outputs/train/pi05_mug_bf16_full_03_inference_40",
    task="pick up mug",
    action_dim=12,
    chunk_len=20,
    n_action_steps=20,
    image_size=128,
    episode_max_chunks=15,
    reobserve_each_step=True,            # matched (slow) rate — NOT the fast hand-per-chunk mode
    # reward
    reward_mode="graded",
    graded_rewards=(1.0, 0.7, 0.3, 0.0), # a=UP, b=RIGHT, d=LEFT, c=DOWN
    discount=0.95,
    # RL / training
    batch_size=128, #64,                 # ~5 chunks/episode last run -> ~100 transitions by ep 20
    buffer_capacity=20_000,
    explore_noise_scale=0.025, #0.05,
    explore_noise_correlated=True,
    persist_buffer=True,                 # survive every stop/resume
    bc_weight = 5.0,                     # BC anchor strength (was effectively 1.0)
    q_weight = 1.0,                      # Q-maximization weight
    smooth_weight=50.0,
    utd_ratio = 2,                       # gradient steps per chunk (was 5; lower = less critic overfit)
    reference_dropout_prob = 0.0,        # 0 = BC on the whole batch (0.5 let half the batch drift)    
    # schedule (episodes)
    explore_only=False,
    start_learning_after_episodes=20,    # collect 0-19; learn (reference still driving) 20-39
    warmup_episodes=120,                 # actor takes over at episode
    max_training_episodes=400,
    save_every_episodes=5,               # frequent checkpoints = safe to stop anytime
    q_spread_samples=16,
    # run / io
    device="cuda",
    dry_run=False,
    output_root="/home/trossen/lerobot_trossen/outputs/train_rlt",
    run_name="rlt_mug_01",               # FIXED name -> one run dir across restarts
    resume_from="/home/trossen/lerobot_trossen/outputs/train_rlt/rlt_mug_01/checkpoints/last", # EMPTY only for the first launch (see below)
)
for _k, _v in _MODE_OVERRIDES[MODE].items():
    setattr(TRAIN, _k, _v)
print(f"[mode] {MODE}  run_name={TRAIN.run_name}")

ARGS = [
    "--strategy.type=base", "--inference.type=sync",
    f"--policy.path={TRAIN.policy_path}", "--policy.n_action_steps=20", "--device=cuda",
    "--robot.type=widowxai_follower_robot_surge",
    "--robot.ip_address=192.168.1.3", "--robot.id=follower",
    '--robot.cameras={ cam_right_wrist: {type: intelrealsense, serial_number_or_name: "260522279125", width: 640, height: 480, fps: 30, rotation: 180}, cam_left_wrist: {type: intelrealsense, serial_number_or_name: "260522278146", width: 640, height: 480, fps: 30}, cam_high: {type: intelrealsense, serial_number_or_name: "260522274929", width: 640, height: 480, fps: 30} }',
    "--robot.staged_positions=[0, 0.261799, 0.261799, 0, 0, 0, 0.04]",
    "--robot.max_relative_target=0.1", "--task=pick up mug", "--fps=30",
    "--duration=60", "--return_to_initial_position=true", "--display_data=false",
]


def _input_features_from_env(env, tcfg):
    feats = {k: PolicyFeature(type=FeatureType.VISUAL, shape=(3, tcfg.image_size, tcfg.image_size))
             for k in env.spec.camera_keys}
    feats[OBS_STATE] = PolicyFeature(type=FeatureType.STATE, shape=(env.spec.state_dim,))
    return feats


def _build_reward_cfg(tcfg):
    if tcfg.reward_mode == "graded":
        return DSRLRewardConfig.graded(discount=tcfg.discount, rewards=tuple(tcfg.graded_rewards))
    return REWARD_PRESETS[tcfg.reward_mode](discount=tcfg.discount)


def _q_reduced(algorithm, obs, chunk):
    """Clipped double-Q (min over critics) for a chunk. obs/chunk already on device."""
    return algorithm.critic(obs, chunk).min(dim=0).values            # (B,)


def _q_online(algorithm, obs, exec_chunk, device):
    with torch.no_grad():
        o = {k: v.to(device) for k, v in obs.items()}
        return _q_reduced(algorithm, o, exec_chunk.to(device)).item()


def _log_spread(algorithm, obs, ref, scale, device, episode_count, k):
    """Spread of reduced Q over k noised-reference draws at a fixed obs -> action-sensitivity."""
    with torch.no_grad():
        o = {key: v.to(device).expand(k, *v.shape[1:]).contiguous() for key, v in obs.items()}
        refk = ref.to(device).expand(k, *ref.shape[1:]).contiguous()
        q = _q_reduced(algorithm, o, add_chunk_noise(refk, scale, correlated=True))   # (k,)
        print(f"   [Q-spread @ep{episode_count} start]  mean={q.mean():.3f}  std={q.std():.3f}  "
              f"min={q.min():.3f}  max={q.max():.3f}")


def save_checkpoint(run_dir, episode, step, algorithm, buffer, tcfg, reward_cfg, metrics):
    ckpt = run_dir / "checkpoints" / f"{episode:08d}"
    ckpt.mkdir(parents=True, exist_ok=True)
    torch.save(algorithm.state_dict(), ckpt / "algorithm.pt")        # nets + targets + optimizers
    (ckpt / "config.json").write_text(json.dumps(
        {"episode": episode, "step": step, "train_cfg": asdict(tcfg), "reward_cfg": asdict(reward_cfg),
         "env_args": ARGS, "metrics": metrics}, indent=2, default=str))
    if tcfg.persist_buffer:
        torch.save(buffer.state_dict(), run_dir / "buffer.pt")
    last = run_dir / "checkpoints" / "last"
    last.unlink(missing_ok=True)
    last.symlink_to(ckpt.name)
    print(f"[ckpt] episode {episode} (step {step}) -> {ckpt}")


def load_checkpoint(ckpt_dir, algorithm, buffer, tcfg):
    ckpt_dir = Path(ckpt_dir)
    meta = json.loads((ckpt_dir / "config.json").read_text())
    algorithm.load_state_dict(torch.load(ckpt_dir / "algorithm.pt", map_location=tcfg.device))
    bpath = ckpt_dir.parent.parent / "buffer.pt"
    if bpath.exists():
        buffer.load_state_dict(torch.load(bpath, map_location="cpu"))
        print(f"[ckpt] restored buffer ({len(buffer)} transitions)")
    return int(meta.get("episode", 0)), int(meta["step"])


@parser.wrap()
def main(cfg: RolloutConfig):
    tcfg = TRAIN
    resume = bool(tcfg.resume_from)
    if resume:
        saved = json.loads((Path(tcfg.resume_from) / "config.json").read_text())["train_cfg"]
        for f in _MODEL_FIELDS:
            setattr(tcfg, f, saved[f])
        print(f"[resume] model params locked to {tcfg.resume_from}")

    reward_cfg = _build_reward_cfg(tcfg)
    run_dir = Path(tcfg.output_root) / (tcfg.run_name or time.strftime("%Y%m%d_%H%M%S"))
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"[run] {run_dir}  mode={tcfg.reward_mode}  explore_only={tcfg.explore_only}  dry_run={tcfg.dry_run}")

    ctx = build_rollout_context(cfg, Event())
    controller = KeyboardEpisodeController().start()
    rlt_cfg = RLTConfig(vla_checkpoint=tcfg.policy_path, action_dim=tcfg.action_dim,
                        chunk_len=tcfg.chunk_len, n_action_steps=tcfg.n_action_steps,
                        image_size=tcfg.image_size)
    env = RLTEnv(ctx, rlt_cfg, reward_cfg, task=tcfg.task, dry_run=tcfg.dry_run,
                 max_steps=tcfg.episode_max_chunks, image_size=tcfg.image_size,
                 controller=controller, wait_for_start=True,
                 reobserve_each_step=tcfg.reobserve_each_step)

    feats = _input_features_from_env(env, tcfg)
    algo_cfg = RLTAlgorithmConfig(chunk_len=tcfg.chunk_len, action_dim=tcfg.action_dim,
                                  proprio_dim=env.spec.state_dim, gamma=tcfg.discount,
                                  bc_weight=tcfg.bc_weight, q_weight=tcfg.q_weight,
                                  utd_ratio=tcfg.utd_ratio)
    algo_cfg.reference_dropout_prob = tcfg.reference_dropout_prob
    algo_cfg.smooth_weight = tcfg.smooth_weight
    algorithm = RLTAlgorithm(feats, algo_cfg, device=tcfg.device)
    algorithm.actor.train()
    algorithm.critic.train()

    buffer = ChunkReplayBuffer(capacity=tcfg.buffer_capacity, device=tcfg.device, storage_device="cpu")

    import logging as _logging
    class _NoClampSpam(_logging.Filter):
        def filter(self, record):
            return "Relative goal position magnitude" not in record.getMessage()
    _logging.getLogger("lerobot.robots.utils").addFilter(_NoClampSpam())

    start_episode, start_step = (0, 0)
    if resume:
        start_episode, start_step = load_checkpoint(tcfg.resume_from, algorithm, buffer, tcfg)
        print(f"[resume] continuing from episode {start_episode} (step {start_step})")

    last_metrics, outcomes = {}, Counter()
    step, episode_count = start_step, start_episode
    last_ckpt_episode = episode_count
    try:
        obs, ref = env.reset()
        while episode_count < tcfg.max_training_episodes:
            if controller.stop_event.is_set():
                print("ESC: stopping"); break

            learning = (not tcfg.explore_only) and (episode_count >= tcfg.start_learning_after_episodes)
            drive_actor = (not tcfg.explore_only) and (episode_count >= tcfg.warmup_episodes)
            with torch.no_grad():
                base = algorithm.actor.mean(obs, ref.to(tcfg.device)) if drive_actor else ref.to(tcfg.device)
                exec_chunk = add_chunk_noise(base, tcfg.explore_noise_scale,
                                             correlated=tcfg.explore_noise_correlated)
            q_online = _q_online(algorithm, obs, exec_chunk, tcfg.device)
            next_obs, next_ref, reward, terminated, truncated, info = env.step(exec_chunk)
            buffer.add(obs, ref, exec_chunk, reward, next_obs, next_ref, terminated)
            obs, ref = next_obs, next_ref
            step += 1

            line = (f"ep {episode_count} step {step}: outcome={info['outcome']} r={reward} "
                    f"buf={len(buffer)} Q={q_online:.3f}")
            if learning and buffer.ready(tcfg.batch_size):
                stats = {}
                for _ in range(algo_cfg.utd_ratio):
                    stats = algorithm.update(buffer.sample(tcfg.batch_size))
                last_metrics = {k: round(v, 4) for k, v in stats.items()}
                line += f" losses={last_metrics}"
            print(line)

            if terminated or truncated:
                episode_count += 1
                outcomes[info["outcome"]] += 1
                if not learning: #tcfg.explore_only:
                    succ = sum(v for k, v in outcomes.items() if reward_cfg.is_success(k))
                    print(f"   [explore tally @ep{episode_count}] {dict(outcomes)}  successes={succ}")
                if episode_count % tcfg.save_every_episodes == 0:
                    save_checkpoint(run_dir, episode_count, step, algorithm, buffer, tcfg, reward_cfg, last_metrics)
                    last_ckpt_episode = episode_count
                if episode_count < tcfg.max_training_episodes:
                    obs, ref = env.reset()
                    if learning:
                        _log_spread(algorithm, obs, ref, tcfg.explore_noise_scale,
                                    tcfg.device, episode_count, tcfg.q_spread_samples)
    finally:
        try:
            if episode_count != last_ckpt_episode:
                save_checkpoint(run_dir, episode_count, step, algorithm, buffer, tcfg, reward_cfg, last_metrics)
        except Exception as e:
            print(f"[ckpt] final save failed: {e}")
        env.close()
        if ctx.hardware.robot_wrapper.inner.is_connected:
            ctx.hardware.robot_wrapper.inner.disconnect()
            print("robot disconnected")


if __name__ == "__main__":
    sys.argv = [sys.argv[0]] + ARGS
    main()
