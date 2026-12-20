#!/usr/bin/env python
"""DSRL training (single process) with checkpoint save/resume.

Drives DSRLEnv with the /rl SAC core (GaussianActorPolicy + SACAlgorithm + ReplayBuffer)
in one process. Checkpoints under outputs/train_dsrl/<run>/ capture everything needed to
resume or evaluate/compare. Training/reward mode is one knob: TRAIN.reward_mode.

Q logging: every chunk logs Q(obs, noise_used) at decision time and the temperature
(alpha); every episode logs the spread of Q over N(0,I) noise draws at the start obs.
"""
import json
import sys
import time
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

from lerobot.rl.buffer import ReplayBuffer
from lerobot.rl.algorithms.factory import make_algorithm
from lerobot.policies.gaussian_actor.modeling_gaussian_actor import GaussianActorPolicy

from lerobot.policies.dsrl.env import DSRLEnv
from lerobot.policies.dsrl.configuration_dsrl import (
    DSRLConfig, DSRLRewardConfig, make_dsrl_actor_config, make_dsrl_sac_config,
)
from lerobot.policies.dsrl.controller import KeyboardEpisodeController


REWARD_PRESETS = {
    "hard_fail": DSRLRewardConfig.hard_fail,                # -1/step, 0 success(term), fail=-1/(1-g)(term)
    "pi0_minimum_time": DSRLRewardConfig.pi0_minimum_time,  # -1/step, 0 success(term), fail/timeout truncate
    "widowx_zero_one": DSRLRewardConfig.widowx_zero_one,    # 0/step, +1 success(term), fail/timeout truncate
    # "graded" built in main() so graded_rewards can be passed through
}

# fields that define the networks/env; locked to the checkpoint's values on resume
_MODEL_FIELDS = ("policy_path", "noise_scheme", "action_magnitude", "n_action_steps",
                 "image_size", "discount", "reward_mode")


@dataclass
class DSRLTrainConfig:
    # frozen VLA / env
    policy_path: str = "/home/trossen/lerobot_trossen/outputs/train/pi05_mug_bf16_full_03_inference_40"
    task: str = "pick up mug"
    noise_scheme: str = "repeat"
    action_magnitude: float = 2.5
    n_action_steps: int = 20
    image_size: int = 128
    episode_max_chunks: int = 5             # per-episode chunk cap (timeout -> truncate)
    # RL / training mode
    reward_mode: str = "hard_fail"          # <<< training-mode knob (REWARD_PRESETS or "graded")
    graded_rewards: tuple = (1.0, 0.7, 0.3, 0.0)   # (a, b, d, c) for reward_mode="graded"
    discount: float = 0.95
    batch_size: int = 256
    buffer_capacity: int = 20_000           # RAM-bound: ~0.6 MB/transition (3x 128x128 imgs) -> ~12 GB full
    # schedule (episode units)
    warmup_episodes: int = 20               # N(0,I) base-policy episodes before the SAC actor drives
    start_learning_after_episodes: int | None = None   # None -> warmup_episodes // 2
    max_training_episodes: int = 100        # total episodes for the run
    save_every_episodes: int = 10           # checkpoint cadence, in episodes
    q_spread_samples: int = 16              # N(0,I) draws for the per-episode Q action-sensitivity probe
    device: str = "cuda"
    # run / io
    dry_run: bool = True
    output_root: str = "/home/trossen/lerobot_trossen/outputs/train_dsrl"
    run_name: str = ""                      # "" -> timestamp
    resume_from: str = ""                   # checkpoint dir to resume from

    def __post_init__(self):
        if self.start_learning_after_episodes is None:
            self.start_learning_after_episodes = self.warmup_episodes // 2


# >>> EDIT for a run <<<   (fresh graded run: 100-episode warmup, learn from 20, actor drives after 100)
TRAIN = DSRLTrainConfig(dry_run=False, reward_mode="graded", episode_max_chunks=15,
                        warmup_episodes=100, start_learning_after_episodes=20,
                        max_training_episodes=300, save_every_episodes=10)

ARGS = [
    "--strategy.type=base", "--inference.type=sync",
    f"--policy.path={TRAIN.policy_path}", "--policy.n_action_steps=20", "--device=cuda",
    "--robot.type=widowxai_follower_robot_surge",
    "--robot.ip_address=192.168.1.3", "--robot.id=follower",
    '--robot.cameras={ cam_right_wrist: {type: intelrealsense, serial_number_or_name: "260522279125", width: 640, height: 480, fps: 30, rotation: 180}, cam_left_wrist: {type: intelrealsense, serial_number_or_name: "260522278146", width: 640, height: 480, fps: 30}, cam_high: {type: intelrealsense, serial_number_or_name: "260522274929", width: 640, height: 480, fps: 30} }',
    "--robot.staged_positions=[0, 0.261799, 0.261799, 0, 0, 0, 0.04]",
    "--robot.max_relative_target=0.25", "--task=pick up mug", "--fps=30",
    "--duration=60", "--return_to_initial_position=true", "--display_data=false",
]


def _actor_cfg_from_env(env, tcfg):
    feats = {k: PolicyFeature(type=FeatureType.VISUAL, shape=(3, tcfg.image_size, tcfg.image_size))
             for k in env.spec.camera_keys}
    feats[OBS_STATE] = PolicyFeature(type=FeatureType.STATE, shape=(env.spec.state_dim,))
    return make_dsrl_actor_config(feats, noise_dim=env.noise_dim,
                                  action_magnitude=tcfg.action_magnitude, device=tcfg.device)


def _build_reward_cfg(tcfg):
    if tcfg.reward_mode == "graded":
        return DSRLRewardConfig.graded(discount=tcfg.discount, rewards=tuple(tcfg.graded_rewards))
    return REWARD_PRESETS[tcfg.reward_mode](discount=tcfg.discount)


def _q_online(algorithm, sac_obs, action, device):
    """Reduced Q for the exact (obs, noise) used this chunk. sac_obs batched (1,...), action (1,noise_dim)."""
    with torch.no_grad():
        obs = {k: v.to(device) for k, v in sac_obs.items()}
        q = algorithm._critic_forward(obs, action.to(device))        # (num_critics, 1)
        return algorithm._reduce_critics(q).item()


def _q_spread(algorithm, sac_obs, noise_dim, device, k):
    """Spread of reduced Q over k N(0,I) noise draws at a fixed obs -> action-sensitivity."""
    with torch.no_grad():
        obs = {key: v.to(device).expand(k, *v.shape[1:]).contiguous() for key, v in sac_obs.items()}
        noises = torch.randn(k, noise_dim, device=device)
        q = algorithm._reduce_critics(algorithm._critic_forward(obs, noises))   # (k,)
        return q.mean().item(), q.std().item(), q.min().item(), q.max().item()


def _log_spread(algorithm, obs, noise_dim, device, episode_count, k):
    sac_obs = {key: v.unsqueeze(0) for key, v in obs.items()}
    m, s, lo, hi = _q_spread(algorithm, sac_obs, noise_dim, device, k)
    print(f"   [Q-spread @ep{episode_count} start]  mean={m:.3f}  std={s:.3f}  min={lo:.3f}  max={hi:.3f}")


def _save_buffer(buffer, path):
    if not buffer.initialized or buffer.size == 0:
        return
    order = torch.tensor([(buffer.position - buffer.size + i) % buffer.capacity for i in range(buffer.size)])
    snap = {
        "states": {k: v[order].clone() for k, v in buffer.states.items()},
        "actions": buffer.actions[order].clone(),
        "rewards": buffer.rewards[order].clone(),
        "dones": buffer.dones[order].clone(),
        "truncateds": buffer.truncateds[order].clone(),
        "size": buffer.size,
    }
    if not buffer.optimize_memory:
        snap["next_states"] = {k: v[order].clone() for k, v in buffer.next_states.items()}
    torch.save(snap, path)


def _load_buffer(buffer, path):
    if not path.exists():
        return
    snap = torch.load(path, map_location="cpu")
    n, has_next = int(snap["size"]), ("next_states" in snap)
    for i in range(n):
        state = {k: v[i:i + 1] for k, v in snap["states"].items()}
        nxt = {k: v[i:i + 1] for k, v in snap["next_states"].items()} if has_next else state
        buffer.add(state=state, action=snap["actions"][i:i + 1], reward=float(snap["rewards"][i]),
                   next_state=nxt, done=bool(snap["dones"][i]), truncated=bool(snap["truncateds"][i]))
    print(f"[ckpt] restored {n} buffer transitions")


def save_checkpoint(run_dir, episode, step, policy, algorithm, buffer, tcfg, reward_cfg, metrics):
    ckpt = run_dir / "checkpoints" / f"{episode:08d}"
    ckpt.mkdir(parents=True, exist_ok=True)
    torch.save(policy.state_dict(), ckpt / "policy.pt")                                   # actor (inference)
    torch.save(algorithm.state_dict(), ckpt / "algorithm.pt")                             # critics + log_alpha
    torch.save({n: o.state_dict() for n, o in algorithm.get_optimizers().items()}, ckpt / "optimizers.pt")
    (ckpt / "config.json").write_text(json.dumps(
        {"episode": episode, "step": step, "train_cfg": asdict(tcfg), "reward_cfg": asdict(reward_cfg),
         "env_args": ARGS, "metrics": metrics}, indent=2, default=str))
    _save_buffer(buffer, run_dir / "buffer.pt")                                           # for resume
    last = run_dir / "checkpoints" / "last"
    last.unlink(missing_ok=True)
    last.symlink_to(ckpt.name)
    print(f"[ckpt] episode {episode} (step {step}) -> {ckpt}")


def load_checkpoint(ckpt_dir, policy, algorithm, buffer, tcfg):
    ckpt_dir = Path(ckpt_dir)
    meta = json.loads((ckpt_dir / "config.json").read_text())
    policy.load_state_dict(torch.load(ckpt_dir / "policy.pt", map_location=tcfg.device))
    algorithm.load_state_dict(torch.load(ckpt_dir / "algorithm.pt", map_location=tcfg.device), device=tcfg.device)
    opt_sd = torch.load(ckpt_dir / "optimizers.pt", map_location=tcfg.device)
    for n, o in algorithm.get_optimizers().items():
        if n in opt_sd:
            o.load_state_dict(opt_sd[n])
    _load_buffer(buffer, ckpt_dir.parent.parent / "buffer.pt")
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
    print(f"[run] {run_dir}  mode={tcfg.reward_mode}  dry_run={tcfg.dry_run}")

    ctx = build_rollout_context(cfg, Event())
    controller = KeyboardEpisodeController().start()
    dsrl_cfg = DSRLConfig(vla_checkpoint=tcfg.policy_path, noise_scheme=tcfg.noise_scheme,
                          action_magnitude=tcfg.action_magnitude, n_action_steps=tcfg.n_action_steps)
    env = DSRLEnv(ctx, dsrl_cfg, reward_cfg, task=tcfg.task, dry_run=tcfg.dry_run,
                  max_steps=tcfg.episode_max_chunks, image_size=tcfg.image_size,
                  controller=controller, wait_for_start=True)

    actor_cfg = _actor_cfg_from_env(env, tcfg)
    policy = GaussianActorPolicy(actor_cfg).to(tcfg.device)
    policy.train()
    sac_cfg = make_dsrl_sac_config(actor_cfg, discount=tcfg.discount)
    sac_cfg.policy_config = actor_cfg
    algorithm = make_algorithm(sac_cfg, policy)
    algorithm.make_optimizers_and_scheduler()

    buffer = ReplayBuffer(capacity=tcfg.buffer_capacity, device=tcfg.device,
                          state_keys=list(actor_cfg.input_features.keys()),
                          storage_device="cpu", optimize_memory=True)

    start_episode, start_step = (0, 0)
    if resume:
        start_episode, start_step = load_checkpoint(tcfg.resume_from, policy, algorithm, buffer, tcfg)
        print(f"[resume] continuing from episode {start_episode} (step {start_step})")

    batch_iter, last_metrics = None, {}
    step, episode_count = start_step, start_episode
    last_ckpt_episode = episode_count
    try:
        obs, _ = env.reset()
        _log_spread(algorithm, obs, env.noise_dim, tcfg.device, episode_count, tcfg.q_spread_samples)
        while episode_count < tcfg.max_training_episodes:
            if controller.stop_event.is_set():
                print("ESC: stopping"); break
            sac_obs = {k: v.unsqueeze(0) for k, v in obs.items()}
            with torch.no_grad():
                if episode_count < tcfg.warmup_episodes:
                    noise = torch.randn(1, env.noise_dim)      # N(0,I): base pi0.5 rollout (on-distribution)
                else:
                    noise = policy.select_action(batch={k: v.to(tcfg.device) for k, v in sac_obs.items()})
            q_online = _q_online(algorithm, sac_obs, noise, tcfg.device)   # decision-time Q(obs, noise)
            next_obs, reward, terminated, truncated, info = env.step(noise.squeeze(0).detach().cpu())
            buffer.add(state=sac_obs, action=noise.detach().cpu(), reward=float(reward),
                       next_state={k: v.unsqueeze(0) for k, v in next_obs.items()},
                       done=bool(terminated), truncated=bool(truncated))
            obs = next_obs
            step += 1

            line = (f"ep {episode_count} step {step}: outcome={info['outcome']} r={reward} "
                    f"buf={len(buffer)} Q={q_online:.3f} alpha={algorithm.temperature:.3f}")
            if episode_count >= tcfg.start_learning_after_episodes:
                if batch_iter is None:
                    batch_iter = buffer.get_iterator(tcfg.batch_size, async_prefetch=False)
                stats = algorithm.update(batch_iter)
                last_metrics = {k: round(v, 4) for k, v in stats.losses.items()}
                line += f" losses={last_metrics}"
            print(line)

            if terminated or truncated:
                episode_count += 1
                if episode_count % tcfg.save_every_episodes == 0:
                    save_checkpoint(run_dir, episode_count, step, policy, algorithm, buffer, tcfg, reward_cfg, last_metrics)
                    last_ckpt_episode = episode_count
                if episode_count < tcfg.max_training_episodes:
                    obs, _ = env.reset()
                    _log_spread(algorithm, obs, env.noise_dim, tcfg.device, episode_count, tcfg.q_spread_samples)
    finally:
        try:
            if episode_count != last_ckpt_episode:
                save_checkpoint(run_dir, episode_count, step, policy, algorithm, buffer, tcfg, reward_cfg, last_metrics)
        except Exception as e:
            print(f"[ckpt] final save failed: {e}")
        env.close()
        if ctx.hardware.robot_wrapper.inner.is_connected:
            ctx.hardware.robot_wrapper.inner.disconnect()
            print("robot disconnected")


if __name__ == "__main__":
    sys.argv = [sys.argv[0]] + ARGS
    main()
