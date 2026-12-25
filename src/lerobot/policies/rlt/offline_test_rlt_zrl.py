#!/usr/bin/env python
"""Offline test: train the z_rl TD3+BC actor/critic on the logged hard-only buffer (no robot).

Recomputes z_rl per stored transition via the frozen VLA + trained RL-token encoder (cached
to disk so re-runs skip the VLA), then runs RLTAlgorithm offline with encoder_backbone='z_rl'.
PLUMBING + STABILITY check: buffer images are 128^2 (upscaled to the VLA's 224), so z_rl here
is degraded vs online full-res -- watch that the machinery trains stably, not absolute reward.
"""
import json
from pathlib import Path
import torch

from lerobot.configs import PolicyFeature
from lerobot.configs.types import FeatureType
from lerobot.utils.constants import OBS_STATE
from lerobot.policies.rlt.configuration_rlt import RLTAlgorithmConfig
from lerobot.policies.rlt.algorithm_rlt import RLTAlgorithm
from lerobot.policies.rlt.zrl_extractor import ZRLExtractor

# ------------------------- config -------------------------
BUFFER_PATH  = "/home/trossen/lerobot_trossen/outputs/train_rlt/rlt_mug_01/buffer.pt"
POLICY_PATH  = "/home/trossen/lerobot_trossen/outputs/train/pi05_mug_bf16_full_03_inference_40"
CACHE_DIR    = Path("/home/trossen/lerobot_trossen/outputs/rlt_token/prefix_cache_pick_up_mug_01_pi05_mug_03")
ENCODER_DIR  = CACHE_DIR / "encoder"
DATASET_REPO = "ANRedlich/trossen_altbionics_pick_up_mug_01"
TASK, ROBOT_TYPE, DEVICE = "pick up mug", "widowxai_follower_robot_surge", "cuda"
ZRL_CACHE    = ENCODER_DIR / "offline_zrl_rlt_mug_01.pt"

BACKBONE  = "cnn"            # "z_rl" (the test) or "cnn" (baseline; pulls images into the batch)
STEPS, BATCH, LOG_EVERY, RECOMPUTE_BATCH = 3000, 128, 100, 8
BC_WEIGHT, Q_WEIGHT, SMOOTH_WEIGHT, REF_DROPOUT = 5.0, 1.0, 50.0, 0.0   # hard-only recipe

# ------------------------- load buffer -------------------------
sd = torch.load(BUFFER_PATH, map_location="cpu", weights_only=False)
store, N = sd["store"], sd["size"]
IMG_KEYS = [k for k in sd["obs_keys"] if k.startswith("observation.images.")]
STATE_KEY = "observation.state"
chunk_len, action_dim = store["ref"].shape[1], store["ref"].shape[2]
proprio_dim = store[f"obs.{STATE_KEY}"].shape[1]
print(f"transitions={N}  chunk={chunk_len}x{action_dim}  proprio={proprio_dim}  "
      f"reward_mean={store['reward'][:N].mean():.3f}  rewarded={(store['reward'][:N] > 0).sum().item()}")

# ------------------------- recompute (or load) z_rl -------------------------
def recompute():
    ext = ZRLExtractor(POLICY_PATH, ENCODER_DIR, DATASET_REPO, TASK, ROBOT_TYPE, DEVICE)
    def run(prefix):
        rows = []
        for s in range(0, N, RECOMPUTE_BATCH):
            frames = []
            for i in range(s, min(s + RECOMPUTE_BATCH, N)):
                f = {k: store[f"{prefix}.{k}"][i] for k in IMG_KEYS}
                f[STATE_KEY] = store[f"{prefix}.{STATE_KEY}"][i]   # buffer's own 12-dim state (discarded by image-only prefix)
                frames.append(f)
            rows.append(ext.encode_frames(frames).float().cpu())   # [b, 1, embed]
            if s % (RECOMPUTE_BATCH * 50) == 0:
                print(f"  {prefix}: {s}/{N}")
        return torch.cat(rows, dim=0)
    z_obs, z_next = run("obs"), run("next_obs")
    torch.save({"z_obs": z_obs, "z_next": z_next}, ZRL_CACHE)
    return z_obs, z_next

if ZRL_CACHE.exists():
    print(f"loading cached z_rl: {ZRL_CACHE}")
    zc = torch.load(ZRL_CACHE, map_location="cpu", weights_only=False)
    z_obs, z_next = zc["z_obs"], zc["z_next"]
else:
    print("recomputing z_rl over the buffer (one-time; cached after) ...")
    z_obs, z_next = recompute()
print(f"z_rl {tuple(z_obs.shape)}  mean {z_obs.mean():.4f}  std {z_obs.std():.4f}  nan {bool(torch.isnan(z_obs).any())}")
EMBED = z_obs.shape[-1]

# ------------------------- tensors on device -------------------------
z_obs, z_next = z_obs.to(DEVICE).float(), z_next.to(DEVICE).float()
state      = store[f"obs.{STATE_KEY}"][:N].to(DEVICE)
next_state = store[f"next_obs.{STATE_KEY}"][:N].to(DEVICE)
ref, next_ref = store["ref"][:N].to(DEVICE), store["next_ref"][:N].to(DEVICE)
action, reward, done = store["action"][:N].to(DEVICE), store["reward"][:N].to(DEVICE), store["done"][:N].to(DEVICE)

use_images = (BACKBONE == "cnn")
if use_images:
    imgs      = {k: store[f"obs.{k}"][:N] for k in IMG_KEYS}        # stay on CPU (large)
    next_imgs = {k: store[f"next_obs.{k}"][:N] for k in IMG_KEYS}

def sample(bsz):
    idx = torch.randint(0, N, (bsz,), device=DEVICE)
    obs      = {"z_rl": z_obs[idx], STATE_KEY: state[idx]}
    next_obs = {"z_rl": z_next[idx], STATE_KEY: next_state[idx]}
    if use_images:
        ci = idx.cpu()
        obs.update({k: imgs[k][ci].to(DEVICE) for k in IMG_KEYS})
        next_obs.update({k: next_imgs[k][ci].to(DEVICE) for k in IMG_KEYS})
    return {"obs": obs, "next_obs": next_obs, "ref": ref[idx], "next_ref": next_ref[idx],
            "action": action[idx], "reward": reward[idx], "done": done[idx]}

# ------------------------- build + train -------------------------
input_features = {k: PolicyFeature(type=FeatureType.VISUAL, shape=tuple(store[f"obs.{k}"].shape[1:])) for k in IMG_KEYS}
input_features[OBS_STATE] = PolicyFeature(type=FeatureType.STATE, shape=(proprio_dim,))

cfg = RLTAlgorithmConfig(chunk_len=chunk_len, action_dim=action_dim, proprio_dim=proprio_dim,
                         bc_weight=BC_WEIGHT, q_weight=Q_WEIGHT, smooth_weight=SMOOTH_WEIGHT,
                         encoder_backbone=BACKBONE, z_rl_dim=EMBED)
cfg.reference_dropout_prob = REF_DROPOUT    # read via getattr in the algorithm

algo = RLTAlgorithm(input_features, cfg, device=DEVICE)
print(f"backbone={BACKBONE}  encoder params={sum(p.numel() for p in algo.encoder.parameters())/1e3:.1f}k")

for step in range(1, STEPS + 1):
    m = algo.update(sample(BATCH))
    if step == 1 or step % LOG_EVERY == 0:
        line = (f"step {step:5d}  critic {m['critic_loss']:.4f}  q_mean {m['q_mean']:.3f}  "
                f"q_spread {m['q_spread']:.3f}  target_q {m['target_q_mean']:.3f}")
        if "actor_loss" in m:
            line += f"  actor {m['actor_loss']:.4f}  bc {m['bc_loss']:.4f}  smooth {m['smooth_loss']:.4f}"
        print(line)
print("done")
