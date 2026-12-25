#!/usr/bin/env python
"""Stage 1: cache frozen pi0.5 image-only prefix embeddings over the mug dataset (no robot)."""
import json
from pathlib import Path
import numpy as np
import torch

from lerobot.configs import PreTrainedConfig
from lerobot.datasets import LeRobotDataset
from lerobot.policies import get_policy_class, make_pre_post_processors
from lerobot.policies.utils import prepare_observation_for_inference
from lerobot.processor import rename_stats
from lerobot.policies.common.vla_utils import make_att_2d_masks   # <-- match modeling_pi05's `..common.vla_utils` import
from lerobot.utils.constants import OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK

# ------------------------- config -------------------------
POLICY_PATH  = "/home/trossen/lerobot_trossen/outputs/train/pi05_mug_bf16_full_03_inference_40"
DATASET_REPO = "ANRedlich/trossen_altbionics_pick_up_mug_01"
TASK         = "pick up mug"
ROBOT_TYPE   = "widowxai_follower_robot_surge"
DEVICE       = "cuda"
VLA_BATCH    = 8                 # frames per VLA forward (preprocessing stays per-frame)
MAX_FRAMES   = None              # <-- PROBE first; set to None for the full cache
CACHE_NAME = "prefix_cache_pick_up_mug_01_pi05_mug_03"   # <dataset>_<policy>; bump when either changes
OUT_DIR    = Path("/home/trossen/lerobot_trossen/outputs/rlt_token") / CACHE_NAME

# ------------------------- extraction (from modeling_pi05 internals) -------------------------
@torch.no_grad()
def extract_prefix(policy, batch, image_only=True):
    model = policy.model
    images, img_masks   = policy._preprocess_images(batch)
    states, state_masks = policy._prepare_memory_states(batch)      # (None, None) unless MEM is on
    tokens, masks = batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK]
    prefix_embs, prefix_pad, prefix_att = model.embed_prefix(images, img_masks, tokens, masks, states, state_masks)
    att_2d  = make_att_2d_masks(prefix_pad, prefix_att)
    pos_ids = torch.cumsum(prefix_pad, dim=1) - 1
    mask_dtype = prefix_embs.dtype if model.use_typed_attention_masks else None
    att_2d_4d = model._prepare_attention_masks_4d(att_2d, dtype=mask_dtype)
    model.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
    (prefix_out, _), _ = model.paligemma_with_expert.forward(
        attention_mask=att_2d_4d, position_ids=pos_ids,
        past_key_values=None, inputs_embeds=[prefix_embs, None], use_cache=False)
    if image_only:
        num_lang  = tokens.shape[1]
        num_state = states.shape[1] if states is not None else 0
        prefix_out = prefix_out[:, : prefix_out.shape[1] - num_lang - num_state]
    return prefix_out  # [B, N_img, width]

# ------------------------- load policy + preprocessor (steps 1 & 6, no hardware) -------------------------
print("loading policy ...")
policy_config = PreTrainedConfig.from_pretrained(POLICY_PATH)
policy_config.pretrained_path = POLICY_PATH          # safeguard
policy_config.device = DEVICE
policy = get_policy_class(policy_config.type).from_pretrained(
    POLICY_PATH, config=policy_config, revision=getattr(policy_config, "pretrained_revision", None))
policy = policy.to(DEVICE).eval()

print("loading dataset ...")
dataset = LeRobotDataset(DATASET_REPO)
dataset_stats = rename_stats(dataset.meta.stats, {})

preprocessor, _post = make_pre_post_processors(
    policy_cfg=policy_config,
    pretrained_path=policy_config.pretrained_path,
    pretrained_revision=getattr(policy_config, "pretrained_revision", None),
    dataset_stats=dataset_stats,
    preprocessor_overrides={
        "device_processor": {"device": DEVICE},
        "rename_observations_processor": {"rename_map": {}},
    },
)
preprocessor.reset()

def vla_batch_from_frame(frame):
    obs_frame = {}
    for k, v in frame.items():
        if not k.startswith("observation."):
            continue
        if torch.is_tensor(v):
            if k.startswith("observation.images.") and v.ndim == 3:
                v = v.permute(1, 2, 0)      # dataset CHW -> camera HWC; the pipeline permutes it back to CHW
            obs_frame[k] = v.cpu().numpy()
        else:
            obs_frame[k] = v
    obs = prepare_observation_for_inference(obs_frame, DEVICE, TASK, ROBOT_TYPE)
    return preprocessor(obs)

# ------------------------- probe first frame to fix dims -------------------------
n_total = len(dataset) if MAX_FRAMES is None else min(MAX_FRAMES, len(dataset))
print(f"frames to cache: {n_total}")
b0 = vla_batch_from_frame(dataset[0])
#debug >>:
raw = dataset[0]["observation.images.cam_high"]
print("RAW:", tuple(raw.shape), raw.dtype, "range", float(raw.min()), float(raw.max()))
print("PREPROC:", tuple(b0["observation.images.cam_high"].shape), b0["observation.images.cam_high"].dtype)
#end debug <<
print("vla_batch keys:", list(b0.keys()))
print("lang tokens:", tuple(b0[OBS_LANGUAGE_TOKENS].shape))
p0 = extract_prefix(policy, b0)
N_img, WIDTH = int(p0.shape[1]), int(p0.shape[2])
print(f"image-only prefix per frame: [{N_img}, {WIDTH}] -> {N_img*WIDTH*2/1e6:.2f} MB/frame fp16")

# ------------------------- allocate memmap + cache -------------------------
OUT_DIR.mkdir(parents=True, exist_ok=True)
mm = np.memmap(OUT_DIR / "prefix.dat", dtype=np.float16, mode="w+", shape=(n_total, N_img, WIDTH))
index, buf, rows = [], [], []

def flush():
    if not buf: return
    batch = {k: torch.cat([b[k] for b in buf], dim=0) for k in buf[0] if torch.is_tensor(buf[0][k])}
    out = extract_prefix(policy, batch).float().cpu().numpy().astype(np.float16)
    mm[rows[0]: rows[0] + len(rows)] = out
    buf.clear(); rows.clear()

for i in range(n_total):
    frame = dataset[i]
    buf.append(vla_batch_from_frame(frame)); rows.append(i)
    index.append({"row": i, "episode_index": int(frame.get("episode_index", -1)),
                  "frame_index": int(frame.get("frame_index", -1))})
    if len(buf) == VLA_BATCH: flush()
    if i % 500 == 0: print(f"  {i}/{n_total}")
flush(); mm.flush()

(OUT_DIR / "meta.json").write_text(json.dumps({
    "n_frames": n_total, "n_img_tokens": N_img, "width": WIDTH, "dtype": "float16",
    "image_only": True, "task": TASK, "dataset_repo": DATASET_REPO, "policy_path": POLICY_PATH}, indent=2))
(OUT_DIR / "index.json").write_text(json.dumps(index))
print(f"done -> {OUT_DIR}")
