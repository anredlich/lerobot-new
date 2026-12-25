#!/usr/bin/env python
"""z_rl extractor: frozen pi0.5 VLA prefix -> trained RL-token encoder -> z_rl.
Reuses the exact prefix forward from make_prefix_cache.py. Run as a script for a
correctness check: online VLA->z_rl vs cached-prefix->z_rl on a few frames."""
import json
from pathlib import Path
import numpy as np
import torch

from lerobot.configs import PreTrainedConfig
from lerobot.datasets import LeRobotDataset
from lerobot.policies import get_policy_class, make_pre_post_processors
from lerobot.policies.utils import prepare_observation_for_inference
from lerobot.processor import rename_stats
from lerobot.policies.common.vla_utils import make_att_2d_masks
from lerobot.utils.constants import OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK
from lerobot.policies.rlt.rl_token import RLTokenEncoder


# ------------- prefix forward (verbatim from make_prefix_cache.py) -------------
@torch.no_grad()
def extract_prefix(policy, batch, image_only=True):
    model = policy.model
    images, img_masks   = policy._preprocess_images(batch)
    states, state_masks = policy._prepare_memory_states(batch)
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
    return prefix_out


class ZRLExtractor:
    """Frozen VLA + trained RL-token encoder. encode_frames(frames) -> z_rl [B, num_rl_tokens, embed_dim]."""
    def __init__(self, policy_path, encoder_dir, dataset_repo, task, robot_type, device="cuda"):
        self.device, self.task, self.robot_type = device, task, robot_type

        cfg = PreTrainedConfig.from_pretrained(policy_path)
        cfg.pretrained_path = policy_path
        cfg.device = device
        self.policy = get_policy_class(cfg.type).from_pretrained(
            policy_path, config=cfg, revision=getattr(cfg, "pretrained_revision", None)).to(device).eval()

        ds = LeRobotDataset(dataset_repo)
        stats = rename_stats(ds.meta.stats, {})
        self.preprocessor, _ = make_pre_post_processors(
            policy_cfg=cfg, pretrained_path=cfg.pretrained_path,
            pretrained_revision=getattr(cfg, "pretrained_revision", None),
            dataset_stats=stats,
            preprocessor_overrides={"device_processor": {"device": device},
                                    "rename_observations_processor": {"rename_map": {}}})
        self.preprocessor.reset()

        tc = json.loads((Path(encoder_dir) / "token_config.json").read_text())
        self.token_config = tc
        self.image_only = tc.get("image_only", True)
        self.encoder = RLTokenEncoder(
            seq_len=tc["seq_len"], input_dim=tc["input_dim"], embed_dim=tc["embed_dim"],
            num_rl_tokens=tc["num_rl_tokens"], num_layers=tc["num_layers"], num_heads=tc["num_heads"]).to(device)
        self.encoder.load_state_dict(
            torch.load(Path(encoder_dir) / "encoder_last.pt", map_location=device, weights_only=True))
        self.encoder.eval()

    def vla_batch_from_frame(self, frame):   # mirrors make_prefix_cache.vla_batch_from_frame
        obs_frame = {}
        for k, v in frame.items():
            if not k.startswith("observation."):
                continue
            if torch.is_tensor(v):
                if k.startswith("observation.images.") and v.ndim == 3:
                    v = v.permute(1, 2, 0)
                obs_frame[k] = v.cpu().numpy()
            else:
                obs_frame[k] = v
        obs = prepare_observation_for_inference(obs_frame, self.device, self.task, self.robot_type)
        return self.preprocessor(obs)

    @torch.no_grad()
    def prefix_from_frames(self, frames):
        singles = [self.vla_batch_from_frame(f) for f in frames]
        batch = {k: torch.cat([s[k] for s in singles], dim=0)
                 for k in singles[0] if torch.is_tensor(singles[0][k])}
        return extract_prefix(self.policy, batch, image_only=self.image_only)

    @torch.no_grad()
    def encode_prefix(self, prefix):
        return self.encoder(prefix.to(self.device).float())

    @torch.no_grad()
    def encode_frames(self, frames):
        return self.encode_prefix(self.prefix_from_frames(frames))


# ------------------- correctness check: online vs cached -------------------
if __name__ == "__main__":
    POLICY_PATH  = "/home/trossen/lerobot_trossen/outputs/train/pi05_mug_bf16_full_03_inference_40"
    CACHE_DIR    = Path("/home/trossen/lerobot_trossen/outputs/rlt_token/prefix_cache_pick_up_mug_01_pi05_mug_03")
    ENCODER_DIR  = CACHE_DIR / "encoder"
    DATASET_REPO = "ANRedlich/trossen_altbionics_pick_up_mug_01"
    TASK, ROBOT_TYPE, DEVICE = "pick up mug", "widowxai_follower_robot_surge", "cuda"
    TEST_ROWS = [0, 100, 5000, 13000]

    meta = json.loads((CACHE_DIR / "meta.json").read_text())
    N, SEQ, WIDTH = meta["n_frames"], meta["n_img_tokens"], meta["width"]
    mm = np.memmap(CACHE_DIR / "prefix.dat", dtype=np.float16, mode="r", shape=(N, SEQ, WIDTH))

    ext = ZRLExtractor(POLICY_PATH, ENCODER_DIR, DATASET_REPO, TASK, ROBOT_TYPE, DEVICE)
    ds = LeRobotDataset(DATASET_REPO)

    for r in TEST_ROWS:
        prefix_online = ext.prefix_from_frames([ds[r]])[0]
        prefix_cache  = torch.from_numpy(np.asarray(mm[r], dtype=np.float32)).to(DEVICE)
        dp = (prefix_online.float() - prefix_cache).abs()
        z_online = ext.encode_prefix(prefix_online.unsqueeze(0))[0]
        z_cache  = ext.encode_prefix(prefix_cache.unsqueeze(0))[0]
        cos = torch.nn.functional.cosine_similarity(z_online.flatten(), z_cache.flatten(), dim=0)
        print(f"row {r:5d}  prefix max|d| {dp.max():.4f}  mean|d| {dp.mean():.5f}  "
              f"z_rl max|d| {(z_online - z_cache).abs().max():.5f}  cos {cos:.6f}")
    print("done")
    