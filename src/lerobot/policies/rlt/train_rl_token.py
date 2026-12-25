"""Stage 2: train the RL-token autoencoder on the cached prefixes (no VLA, no robot)."""
import json, random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from lerobot.policies.rlt.rl_token import RLTokenModel   # adjust to where you saved rl_token.py

# ------------------------- config -------------------------
CACHE_DIR = Path("/home/trossen/lerobot_trossen/outputs/rlt_token/prefix_cache_pick_up_mug_01_pi05_mug_03")
OUT_DIR   = CACHE_DIR / "encoder"
EMBED_DIM = 512          # repo/lightweight default; 2048 = paper-faithful (heavier, one-line to try)
NUM_RL_TOKENS, NUM_LAYERS, NUM_HEADS = 1, 2, 8
STEPS, BATCH, LR = 5000, 64, 3e-4      # reduce BATCH to 32 if OOM
EVAL_EVERY = 250
VAL_EPISODE_FRAC = 0.0 #0.05  # hold out ~5% of EPISODES; set 0.0 for the final fold-everything-in run
SEED, DEVICE = 0, "cuda"

# ------------------------- load cache -------------------------
meta  = json.loads((CACHE_DIR / "meta.json").read_text())
index = json.loads((CACHE_DIR / "index.json").read_text())
N, SEQ, WIDTH = meta["n_frames"], meta["n_img_tokens"], meta["width"]
mm = np.memmap(CACHE_DIR / "prefix.dat", dtype=np.float16, mode="r", shape=(N, SEQ, WIDTH))

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
row_ep = np.array([r["episode_index"] for r in index])
episodes = sorted(set(row_ep.tolist()))
n_val_ep = int(round(VAL_EPISODE_FRAC * len(episodes)))
val_eps = set(random.sample(episodes, n_val_ep)) if n_val_ep > 0 else set()
val_rows   = np.where(np.isin(row_ep, list(val_eps)))[0]
train_rows = np.where(~np.isin(row_ep, list(val_eps)))[0]
print(f"episodes={len(episodes)}  held-out={sorted(val_eps)}  train={len(train_rows)}  val={len(val_rows)}")

def load_rows(rows):
    return torch.from_numpy(np.asarray(mm[rows], dtype=np.float32)).to(DEVICE)

# ------------------------- model -------------------------
model = RLTokenModel(SEQ, input_dim=WIDTH, embed_dim=EMBED_DIM,
                     num_rl_tokens=NUM_RL_TOKENS, num_layers=NUM_LAYERS, num_heads=NUM_HEADS).to(DEVICE)
opt = torch.optim.Adam(model.parameters(), lr=LR)
print(f"params: {sum(p.numel() for p in model.parameters())/1e6:.1f}M  embed_dim={EMBED_DIM}")

@torch.no_grad()
def val_mse():
    if len(val_rows) == 0: return float("nan")
    model.eval(); tot = n = 0
    for s in range(0, len(val_rows), BATCH):
        x = load_rows(val_rows[s:s+BATCH])
        recon, _ = model(x)
        tot += F.mse_loss(recon, x, reduction="sum").item(); n += x.numel()
    model.train(); return tot / n

OUT_DIR.mkdir(parents=True, exist_ok=True)
best = float("inf"); model.train()
for step in range(1, STEPS + 1):
    x = load_rows(np.random.choice(train_rows, BATCH, replace=False))
    loss = model.loss(x)
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    if step == 1 or step % EVAL_EVERY == 0:
        v = val_mse()
        print(f"step {step:5d}  train_mse {loss.item():.4f}  val_mse {v:.4f}")
        if len(val_rows) and v < best:
            best = v; torch.save(model.encoder.state_dict(), OUT_DIR / "encoder_best.pt")

torch.save(model.encoder.state_dict(), OUT_DIR / "encoder_last.pt")
(OUT_DIR / "token_config.json").write_text(json.dumps({
    "seq_len": SEQ, "input_dim": WIDTH, "embed_dim": EMBED_DIM, "num_rl_tokens": NUM_RL_TOKENS,
    "num_layers": NUM_LAYERS, "num_heads": NUM_HEADS, "image_only": meta["image_only"],
    "cache_dir": str(CACHE_DIR), "best_val_mse": best if len(val_rows) else None}, indent=2))
print(f"done -> {OUT_DIR}")
