"""RL-token encoder/decoder: a cross-attention autoencoder bottleneck over the VLA prefix.
Mirrors openpi-RLT's rl_token.py in function: a learned query compresses [B, N, input_dim]
into [B, num_rl_tokens, embed_dim]; a decoder reconstructs the prefix; trained by raw MSE.
The cached prefix is a fixed target (no grad) = the paper's stop-gradient reconstruction.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossAttnBlock(nn.Module):
    def __init__(self, dim, num_heads=8, mlp_ratio=4.0):
        super().__init__()
        self.nq, self.nkv, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        h = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, h), nn.GELU(), nn.Linear(h, dim))

    def forward(self, q, kv):
        kvn = self.nkv(kv)
        a, _ = self.attn(self.nq(q), kvn, kvn, need_weights=False)
        q = q + a
        return q + self.mlp(self.n2(q))


class RLTokenEncoder(nn.Module):
    def __init__(self, seq_len, input_dim=2048, embed_dim=512, num_rl_tokens=1, num_layers=2, num_heads=8):
        super().__init__()
        self.in_proj = nn.Linear(input_dim, embed_dim) if input_dim != embed_dim else nn.Identity()
        self.pos = nn.Parameter(torch.randn(1, seq_len, embed_dim) * 0.02)
        self.query = nn.Parameter(torch.randn(1, num_rl_tokens, embed_dim) * 0.02)
        self.blocks = nn.ModuleList([CrossAttnBlock(embed_dim, num_heads) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, prefix):                       # prefix [B, seq, input_dim]
        kv = self.in_proj(prefix) + self.pos
        q = self.query.expand(prefix.shape[0], -1, -1)
        for b in self.blocks:
            q = b(q, kv)
        return self.norm(q)                          # z_rl [B, num_rl_tokens, embed_dim]


class RLTokenDecoder(nn.Module):
    def __init__(self, seq_len, input_dim=2048, embed_dim=512, num_layers=2, num_heads=8):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, seq_len, embed_dim) * 0.02)
        self.blocks = nn.ModuleList([CrossAttnBlock(embed_dim, num_heads) for _ in range(num_layers)])
        self.out = nn.Linear(embed_dim, input_dim)   # no trailing norm: must emit raw-scale prefix

    def forward(self, z):
        q = self.query.expand(z.shape[0], -1, -1)
        for b in self.blocks:
            q = b(q, z)
        return self.out(q)                           # recon [B, seq, input_dim]


class RLTokenModel(nn.Module):
    def __init__(self, seq_len, input_dim=2048, embed_dim=512, num_rl_tokens=1, num_layers=2, num_heads=8):
        super().__init__()
        self.encoder = RLTokenEncoder(seq_len, input_dim, embed_dim, num_rl_tokens, num_layers, num_heads)
        self.decoder = RLTokenDecoder(seq_len, input_dim, embed_dim, num_layers, num_heads)

    def forward(self, prefix):
        z = self.encoder(prefix)
        return self.decoder(z), z

    def loss(self, prefix):
        recon, _ = self.forward(prefix)
        return F.mse_loss(recon, prefix)             # prefix has no grad -> stop-gradient target
    