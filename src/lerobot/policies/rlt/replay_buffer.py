"""Chunk-transition replay buffer for RLT.

Stores (obs, ref, action, reward, next_obs, next_ref, done) where obs/next_obs are dicts
of image+state tensors and ref/action/next_ref are normalized (C, A) chunks. The env hands
transitions in batched (B=1) form; the buffer squeezes to store singletons and re-stacks to
(B, ...) on sample. Storage lives on storage_device (CPU by default -- images are large);
sampled batches are moved to `device`. Lazily allocates on the first add to infer obs keys
and shapes. The sampled dict matches RLTAlgorithm.update's expected keys exactly.
"""
from __future__ import annotations

import torch


class ChunkReplayBuffer:
    def __init__(self, capacity: int, *, device: str = "cuda", storage_device: str = "cpu"):
        self.capacity = int(capacity)
        self.device = device
        self.storage_device = storage_device
        self._ptr = 0
        self._size = 0
        self._store: dict | None = None
        self._obs_keys: list[str] = []

    def _allocate(self, obs: dict, ref: torch.Tensor) -> None:
        self._obs_keys = list(obs.keys())
        store: dict[str, torch.Tensor] = {}
        for k in self._obs_keys:
            shp = tuple(obs[k].shape)
            store[f"obs.{k}"] = torch.zeros((self.capacity, *shp), dtype=torch.float32, device=self.storage_device)
            store[f"next_obs.{k}"] = torch.zeros((self.capacity, *shp), dtype=torch.float32, device=self.storage_device)
        chunk_len, action_dim = ref.shape
        for key in ("ref", "next_ref", "action"):
            store[key] = torch.zeros((self.capacity, chunk_len, action_dim), dtype=torch.float32, device=self.storage_device)
        for key in ("reward", "done"):
            store[key] = torch.zeros((self.capacity,), dtype=torch.float32, device=self.storage_device)
        self._store = store

    @staticmethod
    def _unbatch(x: torch.Tensor) -> torch.Tensor:
        return x[0] if x.dim() > 1 and x.shape[0] == 1 else x

    def add(self, obs, ref, action, reward, next_obs, next_ref, done) -> None:
        ref1, action1, next_ref1 = self._unbatch(ref), self._unbatch(action), self._unbatch(next_ref)
        obs1 = {k: self._unbatch(v) for k, v in obs.items()}
        next_obs1 = {k: self._unbatch(v) for k, v in next_obs.items()}
        if self._store is None:
            self._allocate(obs1, ref1)
        i = self._ptr
        for k in self._obs_keys:
            self._store[f"obs.{k}"][i] = obs1[k].to(self.storage_device)
            self._store[f"next_obs.{k}"][i] = next_obs1[k].to(self.storage_device)
        self._store["ref"][i] = ref1.to(self.storage_device)
        self._store["next_ref"][i] = next_ref1.to(self.storage_device)
        self._store["action"][i] = action1.to(self.storage_device)
        self._store["reward"][i] = float(reward)
        self._store["done"][i] = float(done)
        self._ptr = (self._ptr + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int) -> dict:
        if self._size == 0:
            raise RuntimeError("sample() called on an empty buffer")
        idx = torch.randint(0, self._size, (batch_size,), device=self.storage_device)
        obs = {k: self._store[f"obs.{k}"][idx].to(self.device) for k in self._obs_keys}
        next_obs = {k: self._store[f"next_obs.{k}"][idx].to(self.device) for k in self._obs_keys}
        return {
            "obs": obs,
            "ref": self._store["ref"][idx].to(self.device),
            "action": self._store["action"][idx].to(self.device),
            "reward": self._store["reward"][idx].to(self.device),
            "next_obs": next_obs,
            "next_ref": self._store["next_ref"][idx].to(self.device),
            "done": self._store["done"][idx].to(self.device),
        }

    def __len__(self) -> int:
        return self._size

    def ready(self, n: int) -> bool:
        return self._size >= n

    def state_dict(self) -> dict:
        """Trimmed snapshot (filled rows only). Note: with images this can be large on disk."""
        if self._store is None:
            return {"empty": True}
        n = self._size
        return {
            "empty": False,
            "obs_keys": self._obs_keys,
            "ptr": self._ptr,
            "size": self._size,
            "store": {k: v[:n].clone() for k, v in self._store.items()},
        }

    def load_state_dict(self, sd: dict) -> None:
        if sd.get("empty", True):
            return
        self._obs_keys = list(sd["obs_keys"])
        n = sd["size"]
        self._store = {}
        for k, v in sd["store"].items():
            buf = torch.zeros((self.capacity, *v.shape[1:]), dtype=v.dtype, device=self.storage_device)
            buf[:n] = v.to(self.storage_device)
            self._store[k] = buf
        self._size = min(n, self.capacity)
        self._ptr = sd["ptr"] % self.capacity
