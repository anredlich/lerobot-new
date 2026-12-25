"""RLT TD3+BC algorithm: chunk actor-critic update over a frozen VLA's reference chunk.

Mirrors lerobot SAC structure (one shared encoder, trained by the critic; the actor uses
detached features), but implements TD3+BC:
  - clipped double-Q target with target-policy smoothing
  - chunk-level ("C-step") TD target: bootstrap discounted by gamma**chunk_len
  - delayed actor updates (every actor_update_period critic steps)
  - BC-to-reference actor regularization with reference dropout
  - soft target updates on the heads (the shared encoder is live, not targeted)
All chunks live in the VLA's NORMALIZED action space.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from lerobot.policies.rlt.configuration_rlt import RLTAlgorithmConfig
from lerobot.policies.rlt.networks_rlt import ChunkActor, TwinCritic, build_rlt_networks


def _to_device(obs, device):
    return {k: v.to(device) for k, v in obs.items()}


class RLTAlgorithm:
    def __init__(self, input_features, cfg: RLTAlgorithmConfig, *, device="cuda",
                 latent_dim=256, image_encoder_hidden_dim=32):
        self.cfg = cfg
        self.device = device
        self.chunk_len = cfg.chunk_len
        self.action_dim = cfg.action_dim

        # TD3 / RLT knobs (fall back to defaults so no config edit is required yet)
        self.target_policy_noise = getattr(cfg, "target_policy_noise", 0.2)
        self.target_noise_clip = getattr(cfg, "target_noise_clip", 0.5)
        self.reference_dropout_prob = getattr(cfg, "reference_dropout_prob", 0.5)
        self.smooth_weight = getattr(cfg, "smooth_weight", 0.0)
        self.actor_update_period = cfg.actor_update_period
        # per chunk-step discount, like DSRL (gamma is per-chunk, not per-primitive)
        self.discount = cfg.gamma

        # --- online nets: one shared encoder between actor and critic ---
        self.encoder, self.actor, self.critic = build_rlt_networks(
            input_features, cfg, latent_dim=latent_dim,
            image_encoder_hidden_dim=image_encoder_hidden_dim, device=device)
        self.encoder.to(device); self.actor.to(device); self.critic.to(device)

        # --- target nets: share the LIVE encoder; only heads are soft-updated ---
        self.target_actor = ChunkActor(
            self.encoder, chunk_len=cfg.chunk_len, action_dim=cfg.action_dim,
            hidden_dims=[cfg.actor_hidden_dim] * cfg.actor_num_layers,
            fixed_std=cfg.policy_std, encoder_is_shared=True).to(device)
        self.target_critic = TwinCritic(
            self.encoder, chunk_len=cfg.chunk_len, action_dim=cfg.action_dim,
            hidden_dims=[cfg.critic_hidden_dim] * cfg.critic_num_layers,
            num_critics=cfg.num_critics).to(device)
        self.target_actor.load_state_dict(self.actor.state_dict())
        self.target_critic.load_state_dict(self.critic.state_dict())
        # freeze target HEADS only; the shared encoder must stay trainable (critic trains it)
        for n, p in self.target_actor.named_parameters():
            if not n.startswith("encoder"):
                p.requires_grad_(False)
        for n, p in self.target_critic.named_parameters():
            if not n.startswith("encoder"):
                p.requires_grad_(False)

        # --- optimizers: critic owns the shared encoder; actor excludes it ---
        actor_params = [p for n, p in self.actor.named_parameters() if not n.startswith("encoder")]
        self.actor_opt = torch.optim.Adam(actor_params, lr=cfg.actor_lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.critic_lr)

        self._updates = 0

    # ------------------------------------------------------------------ critic
    def _update_critic(self, batch):
        obs = _to_device(batch["obs"], self.device)
        next_obs = _to_device(batch["next_obs"], self.device)
        action = batch["action"].to(self.device)
        next_ref = batch["next_ref"].to(self.device)
        reward = batch["reward"].to(self.device).reshape(-1)
        done = batch["done"].to(self.device).reshape(-1).float()

        with torch.no_grad():
            next_mu = self.target_actor.mean(next_obs, next_ref)
            noise = (torch.randn_like(next_mu) * self.target_policy_noise).clamp(
                -self.target_noise_clip, self.target_noise_clip)
            next_action = next_mu + noise
            next_q = self.target_critic(next_obs, next_action)        # (num_critics, B)
            next_q_min = next_q.min(dim=0).values                     # (B,)
            target_q = reward + (1.0 - done) * self.discount * next_q_min

        q = self.critic(obs, action)                                  # (num_critics, B)
        critic_loss = F.mse_loss(q, target_q.unsqueeze(0).expand_as(q))

        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_opt.step()

        return {
            "critic_loss": float(critic_loss.detach()),
            "q_mean": float(q.mean().detach()),
            # spread of Q across the batch at fixed nets = state/action sensitivity proxy
            "q_spread": float(q.mean(dim=0).std().detach()),
            "target_q_mean": float(target_q.mean().detach()),
        }

    # ------------------------------------------------------------------- actor
    def _update_actor(self, batch):
        obs = _to_device(batch["obs"], self.device)
        ref = batch["ref"].to(self.device)
        bsz = ref.shape[0]

        # reference dropout: zero the ref CONDITIONING INPUT for a fraction of samples
        # (stops the actor lazily copying the input); BC anchors to the real ref for ALL samples.        
        keep = (torch.rand(bsz, device=self.device) >= self.reference_dropout_prob).float()
        ref_cond = ref * keep.view(bsz, 1, 1)
        mu = self.actor.mean(obs, ref_cond)
        q1 = self.critic(obs, mu)[0]                                  # first critic (TD3)
        bc_loss = ((mu - ref) ** 2).mean()        # BC anchors to the REAL reference for ALL samples
        edit = mu - ref
        smooth_loss = (edit[:, 1:, :] - edit[:, :-1, :]).pow(2).mean()   # temporal smoothness of the edit        
        actor_loss = -self.cfg.q_weight * q1.mean() + self.cfg.bc_weight * bc_loss + self.smooth_weight * smooth_loss

        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_opt.step()

        return {
            "actor_loss": float(actor_loss.detach()),
            "actor_q": float(q1.mean().detach()),
            "bc_loss": float(bc_loss.detach()),
            "smooth_loss": float(smooth_loss.detach()),
        }

    # ------------------------------------------------------------------ targets
    def _soft_update_targets(self):
        tau = self.cfg.target_tau
        with torch.no_grad():
            for tgt, src in ((self.target_actor, self.actor), (self.target_critic, self.critic)):
                for (tn, tp), (_sn, sp) in zip(tgt.named_parameters(), src.named_parameters()):
                    if tn.startswith("encoder"):      # shared live encoder: skip
                        continue
                    tp.data.mul_(1 - tau).add_(tau * sp.data)

    # -------------------------------------------------------------------- driver
    def update(self, batch):
        """One gradient step. Critic every call; actor + targets every actor_update_period.
        The training loop calls this utd_ratio times per executed chunk (fresh batch each)."""
        self._updates += 1
        metrics = self._update_critic(batch)
        if self._updates % self.actor_update_period == 0:
            metrics.update(self._update_actor(batch))
            self._soft_update_targets()
        return metrics

    @torch.no_grad()
    def select_action_chunk(self, obs, ref_chunk, *, explore_noise=0.0, correlated=True):
        """Normalized chunk to execute. Correlated noise = one draw per action dim, held
        across the chunk's time steps (temporally coherent; avoids iid self-cancellation)."""
        obs = _to_device(obs, self.device)
        ref_chunk = ref_chunk.to(self.device)
        mu = self.actor.mean(obs, ref_chunk)
        if explore_noise > 0:
            if correlated:
                eps = torch.randn(mu.shape[0], 1, mu.shape[2], device=self.device)
            else:
                eps = torch.randn_like(mu)
            mu = mu + explore_noise * eps
        return mu

    # --------------------------------------------------------------- checkpoint
    def state_dict(self):
        return {
            "encoder": self.encoder.state_dict(),
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "target_actor": self.target_actor.state_dict(),
            "target_critic": self.target_critic.state_dict(),
            "actor_opt": self.actor_opt.state_dict(),
            "critic_opt": self.critic_opt.state_dict(),
            "updates": self._updates,
        }

    def load_state_dict(self, sd):
        self.encoder.load_state_dict(sd["encoder"])
        self.actor.load_state_dict(sd["actor"])
        self.critic.load_state_dict(sd["critic"])
        self.target_actor.load_state_dict(sd["target_actor"])
        self.target_critic.load_state_dict(sd["target_critic"])
        self.actor_opt.load_state_dict(sd["actor_opt"])
        self.critic_opt.load_state_dict(sd["critic_opt"])
        self._updates = sd.get("updates", 0)
