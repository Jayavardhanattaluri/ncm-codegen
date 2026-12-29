"""Next-Concept Modeling (NCM) transformer for Python code.

Architecture mirrors the paper (Section 3.4, Figure 4b):
* prefix-LM conditioning: prompt tokens are encoded by the frozen VQ-VAE encoder,
  projected to the generator width, and attended to by every target block;
* level 0 is produced from learned queries of length l_1;
* each later level k receives the cumulative reconstruction z_hat of levels < k,
  resized to l_k, and predicts all l_k codes in parallel;
* block-diagonal attention keeps each level block isolated from other target
  blocks (earlier levels reach it only through its input reconstruction);
* during training all levels are predicted in one forward pass with
  conditioning-code corruption and clean targets.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .utils import count_parameters
from .vqvae import Block, LayerNorm, VQVAE


def sample_from_logits(
    logits: torch.Tensor, temperature: float = 0.0, top_k: int = 0, top_p: float = 1.0
) -> torch.Tensor:
    """Sample token ids from logits [..., V]. temperature<=0 means greedy."""
    if temperature is None or temperature <= 0:
        return logits.argmax(dim=-1)
    flat = logits.reshape(-1, logits.shape[-1]).float() / float(temperature)
    if top_k and top_k > 0:
        k = min(int(top_k), flat.shape[-1])
        kth = torch.topk(flat, k, dim=-1, sorted=False).values.amin(dim=-1, keepdim=True)
        flat = flat.masked_fill(flat < kth, float("-inf"))
    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(flat, dim=-1, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        remove = (torch.cumsum(probs, dim=-1) - probs) > top_p
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        flat = torch.zeros_like(flat).scatter_(-1, sorted_idx, sorted_logits)
    probs = F.softmax(flat, dim=-1)
    ids = torch.multinomial(probs, num_samples=1).squeeze(-1)
    return ids.view(logits.shape[:-1])


class NCMTransformer(nn.Module):
    def __init__(self, codec: VQVAE, config: dict[str, Any]):
        super().__init__()
        # A tuple keeps the frozen codec out of the module tree / state_dict.
        self.codec = (codec,)
        self.cfg = dict(config)
        self.vocab_size = int(codec.vocab_size)
        self.levels = list(codec.levels)
        self.K = len(self.levels)
        self.full_length = int(codec.context_length)
        self.latent_dim = int(codec.embed_dim)
        self.codebook_size = int(codec.vq.codebook_size)
        self.prompt_len = int(config.get("prompt_len", 128))
        if self.prompt_len > self.full_length:
            raise ValueError(
                f"prompt_len ({self.prompt_len}) must be <= codec context_length ({self.full_length})"
            )
        self.n_embd = int(config.get("n_embd", 192))
        self.n_layer = int(config.get("n_layer", 4))
        self.n_head = int(config.get("n_head", 3))
        self.dropout = float(config.get("dropout", 0.1))
        self.bias = bool(config.get("bias", True))
        self.shared_heads = bool(config.get("shared_heads", False))
        self.pad_id = int(config.get("pad_id", 1))

        self.prompt_proj = nn.Linear(self.latent_dim, self.n_embd, bias=self.bias)
        self.input_proj = nn.Linear(self.latent_dim, self.n_embd, bias=self.bias)
        self.l0_queries = nn.Parameter(torch.randn(1, self.levels[0], self.latent_dim) * 0.02)
        self.level_emb = nn.Embedding(self.K, self.n_embd)
        self.pos_emb = nn.Embedding(max(self.levels), self.n_embd)
        self.drop = nn.Dropout(self.dropout)
        self.blocks = nn.ModuleList(
            [Block(self.n_embd, self.n_head, self.dropout, self.bias) for _ in range(self.n_layer)]
        )
        self.ln_f = LayerNorm(self.n_embd, bias=self.bias)
        if self.shared_heads:
            head = nn.Linear(self.n_embd, self.codebook_size, bias=True)
            self.lm_heads = nn.ModuleList([head for _ in range(self.K)])
        else:
            self.lm_heads = nn.ModuleList(
                [nn.Linear(self.n_embd, self.codebook_size, bias=True) for _ in range(self.K)]
            )
        nn.init.normal_(self.l0_queries, mean=0.0, std=0.02)

        # Token layout for a full training forward: [prefix | level blocks 0..K-1].
        total = self.prompt_len + sum(self.levels)
        block_ids = torch.full((total,), -1, dtype=torch.long)
        pos_ids = torch.zeros(total, dtype=torch.long)
        pos_ids[: self.prompt_len] = torch.arange(self.prompt_len)
        off = self.prompt_len
        for k, l_k in enumerate(self.levels):
            block_ids[off : off + l_k] = k
            pos_ids[off : off + l_k] = torch.arange(l_k)
            off += l_k
        self.register_buffer("full_block_ids", block_ids, persistent=False)
        self.register_buffer("full_pos_ids", pos_ids, persistent=False)
        self.register_buffer(
            "full_allowed",
            (block_ids[:, None] < 0) & (block_ids[None, :] < 0)
            | ((block_ids[:, None] >= 0) & (block_ids[None, :] < 0))
            | ((block_ids[:, None] >= 0) & (block_ids[:, None] == block_ids[None, :])),
            persistent=False,
        )

    # ------------------------------------------------------------------
    # Masks and embeddings
    # ------------------------------------------------------------------
    def _prepare_prefix(
        self, prompt_ids: torch.Tensor, prefix_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if prompt_ids.shape[1] != self.prompt_len:
            raise ValueError(
                f"prompt_ids must have fixed length {self.prompt_len}, got {prompt_ids.shape[1]}"
            )
        if prefix_mask is None:
            prefix_mask = prompt_ids != self.pad_id
        # A query row with no visible key gives NaN in softmax; keep token 0 visible.
        prefix_mask = prefix_mask.bool().clone()
        prefix_mask[:, 0] = True
        return prompt_ids, prefix_mask

    def _mask_from_prefix(
        self, prefix_mask: torch.Tensor, allowed: torch.Tensor, dtype: torch.dtype
    ) -> torch.Tensor:
        """Combine block-causal/block-diagonal layout with per-batch prompt padding."""
        B, P = prefix_mask.shape
        T = allowed.shape[0]
        allow = allowed.unsqueeze(0).expand(B, T, T).clone()
        # Prefix key columns: invalid prompt positions are hidden from every query.
        allow[:, :, :P] &= prefix_mask[:, None, :]
        mask = torch.zeros((B, 1, T, T), dtype=dtype, device=prefix_mask.device)
        mask.masked_fill_(~allow[:, None, :, :], float("-inf"))
        return mask

    def _embed_block(self, latent: torch.Tensor, level_idx: int) -> torch.Tensor:
        l_k = self.levels[level_idx]
        pos = torch.arange(l_k, device=latent.device, dtype=torch.long)
        x = self.input_proj(latent)
        x = x + self.level_emb(torch.full((l_k,), level_idx, device=latent.device, dtype=torch.long))
        x = x + self.pos_emb(pos)
        return self.drop(x)

    def encode_prefix(
        self, prompt_ids: torch.Tensor, prefix_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prompt_ids, prefix_mask = self._prepare_prefix(prompt_ids, prefix_mask)
        with torch.no_grad():
            z_prompt = self.codec[0].encode_prompt(prompt_ids)  # [B,P,latent]
        h = self.prompt_proj(z_prompt)
        return h, prefix_mask

    # ------------------------------------------------------------------
    # Forward paths
    # ------------------------------------------------------------------
    def forward_all(
        self,
        prompt_ids: torch.Tensor,
        prefix_mask: torch.Tensor | None,
        inputs_by_level: Sequence[torch.Tensor],
    ) -> list[torch.Tensor]:
        """One forward pass predicting every level. Returns logits per level."""
        if len(inputs_by_level) != self.K:
            raise ValueError(f"expected inputs for {self.K} levels, got {len(inputs_by_level)}")
        prefix_emb, prefix_mask = self.encode_prefix(prompt_ids, prefix_mask)
        block_embs = [self._embed_block(inputs_by_level[k], k) for k in range(self.K)]
        x = torch.cat([prefix_emb] + block_embs, dim=1)
        dtype = x.dtype
        mask = self._mask_from_prefix(prefix_mask, self.full_allowed, dtype)
        for blk in self.blocks:
            x = blk(x, attn_mask=mask)
        x = self.ln_f(x)
        off = self.prompt_len
        logits: list[torch.Tensor] = []
        for k, l_k in enumerate(self.levels):
            h_k = x[:, off : off + l_k, :]
            logits.append(self.lm_heads[k](h_k))
            off += l_k
        return logits

    def _single_allowed(self, block_len: int) -> torch.Tensor:
        P = self.prompt_len
        T = P + block_len
        allowed = torch.zeros((T, T), dtype=torch.bool, device=self.full_allowed.device)
        allowed[:P, :P] = True
        allowed[P:, :P] = True
        allowed[P:, P:] = True
        return allowed

    def forward_level(
        self,
        prefix_emb: torch.Tensor,
        prefix_mask: torch.Tensor,
        level_idx: int,
        latent_level: torch.Tensor,
    ) -> torch.Tensor:
        """Predict one level, conditioned on the (already encoded) prompt."""
        l_k = self.levels[level_idx]
        if latent_level.shape[1] != l_k:
            raise ValueError(f"level {level_idx} needs {l_k} latent vectors, got {latent_level.shape[1]}")
        x_k = self._embed_block(latent_level, level_idx)
        x = torch.cat([prefix_emb, x_k], dim=1)
        allowed = self._single_allowed(l_k).to(prefix_emb.device)
        mask = self._mask_from_prefix(prefix_mask.to(prefix_emb.device), allowed, x.dtype)
        for blk in self.blocks:
            x = blk(x, attn_mask=mask)
        x = self.ln_f(x)
        return self.lm_heads[level_idx](x[:, self.prompt_len :, :])

    # ------------------------------------------------------------------
    # Training objective
    # ------------------------------------------------------------------
    def corrupt_codes(
        self, codes: torch.Tensor, mean_rate: float
    ) -> list[torch.Tensor]:
        """Linearly decreasing per-level replacement with random same-level codes."""
        clean = self.codec[0].vq.split_codes(codes)
        if mean_rate <= 0:
            return list(clean)
        out: list[torch.Tensor] = []
        for k, c in enumerate(clean):
            # Mean of (2*mean*(1 - k/(K-1))) over k=0..K-1 is mean; last level is
            # never used as conditioning so its rate is zero in practice.
            if self.K <= 1:
                p = 0.0
            else:
                p = 2.0 * float(mean_rate) * (1.0 - k / (self.K - 1))
            p = max(0.0, min(0.9, p))
            if p > 0 and k < self.K - 1:
                drop = torch.rand(c.shape, device=c.device) < p
                rand = torch.randint(0, self.codebook_size, c.shape, device=c.device, dtype=c.dtype)
                c = torch.where(drop, rand, c)
            out.append(c)
        return out

    def training_loss(
        self,
        prompt_ids: torch.Tensor,
        prefix_mask: torch.Tensor | None,
        codes: torch.Tensor,
        corruption_mean: float = 0.3,
        loss_alpha: float = 0.0,
    ) -> dict[str, Any]:
        """NCM cross-entropy loss with conditioning corruption and level weights."""
        codec = self.codec[0]
        clean = codec.vq.split_codes(codes)
        corrupt = self.corrupt_codes(codes, corruption_mean)
        z_inputs = codec.vq.inputs_from_codes(corrupt)  # levels 1..K-1
        l0_in = self.l0_queries.expand(codes.shape[0], -1, -1)
        inputs_by_level = [l0_in] + z_inputs
        logits = self.forward_all(prompt_ids, prefix_mask, inputs_by_level)

        level_means: list[torch.Tensor] = []
        level_acc: list[float] = []
        with torch.no_grad():
            for k, lg in enumerate(logits):
                pred = lg.argmax(dim=-1)
                level_acc.append(float((pred == clean[k]).float().mean().item()))
        for k, lg in enumerate(logits):
            V = lg.shape[-1]
            level_means.append(F.cross_entropy(lg.reshape(-1, V).float(), clean[k].reshape(-1)))

        # Per-code loss at alpha=0, per-level loss at alpha=1.
        lens = torch.tensor(self.levels, device=codes.device, dtype=torch.float32)
        weights = torch.pow(lens, 1.0 - float(loss_alpha))
        weights = weights / weights.sum()
        loss = torch.stack(level_means).mul(weights).sum()
        return {
            "loss": loss,
            "level_losses": [float(x.detach().item()) for x in level_means],
            "level_acc": level_acc,
        }

    # ------------------------------------------------------------------
    # Generation: coarse to fine, K function evaluations
    # ------------------------------------------------------------------
    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        prefix_mask: torch.Tensor | None = None,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        return_trajectory: bool = False,
    ) -> dict[str, Any]:
        was_training = self.training
        self.eval()
        try:
            codec = self.codec[0]
            prompt_ids, prefix_mask = self._prepare_prefix(prompt_ids, prefix_mask)
            prefix_emb, prefix_mask = self.encode_prefix(prompt_ids, prefix_mask)
            B = prompt_ids.shape[0]
            device = prompt_ids.device
            z_hat = torch.zeros(B, self.full_length, self.latent_dim, device=device)
            codes: list[torch.Tensor] = []
            trajectory: list[torch.Tensor] = []
            for k in range(self.K):
                if k == 0:
                    latent = self.l0_queries.expand(B, -1, -1)
                else:
                    latent = codec.vq.z_level_for_next(z_hat, k)
                logits_k = self.forward_level(prefix_emb, prefix_mask, k, latent)
                codes_k = sample_from_logits(logits_k, temperature, top_k, top_p)
                codes.append(codes_k)
                trajectory.append(codes_k)
                if k < self.K - 1:
                    z_hat = codec.vq.add_level(z_hat, codes_k, k)
            z_hat = codec.vq.add_level(z_hat, codes[-1], self.K - 1)
            out = {
                "codes": codes,
                "codes_concat": torch.cat(codes, dim=1),
                "z_hat": z_hat,
                "nfe": self.K,
            }
            if return_trajectory:
                out["trajectory"] = trajectory
            return out
        finally:
            self.train(was_training)

    # ------------------------------------------------------------------
    # Checkpoints
    # ------------------------------------------------------------------
    def config_dict(self) -> dict[str, Any]:
        return {
            "prompt_len": self.prompt_len,
            "n_embd": self.n_embd,
            "n_layer": self.n_layer,
            "n_head": self.n_head,
            "dropout": self.dropout,
            "bias": self.bias,
            "shared_heads": self.shared_heads,
            "pad_id": self.pad_id,
        }

    def save(self, path: str | Path, extra: dict[str, Any] | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"state_dict": self.state_dict(), "config": self.config_dict()}
        if extra:
            payload["extra"] = extra
        torch.save(payload, path)

    @classmethod
    def from_checkpoint(
        cls, path: str | Path, codec: VQVAE, map_location: str | torch.device = "cpu"
    ) -> "NCMTransformer":
        payload = torch.load(path, map_location=map_location, weights_only=False)
        model = cls(codec, payload["config"])
        model.load_state_dict(payload["state_dict"])
        return model


def ncm_config_from_cfg(cfg: dict[str, Any], pad_id: int = 1) -> dict[str, Any]:
    m = cfg["ncm"]
    return {
        "prompt_len": int(cfg["data"]["prompt_len"]),
        "n_embd": int(m["n_embd"]),
        "n_layer": int(m["n_layer"]),
        "n_head": int(m["n_head"]),
        "dropout": float(m.get("dropout", 0.1)),
        "bias": bool(m.get("bias", True)),
        "shared_heads": bool(m.get("shared_heads", False)),
        "pad_id": int(pad_id),
    }
