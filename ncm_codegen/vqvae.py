"""Multiscale residual VQ-VAE tokenizer for Python code.

Adapted from the MIT-licensed HazyResearch/ncm implementation (models/vae.py,
models/quant.py) and the paper's Section 3.3: a token encoder produces z in
R^{L x d}; residual vector quantization at increasing resolutions
l_1 < ... < l_K = L produces a hierarchy of discrete codes; a token decoder maps
the cumulative reconstruction back to Python tokens.  Training uses nested
dropout (random truncation to a coarse prefix) plus reconstruction and
commitment losses.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .utils import count_parameters


class LayerNorm(nn.Module):
    def __init__(self, ndim: int, bias: bool = False):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, 1e-6)


class SelfAttention(nn.Module):
    def __init__(self, n_embd: int, n_head: int, dropout: float, bias: bool = True):
        super().__init__()
        assert n_embd % n_head == 0
        self.n_embd = n_embd
        self.n_head = n_head
        self.dropout = float(dropout)
        self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=bias)
        self.c_proj = nn.Linear(n_embd, n_embd, bias=bias)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        hd = C // self.n_head
        q = q.view(B, T, self.n_head, hd).transpose(1, 2)
        k = k.view(B, T, self.n_head, hd).transpose(1, 2)
        v = v.view(B, T, self.n_head, hd).transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y))

    def forward_cached(
        self, x: torch.Tensor, past_kv: tuple[torch.Tensor, torch.Tensor] | None = None
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Inference-only attention with a growing key/value cache (used by AR decoding)."""
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        hd = C // self.n_head
        q = q.view(B, T, self.n_head, hd).transpose(1, 2)
        k = k.view(B, T, self.n_head, hd).transpose(1, 2)
        v = v.view(B, T, self.n_head, hd).transpose(1, 2)
        if past_kv is not None:
            pk, pv = past_kv
            k = torch.cat([pk, k], dim=2)
            v = torch.cat([pv, v], dim=2)
        new_kv = (k, v)
        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=0.0,
            is_causal=bool(past_kv is None and T > 1),
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y)), new_kv


class MLP(nn.Module):
    def __init__(self, n_embd: int, dropout: float, bias: bool = True, ratio: float = 4.0):
        super().__init__()
        h = int(round(ratio * n_embd))
        self.c_fc = nn.Linear(n_embd, h, bias=bias)
        self.c_proj = nn.Linear(h, n_embd, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.c_proj(F.gelu(self.c_fc(x))))


class Block(nn.Module):
    def __init__(self, n_embd: int, n_head: int, dropout: float, bias: bool = True):
        super().__init__()
        self.ln_1 = LayerNorm(n_embd, bias=bias)
        self.attn = SelfAttention(n_embd, n_head, dropout, bias=bias)
        self.ln_2 = LayerNorm(n_embd, bias=bias)
        self.mlp = MLP(n_embd, dropout, bias=bias)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x), attn_mask=attn_mask)
        x = x + self.mlp(self.ln_2(x))
        return x

    def forward_cached(
        self, x: torch.Tensor, past_kv: tuple[torch.Tensor, torch.Tensor] | None = None
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        attn_out, new_kv = self.attn.forward_cached(self.ln_1(x), past_kv)
        x = x + attn_out
        x = x + self.mlp(self.ln_2(x))
        return x, new_kv


class TokenEncoder(nn.Module):
    """Embedding encoder used for both target sequences and conditioned prompts."""

    def __init__(self, vocab_size: int, context_length: int, embed_dim: int, dropout: float):
        super().__init__()
        self.context_length = int(context_length)
        self.wte = nn.Embedding(vocab_size, embed_dim)
        self.wpe = nn.Embedding(context_length, embed_dim)
        self.drop = nn.Dropout(dropout)
        nn.init.normal_(self.wte.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.wpe.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        T = idx.shape[1]
        if T > self.context_length:
            raise ValueError(f"sequence length {T} exceeds encoder context {self.context_length}")
        pos = torch.arange(T, device=idx.device, dtype=torch.long)
        return self.drop(self.wte(idx) + self.wpe(pos))


class TokenDecoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        n_head: int,
        n_layers: int,
        dropout: float,
        bias: bool = True,
    ):
        super().__init__()
        self.blocks = nn.ModuleList(
            [Block(embed_dim, n_head, dropout, bias=bias) for _ in range(max(0, int(n_layers)))]
        )
        self.ln_f = LayerNorm(embed_dim, bias=bias)
        self.head = nn.Linear(embed_dim, vocab_size, bias=False)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.02)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = z
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.ln_f(x))


def area_resize_BCL(x_BCL: torch.Tensor, size: int) -> torch.Tensor:
    return F.interpolate(x_BCL, size=(int(size),), mode="area")


class ResidualConv(nn.Module):
    """Phi_k: blends the upsampled code with a small learned convolution."""

    def __init__(self, embed_dim: int, ratio: float = 0.5, kernel_size: int = 3):
        super().__init__()
        self.ratio = float(ratio)
        self.conv = nn.Conv1d(
            embed_dim, embed_dim, kernel_size=kernel_size, padding=kernel_size // 2
        )
        nn.init.normal_(self.conv.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.conv.bias)

    def forward(self, h_BLC: torch.Tensor) -> torch.Tensor:
        h_BCL = h_BLC.transpose(1, 2)
        y = self.conv(h_BCL).transpose(1, 2)
        return (1.0 - self.ratio) * h_BLC + self.ratio * y


class MultiscaleResidualVQ(nn.Module):
    def __init__(
        self,
        codebook_size: int,
        embed_dim: int,
        levels: Sequence[int],
        commitment_cost: float = 0.25,
        ema_decay: float = 0.95,
        epsilon: float = 1e-5,
        quant_resi: bool = True,
        quant_resi_ratio: float = 0.5,
        dead_code_threshold: float = 0.0,
    ):
        super().__init__()
        self.levels = [int(x) for x in levels]
        if self.levels != sorted(self.levels) or len(set(self.levels)) != len(self.levels):
            raise ValueError(f"levels must be strictly increasing, got {levels}")
        self.full_length = self.levels[-1]
        self.num_levels = len(self.levels)
        self.codebook_size = int(codebook_size)
        self.embed_dim = int(embed_dim)
        self.commitment_cost = float(commitment_cost)
        self.ema_decay = float(ema_decay)
        self.epsilon = float(epsilon)
        self.dead_code_threshold = float(dead_code_threshold)

        self.embeddings = nn.ModuleList(
            [nn.Embedding(self.codebook_size, self.embed_dim) for _ in range(self.num_levels)]
        )
        for emb in self.embeddings:
            nn.init.normal_(emb.weight, mean=0.0, std=0.02)
            emb.weight.requires_grad_(False)
        for i, emb in enumerate(self.embeddings):
            self.register_buffer(f"ema_cluster_size_{i}", torch.ones(self.codebook_size))
            self.register_buffer(f"ema_w_{i}", emb.weight.data.clone())

        self.phi = (
            nn.ModuleList([ResidualConv(self.embed_dim, quant_resi_ratio) for _ in self.levels])
            if quant_resi
            else None
        )

    # ---- low-level quantizer helpers -------------------------------------
    def _distances(self, x: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        return (x * x).sum(-1, keepdim=True) + (e * e).sum(-1) - 2.0 * (x @ e.t())

    def _down_for_quant(self, residual_BLC: torch.Tensor, level_idx: int) -> torch.Tensor:
        target = self.levels[level_idx]
        if target == residual_BLC.shape[1]:
            return residual_BLC
        return area_resize_BCL(residual_BLC.transpose(1, 2), target).transpose(1, 2).contiguous()

    def _up_to_full(self, q_BLC: torch.Tensor, level_idx: int) -> torch.Tensor:
        if self.levels[level_idx] == self.full_length:
            return q_BLC
        q_BCL = q_BLC.transpose(1, 2)
        up = F.interpolate(q_BCL, size=(self.full_length,), mode="linear", align_corners=False)
        return up.transpose(1, 2).contiguous()

    def _apply_phi(self, q_BLC: torch.Tensor, level_idx: int) -> torch.Tensor:
        if self.phi is None:
            return q_BLC
        return self.phi[level_idx](q_BLC)

    def _update_ema(self, level_idx: int, flat: torch.Tensor, indices: torch.Tensor) -> None:
        emb = self.embeddings[level_idx]
        V = self.codebook_size
        counts = torch.bincount(indices.reshape(-1), minlength=V).to(flat.dtype)
        onehot = F.one_hot(indices.reshape(-1), num_classes=V).to(flat.dtype)  # [N, V]
        dw = onehot.t() @ flat.detach()  # [V, d]
        decay = self.ema_decay
        ema_cs = getattr(self, f"ema_cluster_size_{level_idx}")
        ema_w = getattr(self, f"ema_w_{level_idx}")
        ema_cs.mul_(decay).add_(counts, alpha=1.0 - decay)
        total = ema_cs.sum()
        smoothed = (ema_cs + self.epsilon) / (total + V * self.epsilon) * total
        ema_w.mul_(decay).add_(dw, alpha=1.0 - decay)
        emb.weight.data.copy_(ema_w / smoothed.clamp(min=1e-12).unsqueeze(1))
        if self.dead_code_threshold > 0 and flat.shape[0] > 0:
            dead = ema_cs < self.dead_code_threshold
            n_dead = int(dead.sum().item())
            if n_dead > 0:
                src = torch.randint(0, flat.shape[0], (n_dead,), device=flat.device)
                vecs = flat[src].detach().to(emb.weight.dtype)
                emb.weight.data[dead] = vecs
                ema_w[dead] = vecs
                ema_cs[dead] = self.dead_code_threshold

    @torch.no_grad()
    def _quantize_indices(self, residual_BLC: torch.Tensor, i: int, update_ema: bool) -> torch.Tensor:
        flat_in = self._down_for_quant(residual_BLC, i)
        B, l_i, C = flat_in.shape
        e = self.embeddings[i].weight
        d = self._distances(flat_in.reshape(-1, C), e)
        indices = d.argmin(dim=-1).view(B, l_i)
        if update_ema and self.training:
            self._update_ema(i, flat_in.reshape(-1, C), indices)
        return indices

    def z_to_idx(self, z: torch.Tensor, return_zhats: bool = False):
        """Quantize latent z [B,L,d] to concatenated codes [B,sum(levels)]."""
        was_training = self.training
        self.eval()
        try:
            z = z.float()
            residual = z.detach().clone()
            z_hat = torch.zeros_like(residual)
            all_idx: list[torch.Tensor] = []
            zhats: list[torch.Tensor] = []
            for i in range(self.num_levels):
                idx_i = self._quantize_indices(residual, i, update_ema=False)
                q = self.embeddings[i](idx_i)
                quantized = self._apply_phi(self._up_to_full(q, i), i)
                z_hat = z_hat + quantized
                residual = residual - quantized
                all_idx.append(idx_i)
                zhats.append(z_hat)
            idx = torch.cat(all_idx, dim=1)
            return (idx, zhats) if return_zhats else idx
        finally:
            self.train(was_training)

    # ---- codebook-value helpers (no gradients) ----------------------------
    @torch.no_grad()
    def add_level(self, z_hat: torch.Tensor, codes: torch.Tensor, level_idx: int) -> torch.Tensor:
        q = self.embeddings[level_idx](codes)
        return z_hat + self._apply_phi(self._up_to_full(q, level_idx), level_idx)

    @torch.no_grad()
    def z_level_for_next(self, z_hat: torch.Tensor, next_level_idx: int) -> torch.Tensor:
        target = self.levels[next_level_idx]
        if target == self.full_length:
            return z_hat
        return area_resize_BCL(z_hat.transpose(1, 2), target).transpose(1, 2).contiguous()

    @torch.no_grad()
    def inputs_from_codes(self, code_list: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        """Return conditioning inputs for levels 1..K-1 from codes of earlier levels."""
        if len(code_list) != self.num_levels:
            raise ValueError(f"expected {self.num_levels} code levels, got {len(code_list)}")
        B = code_list[0].shape[0]
        z_hat = torch.zeros(B, self.full_length, self.embed_dim, device=code_list[0].device)
        out: list[torch.Tensor] = []
        for i in range(self.num_levels - 1):
            z_hat = self.add_level(z_hat, code_list[i], i)
            out.append(self.z_level_for_next(z_hat, i + 1))
        return out

    @torch.no_grad()
    def z_hat_from_codes(self, code_list: Sequence[torch.Tensor]) -> torch.Tensor:
        B = code_list[0].shape[0]
        z_hat = torch.zeros(B, self.full_length, self.embed_dim, device=code_list[0].device)
        for i, codes in enumerate(code_list):
            z_hat = self.add_level(z_hat, codes, i)
        return z_hat

    def split_codes(self, codes: torch.Tensor) -> list[torch.Tensor]:
        return list(torch.split(codes, self.levels, dim=1))

    # ---- main training / analysis forward ---------------------------------
    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Quantize z and return STE quantized latent, VQ loss, and diagnostics.

        During training, nested dropout truncates the hierarchy to a uniformly
        sampled coarse prefix (at least `min_keep_levels`), encouraging each
        prefix to be independently decodable.
        """
        z = z.float()
        B, L, C = z.shape
        if L != self.full_length:
            raise ValueError(f"expected latent length {self.full_length}, got {L}")
        residual = z.detach().clone()
        z_hat = torch.zeros_like(residual)
        indices_list: list[torch.Tensor] = []
        zhats: list[torch.Tensor] = []
        for i in range(self.num_levels):
            idx_i = self._quantize_indices(residual, i, update_ema=self.training)
            q = self.embeddings[i](idx_i)
            quantized = self._apply_phi(self._up_to_full(q, i), i)
            z_hat = z_hat + quantized
            residual = residual - quantized
            indices_list.append(idx_i)
            zhats.append(z_hat)

        # Nested dropout: choose how many levels the decoder gets to see.
        keep_levels = self.num_levels
        nested_dropout = float(getattr(self, "nested_dropout", 0.0))
        min_keep = int(getattr(self, "min_keep_levels", 2))
        if self.training and nested_dropout > 0.0 and self.num_levels > min_keep:
            if float(torch.rand((), device=z.device)) < nested_dropout:
                # Inclusive range [min_keep, num_levels] so full-depth decoding
                # also occurs during the nested-dropout branch.
                keep_levels = int(torch.randint(min_keep, self.num_levels + 1, ()))
        selected = zhats[keep_levels - 1]

        # Straight-through estimator: gradients flow to the encoder via z.
        z_q = z + (selected - z).detach()
        vq_loss = self.commitment_cost * F.mse_loss(selected.detach(), z) + F.mse_loss(
            selected, z.detach()
        )
        with torch.no_grad():
            util = [
                torch.unique(idx_i).numel() / float(self.codebook_size) for idx_i in indices_list
            ]
        info = {
            "keep_levels": keep_levels,
            "utilization": util,
            "indices": indices_list,
            "zhats": zhats,
        }
        return z_q, vq_loss, info


class VQVAE(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        embed_dim: int,
        codebook_size: int,
        levels: Sequence[int],
        n_head: int = 4,
        dec_layers: int = 1,
        dropout: float = 0.1,
        commitment_cost: float = 0.25,
        ema_decay: float = 0.95,
        nested_dropout: float = 0.5,
        min_keep_levels: int = 2,
        quant_resi: bool = True,
        quant_resi_ratio: float = 0.5,
        dead_code_threshold: float = 0.0,
        bias: bool = True,
    ):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.context_length = int(context_length)
        self.embed_dim = int(embed_dim)
        self.levels = [int(x) for x in levels]
        if self.levels[-1] != self.context_length:
            raise ValueError(
                f"last level must equal context_length ({self.context_length}), got {self.levels}"
            )
        self.encoder = TokenEncoder(vocab_size, context_length, embed_dim, dropout)
        self.vq = MultiscaleResidualVQ(
            codebook_size=codebook_size,
            embed_dim=embed_dim,
            levels=levels,
            commitment_cost=commitment_cost,
            ema_decay=ema_decay,
            quant_resi=quant_resi,
            quant_resi_ratio=quant_resi_ratio,
            dead_code_threshold=dead_code_threshold,
        )
        self.vq.nested_dropout = float(nested_dropout)
        self.vq.min_keep_levels = int(min_keep_levels)
        self.decoder = TokenDecoder(vocab_size, embed_dim, n_head, dec_layers, dropout, bias=bias)
        self.num_codes = sum(self.levels)

    @torch.no_grad()
    def encode_latent(self, idx: torch.Tensor) -> torch.Tensor:
        was_training = self.training
        self.eval()
        try:
            return self.encoder(idx)
        finally:
            self.train(was_training)

    @torch.no_grad()
    def encode_indices(self, idx: torch.Tensor) -> torch.Tensor:
        was_training = self.training
        self.eval()
        try:
            z = self.encoder(idx)
            return self.vq.z_to_idx(z)
        finally:
            self.train(was_training)

    @torch.no_grad()
    def encode_prompt(self, prompt_ids: torch.Tensor) -> torch.Tensor:
        """Encode a prompt of length P <= context_length with the frozen encoder."""
        was_training = self.training
        self.eval()
        try:
            return self.encoder(prompt_ids)
        finally:
            self.train(was_training)

    @torch.no_grad()
    def decode_codes(self, codes: torch.Tensor) -> torch.Tensor:
        """Return token logits [B,L,V] from concatenated hierarchy codes."""
        was_training = self.training
        self.eval()
        try:
            z_hat = self.vq.z_hat_from_codes(self.vq.split_codes(codes))
            return self.decoder(z_hat)
        finally:
            self.train(was_training)

    @torch.no_grad()
    def partial_decodes(self, codes: torch.Tensor) -> list[torch.Tensor]:
        """Greedy token ids after each level (for hierarchy analysis)."""
        code_list = self.vq.split_codes(codes)
        out: list[torch.Tensor] = []
        B = codes.shape[0]
        z_hat = torch.zeros(B, self.context_length, self.embed_dim, device=codes.device)
        for i in range(len(self.levels)):
            z_hat = self.vq.add_level(z_hat, code_list[i], i)
            logits = self.decoder(z_hat)
            out.append(logits.argmax(dim=-1))
        return out

    def forward(
        self, idx: torch.Tensor, return_info: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any] | None]:
        z = self.encoder(idx)
        z_q, vq_loss, info = self.vq(z)
        logits = self.decoder(z_q)
        return (logits, vq_loss, info) if return_info else (logits, vq_loss, None)

    # ---- checkpoints ------------------------------------------------------
    @staticmethod
    def config_dict(model: "VQVAE") -> dict[str, Any]:
        first_block = model.decoder.blocks[0] if len(model.decoder.blocks) else None
        return {
            "vocab_size": model.vocab_size,
            "context_length": model.context_length,
            "embed_dim": model.embed_dim,
            "codebook_size": model.vq.codebook_size,
            "levels": model.levels,
            "n_head": first_block.attn.n_head if first_block is not None else 4,
            "dec_layers": len(model.decoder.blocks),
            "dropout": first_block.attn.resid_dropout.p if first_block is not None else 0.0,
            "commitment_cost": model.vq.commitment_cost,
            "ema_decay": model.vq.ema_decay,
            "nested_dropout": float(getattr(model.vq, "nested_dropout", 0.0)),
            "min_keep_levels": int(getattr(model.vq, "min_keep_levels", 2)),
            "quant_resi": model.vq.phi is not None,
            "quant_resi_ratio": model.vq.phi[0].ratio if model.vq.phi is not None else 0.5,
            "dead_code_threshold": model.vq.dead_code_threshold,
            "bias": bool(first_block.attn.c_attn.bias is not None) if first_block is not None else True,
        }

    def save(self, path: str | Path, extra: dict[str, Any] | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"state_dict": self.state_dict(), "config": self.config_dict(self)}
        if extra:
            payload["extra"] = extra
        torch.save(payload, path)

    @classmethod
    def from_checkpoint(cls, path: str | Path, map_location: str = "cpu") -> "VQVAE":
        payload = torch.load(path, map_location=map_location, weights_only=False)
        cfg = dict(payload["config"])
        model = cls(**cfg)
        model.load_state_dict(payload["state_dict"])
        return model


# ---------------------------------------------------------------------------
# Convenience constructors from project configs
# ---------------------------------------------------------------------------

def codec_kwargs_from_cfg(cfg: dict[str, Any], vocab_size: int) -> dict[str, Any]:
    v = cfg["vqvae"]
    return {
        "vocab_size": int(vocab_size),
        "context_length": int(v["context_length"]),
        "embed_dim": int(v["embed_dim"]),
        "codebook_size": int(v["codebook_size"]),
        "levels": [int(x) for x in v["levels"]],
        "n_head": int(v.get("n_head", 4)),
        "dec_layers": int(v.get("dec_layers", 1)),
        "dropout": float(v.get("dropout", 0.1)),
        "commitment_cost": float(v.get("commitment_cost", 0.25)),
        "ema_decay": float(v.get("ema_decay", 0.95)),
        "nested_dropout": float(v.get("nested_dropout", 0.5)),
        "min_keep_levels": int(v.get("min_keep_levels", 2)),
        "quant_resi": bool(v.get("quant_resi", True)),
        "quant_resi_ratio": float(v.get("quant_resi_ratio", 0.5)),
        "dead_code_threshold": float(v.get("dead_code_threshold", 0.0)),
    }
