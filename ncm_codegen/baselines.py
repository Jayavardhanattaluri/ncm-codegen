"""Matched autoregressive (AR) and diffusion baselines for NCM code generation.

* ARTransformer: a decoder-only causal LM with tied input/output embeddings.
* MaskedDiffusionLM: a masked diffusion LM (MDLM-style) over the target code,
  conditioned on a visible prompt prefix, with a two-stage
  teacher -> few-step student distillation helper.

Both use the same BPE vocabulary, prompt/target layout, and approximately the
same generator parameter count as the NCM transformer (see configs + report).
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ncm import sample_from_logits
from .vqvae import Block, LayerNorm


class _Backbone(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        n_embd: int,
        n_layer: int,
        n_head: int,
        dropout: float,
        bias: bool = True,
    ):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.context_length = int(context_length)
        self.n_embd = int(n_embd)
        self.n_layer = int(n_layer)
        self.n_head = int(n_head)
        self.dropout = float(dropout)
        self.bias = bool(bias)
        self.wte = nn.Embedding(self.vocab_size, self.n_embd)
        self.wpe = nn.Embedding(self.context_length, self.n_embd)
        self.drop = nn.Dropout(self.dropout)
        self.blocks = nn.ModuleList(
            [Block(self.n_embd, self.n_head, self.dropout, self.bias) for _ in range(self.n_layer)]
        )
        self.ln_f = LayerNorm(self.n_embd, bias=self.bias)
        self.lm_head = nn.Linear(self.n_embd, self.vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight  # tied embeddings
        nn.init.normal_(self.wte.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.wpe.weight, mean=0.0, std=0.02)

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        T = input_ids.shape[1]
        if T > self.context_length:
            raise ValueError(f"sequence length {T} exceeds context_length {self.context_length}")
        pos = torch.arange(T, device=input_ids.device, dtype=torch.long)
        return self.drop(self.wte(input_ids) + self.wpe(pos))

    def run_blocks(
        self, x: torch.Tensor, attn_mask: torch.Tensor | None = None, is_causal: bool = False
    ) -> torch.Tensor:
        for blk in self.blocks:
            if is_causal and attn_mask is None:
                # A causal mask is built once on the fly by the caller for clarity.
                x = blk(x, attn_mask=None)
            else:
                x = blk(x, attn_mask=attn_mask)
        return self.ln_f(x)

    # ---- checkpoints ------------------------------------------------------
    def config_dict(self) -> dict[str, Any]:
        return {
            "vocab_size": self.vocab_size,
            "context_length": self.context_length,
            "n_embd": self.n_embd,
            "n_layer": self.n_layer,
            "n_head": self.n_head,
            "dropout": self.dropout,
            "bias": self.bias,
        }

    def save(self, path: str | Path, extra: dict[str, Any] | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"arch": self.arch, "state_dict": self.state_dict(), "config": self.config_dict()}
        if extra:
            payload["extra"] = extra
        torch.save(payload, path)


class ARTransformer(_Backbone):
    arch = "ar"

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(input_ids)
        T = x.shape[1]
        # Explicit causal mask so the same Block implementation is used everywhere.
        causal = torch.full((T, T), float("-inf"), device=x.device, dtype=x.dtype)
        causal = torch.triu(causal, diagonal=1)
        for blk in self.blocks:
            x = blk(x, attn_mask=causal)
        x = self.ln_f(x)
        return self.lm_head(x)

    def forward_with_cache(
        self,
        input_ids: torch.Tensor,
        past_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """Causal forward pass that reuses (and extends) per-layer K/V caches."""
        T = input_ids.shape[1]
        past_len = int(past_kv[0][0].shape[2]) if past_kv else 0
        if past_len + T > self.context_length:
            raise ValueError(
                f"sequence length {past_len + T} exceeds context_length {self.context_length}"
            )
        pos = torch.arange(past_len, past_len + T, device=input_ids.device, dtype=torch.long)
        x = self.drop(self.wte(input_ids) + self.wpe(pos))
        new_cache: list[tuple[torch.Tensor, torch.Tensor]] = []
        for i, blk in enumerate(self.blocks):
            x, kv = blk.forward_cached(x, past_kv[i] if past_kv is not None else None)
            new_cache.append(kv)
        x = self.ln_f(x)
        return self.lm_head(x), new_cache

    def loss(
        self,
        prompt_ids: torch.Tensor,
        target_ids: torch.Tensor,
        pad_id: int,
    ) -> dict[str, Any]:
        P = prompt_ids.shape[1]
        inputs = torch.cat([prompt_ids, target_ids[:, :-1]], dim=1)
        logits = self.forward(inputs)[:, P - 1 : P - 1 + target_ids.shape[1], :]
        V = logits.shape[-1]
        loss = F.cross_entropy(
            logits.reshape(-1, V).float(), target_ids.reshape(-1), ignore_index=int(pad_id)
        )
        with torch.no_grad():
            pred = logits.argmax(-1)
            valid = target_ids != int(pad_id)
            acc = float(((pred == target_ids) & valid).sum().item() / max(1, int(valid.sum().item())))
        return {"loss": loss, "token_acc": acc}

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        pad_id: int,
        eos_id: int,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
    ) -> dict[str, Any]:
        was_training = self.training
        self.eval()
        try:
            B, P = prompt_ids.shape
            seq = prompt_ids.clone()
            finished = torch.zeros(B, dtype=torch.bool, device=seq.device)
            generated: list[torch.Tensor] = []
            steps = 0
            # Prefill the prompt once, then feed one token per step through the KV cache.
            logits, cache = self.forward_with_cache(seq, None)
            logits = logits[:, -1, :]
            for _ in range(int(max_new_tokens)):
                tok = sample_from_logits(logits, temperature, top_k, top_p)
                tok = torch.where(finished, torch.full_like(tok, int(pad_id)), tok)
                generated.append(tok)
                finished = finished | (tok == int(eos_id))
                steps += 1
                if bool(finished.all()) or steps >= int(max_new_tokens):
                    break
                # Already-finished rows are fed PAD; their logits are ignored.
                logits, cache = self.forward_with_cache(tok[:, None], cache)
                logits = logits[:, -1, :]
            if generated:
                tokens = torch.stack(generated, dim=1)
            else:
                tokens = torch.empty((B, 0), dtype=torch.long, device=seq.device)
            if tokens.shape[1] < max_new_tokens:
                pad = torch.full(
                    (B, max_new_tokens - tokens.shape[1]), int(pad_id), dtype=torch.long, device=tokens.device
                )
                tokens = torch.cat([tokens, pad], dim=1)
            return {"tokens": tokens, "nfe": steps}
        finally:
            self.train(was_training)


class MaskedDiffusionLM(_Backbone):
    arch = "diffusion"

    def __init__(
        self,
        *args,
        pad_id: int = 1,
        mask_id: int = 2,
        target_len: int | None = None,
        length_head: bool = False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.pad_id = int(pad_id)
        self.mask_id = int(mask_id)
        self.prompt_len = None  # set by callers via prompt_ids width
        # Padding-masked training only defines the model on target prefixes that
        # end at EOS; positions after EOS are PAD keys and are invisible.  To
        # start denoising in-distribution without oracle lengths, an optional
        # prompt-only head predicts the target length (including EOS).  It is
        # disabled by default so existing pilot checkpoints load unchanged.
        self.target_len = int(target_len) if target_len is not None else None
        self.use_length_head = bool(length_head)
        if self.use_length_head:
            if self.target_len is None or self.target_len <= 0:
                raise ValueError("length_head=True requires a positive target_len")
            hidden = max(16, self.n_embd // 2)
            self.length_head = nn.Sequential(
                nn.Linear(self.n_embd, hidden),
                nn.GELU(),
                nn.Linear(hidden, self.target_len + 1),
            )

    # ---- prompt-only target-length prediction -----------------------------
    def _prompt_pooled_features(self, prompt_ids: torch.Tensor) -> torch.Tensor:
        """Mean-pool prompt token+position embeddings over non-pad positions."""
        P = prompt_ids.shape[1]
        pos = torch.arange(P, device=prompt_ids.device, dtype=torch.long)
        x = self.wte(prompt_ids) + self.wpe(pos)[None, :, :]
        valid = (prompt_ids != int(self.pad_id)).float()
        valid[:, 0] = 1.0
        return (x * valid.unsqueeze(-1)).sum(dim=1) / valid.sum(dim=1, keepdim=True).clamp(min=1.0)

    def predict_length_logits(self, prompt_ids: torch.Tensor) -> torch.Tensor:
        """Return length-class logits [B, target_len+1] from the prompt alone."""
        if not self.use_length_head:
            raise RuntimeError("model was built without a length head")
        return self.length_head(self._prompt_pooled_features(prompt_ids))

    def predict_length(self, prompt_ids: torch.Tensor, target_len: int | None = None) -> torch.Tensor:
        """Predict target length including EOS, clamped to [1, target_len]."""
        if not self.use_length_head:
            raise RuntimeError("model was built without a length head")
        logits = self.predict_length_logits(prompt_ids)
        max_len = int(target_len if target_len is not None else self.target_len)
        max_len = min(max_len, logits.shape[-1] - 1)
        logits = logits.clone()
        logits[..., 0] = float("-inf")
        if max_len + 1 < logits.shape[-1]:
            logits[..., max_len + 1 :] = float("-inf")
        return logits.argmax(dim=-1).clamp(min=1, max=max_len)

    def length_loss(self, prompt_ids: torch.Tensor, target_ids: torch.Tensor) -> dict[str, Any]:
        """Cross-entropy on the number of real target tokens (including EOS)."""
        if not self.use_length_head:
            raise RuntimeError("model was built without a length head")
        lengths = (target_ids != int(self.pad_id)).sum(dim=1).clamp(min=1, max=self.target_len)
        logits = self.predict_length_logits(prompt_ids)
        loss = F.cross_entropy(logits.float(), lengths)
        with torch.no_grad():
            acc = float((logits.argmax(dim=-1) == lengths).float().mean().item())
        return {"loss": loss, "length_acc": acc}

    def _initial_target(
        self,
        batch_size: int,
        target_len: int,
        device: torch.device,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if lengths is None:
            return torch.full((batch_size, int(target_len)), int(self.mask_id), dtype=torch.long, device=device)
        lengths = lengths.to(device=device, dtype=torch.long).clamp(min=1, max=int(target_len))
        pos = torch.arange(int(target_len), device=device, dtype=torch.long)[None, :]
        active = pos < lengths[:, None]
        return torch.where(
            active,
            torch.full((batch_size, int(target_len)), int(self.mask_id), dtype=torch.long, device=device),
            torch.full((batch_size, int(target_len)), int(self.pad_id), dtype=torch.long, device=device),
        )

    def _prefix_lm_mask(
        self,
        prompt_ids: torch.Tensor,
        target_len: int,
        dtype: torch.dtype,
        target_input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, P = prompt_ids.shape
        T = P + target_len
        allowed = torch.zeros((T, T), dtype=torch.bool, device=prompt_ids.device)
        allowed[:P, :P] = True
        allowed[P:, :P] = True
        allowed[P:, P:] = True
        allow = allowed.unsqueeze(0).expand(B, T, T).clone()
        pm = (prompt_ids != self.pad_id).clone()
        pm[:, 0] = True
        allow[:, :, :P] &= pm[:, None, :]
        if target_input_ids is not None:
            # Target padding keys are invisible too, so padded positions cannot
            # affect logits (and therefore cannot affect the padding-free loss).
            tm = target_input_ids != self.pad_id
            allow[:, :, P:] &= tm[:, None, :]
        mask = torch.zeros((B, 1, T, T), dtype=dtype, device=prompt_ids.device)
        mask.masked_fill_(~allow[:, None, :, :], float("-inf"))
        return mask

    def forward_with_prompt(self, prompt_ids: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
        """Return logits for target positions [B,L,V]."""
        P = prompt_ids.shape[1]
        input_ids = torch.cat([prompt_ids, target_ids], dim=1)
        x = self.embed(input_ids)
        mask = self._prefix_lm_mask(prompt_ids, target_ids.shape[1], x.dtype, target_input_ids=target_ids)
        for blk in self.blocks:
            x = blk(x, attn_mask=mask)
        x = self.ln_f(x)
        return self.lm_head(x[:, P:, :])

    # ---- MDLM training objective -----------------------------------------
    def mdlm_loss(
        self, prompt_ids: torch.Tensor, target_ids: torch.Tensor, min_t: float = 0.05
    ) -> dict[str, Any]:
        B, L = target_ids.shape
        device = target_ids.device
        # Padding is not a prediction target: only real tokens (including EOS)
        # are masked, scored, and counted in the accuracy.  This mirrors the
        # padding-ignoring losses used by AR and the codec.
        valid = target_ids != int(self.pad_id)
        has_valid = valid.any(dim=1)
        t = torch.rand(B, device=device) * (1.0 - min_t) + min_t  # [B]
        mask = (torch.rand((B, L), device=device) < t[:, None]) & valid
        # Ensure at least one real (valid) position is masked per example.
        empty = ~mask.any(dim=1) & has_valid
        if bool(empty.any()):
            rand_scores = torch.rand((B, L), device=device).masked_fill(~valid, -1.0)
            idx = rand_scores.argmax(dim=1)
            mask[empty, idx[empty]] = True
        noisy = torch.where(mask, torch.full_like(target_ids, self.mask_id), target_ids)
        logits = self.forward_with_prompt(prompt_ids, noisy)
        V = logits.shape[-1]
        ce = F.cross_entropy(
            logits.reshape(-1, V).float(),
            target_ids.reshape(-1),
            reduction="none",
            ignore_index=int(self.pad_id),
        ).view(B, L)
        denom = mask.sum(dim=1).clamp(min=1).float()
        per_ex = (ce * mask.float()).sum(dim=1) / denom
        row_weight = has_valid.float()
        loss = (per_ex / t * row_weight).sum() / row_weight.sum().clamp(min=1.0)
        with torch.no_grad():
            pred = logits.argmax(-1)
            acc = float(((pred == target_ids) & mask).sum().item() / max(1, int(mask.sum().item())))
            mean_mask = float(mask.float().sum().item() / max(1, int(valid.sum().item())))
        return {"loss": loss, "mask_acc": acc, "mean_mask": mean_mask}

    # ---- sampling ---------------------------------------------------------
    def _unmask_step(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        remaining_steps: int,
        mask_id: int,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
    ) -> torch.Tensor:
        """Predict all positions and unmask the most confident masked tokens."""
        B, L, V = logits.shape
        device = logits.device
        current_mask = target == int(mask_id)
        probs = F.softmax(logits.float(), dim=-1)
        conf = probs.max(dim=-1).values  # [B,L]
        conf = conf.masked_fill(~current_mask, float("-inf"))
        pred = sample_from_logits(logits, temperature, top_k, top_p)
        target_new = target.clone()
        for b in range(B):
            m = current_mask[b]
            rem = int(m.sum().item())
            if rem == 0:
                continue
            n_unmask = (rem + int(remaining_steps) - 1) // int(remaining_steps)
            n_unmask = max(1, min(rem, n_unmask))
            scores = conf[b]
            idx = torch.topk(scores, k=n_unmask, dim=-1).indices
            target_new[b, idx] = pred[b, idx]
        return target_new

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        steps: int,
        target_len: int | None = None,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        lengths: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Denoise target tokens from an initial all-MASK (or length-trimmed) state.

        With a length head (and no explicit ``lengths``), the prompt-only head
        predicts each target's active length first.  Positions at or beyond the
        predicted length are initialized as PAD and never become MASK keys, so
        sampling stays inside the padding-masked training distribution.  Legacy
        models without a length head keep the original all-MASK over
        ``target_len`` behavior for pilot reproducibility.
        """
        was_training = self.training
        self.eval()
        try:
            B = prompt_ids.shape[0]
            device = prompt_ids.device
            L = int(target_len if target_len is not None else self.target_len)
            if lengths is None and self.use_length_head:
                lengths = self.predict_length(prompt_ids, target_len=L)
            target = self._initial_target(B, L, device, lengths)
            for s in range(int(steps)):
                remaining = int(steps) - s
                logits = self.forward_with_prompt(prompt_ids, target)
                target = self._unmask_step(
                    logits, target, remaining, self.mask_id, temperature, top_k, top_p
                )
            return {"tokens": target, "nfe": int(steps), "lengths": lengths}
        finally:
            self.train(was_training)

    @torch.no_grad()
    def sample_intermediate(
        self,
        prompt_ids: torch.Tensor,
        steps: int,
        target_len: int,
        temperature: float = 0.0,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run steps-1 deterministic denoising steps and return the masked state.

        When ``lengths`` is given, only those active target positions start as
        MASK and all later positions start as PAD.  This is the state
        distribution used by padding-masked training and by ``distill_loss``.
        """
        was_training = self.training
        self.eval()
        try:
            B = prompt_ids.shape[0]
            device = prompt_ids.device
            L = int(target_len)
            if lengths is None and self.use_length_head:
                lengths = self.predict_length(prompt_ids, target_len=L)
            target = self._initial_target(B, L, device, lengths)
            for s in range(max(0, int(steps) - 1)):
                remaining = int(steps) - s
                logits = self.forward_with_prompt(prompt_ids, target)
                target = self._unmask_step(logits, target, remaining, self.mask_id, temperature)
            return target
        finally:
            self.train(was_training)

    # ---- Distilled masked-diffusion training ------------------------------------------
    def distill_loss(
        self,
        teacher: "MaskedDiffusionLM",
        prompt_ids: torch.Tensor,
        target_ids: torch.Tensor,
        steps: int,
        temperature: float = 1.0,
    ) -> dict[str, Any]:
        """Match teacher's final prediction from a teacher-generated intermediate state.

        Progressive distillation: teacher runs `steps-1` deterministic denoising
        steps to produce x_inter (some positions still masked); student is trained
        to reproduce teacher's soft distribution on those remaining positions in
        one step.  With steps=1 this reduces to matching the teacher on fully
        masked input (the all-MASK state needed at inference step 1).

        Teacher rollouts use the true active target length of each example
        (tokens through EOS); positions after EOS stay PAD rather than MASK, so
        teacher and student never see out-of-distribution MASK padding keys.
        """
        B, L = target_ids.shape
        valid = target_ids != int(self.pad_id)
        lengths = valid.sum(dim=1)
        x_inter = teacher.sample_intermediate(
            prompt_ids, steps=steps, target_len=L, lengths=lengths
        )
        with torch.no_grad():
            teacher_logits = teacher.forward_with_prompt(prompt_ids, x_inter)
            teacher_probs = F.softmax(teacher_logits.float() / temperature, dim=-1)
        student_logits = self.forward_with_prompt(prompt_ids, x_inter)
        # Padding positions are not distilled either; only real target tokens
        # (including EOS) contribute to the distillation loss.
        remain = (x_inter == self.mask_id) & valid
        if not bool(remain.any()):
            # Degenerate batch (teacher unmasked every valid position): fall
            # back to the valid positions so the student still gets a signal.
            remain = valid
        if not bool(remain.any()):
            remain = torch.ones_like(remain)
        log_p = F.log_softmax(student_logits.float() / temperature, dim=-1)
        kl = (teacher_probs * (teacher_probs.clamp_min(1e-9).log() - log_p)).sum(dim=-1)
        loss = (kl * remain.float()).sum() / remain.float().sum().clamp(min=1.0)
        with torch.no_grad():
            pred = student_logits.argmax(-1)
            tpred = teacher_logits.argmax(-1)
            agree = float(((pred == tpred) & remain).sum().item() / max(1, int(remain.sum().item())))
            rem_frac = float(remain.float().sum().item() / max(1, int(valid.sum().item())))
        return {"loss": loss, "agree_with_teacher": agree, "remaining_mask_frac": rem_frac}

    # ---- checkpoints ------------------------------------------------------
    def config_dict(self) -> dict[str, Any]:
        cfg = super().config_dict()
        cfg.update(
            {
                "pad_id": self.pad_id,
                "mask_id": self.mask_id,
                "target_len": self.target_len,
                "length_head": self.use_length_head,
            }
        )
        return cfg


def ar_config_from_cfg(cfg: dict[str, Any], vocab_size: int) -> dict[str, Any]:
    m = cfg["ar"]
    return {
        "vocab_size": int(vocab_size),
        "context_length": int(cfg["data"]["prompt_len"]) + int(cfg["data"]["target_len"]),
        "n_embd": int(m["n_embd"]),
        "n_layer": int(m["n_layer"]),
        "n_head": int(m["n_head"]),
        "dropout": float(m.get("dropout", 0.1)),
        "bias": bool(m.get("bias", True)),
    }


def diffusion_config_from_cfg(cfg: dict[str, Any], vocab_size: int, pad_id: int, mask_id: int) -> dict[str, Any]:
    m = cfg["diffusion"]
    return {
        "vocab_size": int(vocab_size),
        "context_length": int(cfg["data"]["prompt_len"]) + int(cfg["data"]["target_len"]),
        "n_embd": int(m["n_embd"]),
        "n_layer": int(m["n_layer"]),
        "n_head": int(m["n_head"]),
        "dropout": float(m.get("dropout", 0.1)),
        "bias": bool(m.get("bias", True)),
        "pad_id": int(pad_id),
        "mask_id": int(mask_id),
        "target_len": int(cfg["data"]["target_len"]) if cfg.get("data", {}).get("target_len") is not None else None,
        "length_head": bool(m.get("length_head", False)),
    }


def build_ar(cfg: dict[str, Any], vocab_size: int) -> ARTransformer:
    return ARTransformer(**ar_config_from_cfg(cfg, vocab_size))


def build_diffusion(cfg: dict[str, Any], vocab_size: int, pad_id: int, mask_id: int) -> MaskedDiffusionLM:
    return MaskedDiffusionLM(**diffusion_config_from_cfg(cfg, vocab_size, pad_id, mask_id))


def load_model_checkpoint(
    path: str | Path, map_location: str | torch.device = "cpu"
) -> tuple[nn.Module, dict[str, Any], dict[str, Any]]:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    arch = payload.get("arch")
    cfg = payload["config"]
    if arch == "ar":
        model: nn.Module = ARTransformer(**cfg)
    elif arch == "diffusion":
        model = MaskedDiffusionLM(**cfg)
    else:
        raise ValueError(f"Unknown checkpoint arch: {arch}")
    model.load_state_dict(payload["state_dict"])
    return model, cfg, payload.get("extra", {})


def clone_teacher_to_student(teacher: MaskedDiffusionLM) -> MaskedDiffusionLM:
    student = MaskedDiffusionLM(**teacher.config_dict())
    student.load_state_dict(copy.deepcopy(teacher.state_dict()))
    return student
