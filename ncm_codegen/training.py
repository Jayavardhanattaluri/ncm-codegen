"""Training loops for the VQ-VAE codec, NCM, AR, and distilled masked-diffusion models.

All generators share the same tokenized dataset, optimizer/swanup-cosine
schedule, batch size, and total optimizer-step budget (see `train.steps` in
the configs).  Every loop records wall-clock time, step count, losses, and
validation metrics into an artifact history file so the report can compare
training cost directly.
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .baselines import (
    ARTransformer,
    MaskedDiffusionLM,
    build_ar,
    build_diffusion,
    clone_teacher_to_student,
    load_model_checkpoint,
)
from .config import get, paths
from .data import load_processed
from .ncm import NCMTransformer, ncm_config_from_cfg
from .tokenizer import CodeTokenizer
from .utils import (
    AverageMeter,
    Timer,
    count_parameters,
    cuda_memory_mb,
    ensure_dir,
    load_json,
    log,
    pick_device,
    save_json,
    set_seed,
)
from .vqvae import VQVAE, codec_kwargs_from_cfg

TRAIN_CFG = "train"


# ---------------------------------------------------------------------------
# Tokenized dataset
# ---------------------------------------------------------------------------

def tokenizer_dir(cfg: dict[str, Any]) -> Path:
    return paths(cfg)["tokenizer"]


def load_project_tokenizer(cfg: dict[str, Any]) -> CodeTokenizer:
    path = tokenizer_dir(cfg) / "tokenizer.json"
    if not path.exists():
        raise FileNotFoundError(f"Tokenizer not found at {path}; run `train-tokenizer` first")
    return CodeTokenizer.load(path)


def _tokenize_split(
    rows: list[dict[str, Any]],
    tok: CodeTokenizer,
    prompt_len: int,
    target_len: int,
) -> dict[str, Any]:
    prompts: list[list[int]] = []
    targets: list[list[int]] = []
    dropped = 0
    prompt_truncated = 0
    for row in rows:
        p_ids = tok.encode(row["prompt"])
        if len(p_ids) > prompt_len:
            prompt_truncated += 1
            p_ids = p_ids[:prompt_len]
        p_ids = p_ids + [tok.pad_id] * (prompt_len - len(p_ids))
        t_ids = tok.encode(row["code"])
        if len(t_ids) + 1 > target_len:  # leave room for EOS
            dropped += 1
            continue
        t_ids = t_ids + [tok.eos_id]
        t_ids = t_ids + [tok.pad_id] * (target_len - len(t_ids))
        prompts.append(p_ids)
        targets.append(t_ids)
    return {
        "prompt_ids": torch.tensor(prompts, dtype=torch.long).view(-1, prompt_len),
        "target_ids": torch.tensor(targets, dtype=torch.long).view(-1, target_len),
        "dropped_too_long": dropped,
        "prompt_truncated": prompt_truncated,
        "kept": len(prompts),
    }


def build_tokenized_datasets(cfg: dict[str, Any], tok: CodeTokenizer) -> dict[str, dict[str, Any]]:
    """Tokenize train/val function examples, discarding targets longer than L-1."""
    P = paths(cfg)
    cache = P["processed"] / "tokenized.pt"
    prompt_len = int(get(cfg, "data.prompt_len", 128))
    target_len = int(get(cfg, "data.target_len", 192))
    if cache.exists():
        obj = torch.load(cache, weights_only=False)
        if (
            obj.get("vocab_size") == tok.vocab_size
            and obj.get("prompt_len") == prompt_len
            and obj.get("target_len") == target_len
            and obj.get("tokenizer_vocab") == tok.vocab_size
            and obj.get("tokenizer_mtime") == (tokenizer_dir(cfg) / "tokenizer.json").stat().st_mtime
        ):
            return obj
    data = load_processed(cfg)
    out: dict[str, Any] = {
        "vocab_size": tok.vocab_size,
        "prompt_len": prompt_len,
        "target_len": target_len,
        "tokenizer_vocab": tok.vocab_size,
        "tokenizer_mtime": (tokenizer_dir(cfg) / "tokenizer.json").stat().st_mtime,
        "stats": {},
    }
    for split in ("train", "val"):
        ds = _tokenize_split(data[split], tok, prompt_len, target_len)
        out[split] = {
            "prompt_ids": ds["prompt_ids"],
            "target_ids": ds["target_ids"],
        }
        out["stats"][split] = {
            "rows": len(data[split]),
            "kept": ds["kept"],
            "dropped_too_long": ds["dropped_too_long"],
            "prompt_truncated": ds["prompt_truncated"],
        }
        log(
            f"[tokenize] {split}: kept={ds['kept']} dropped_too_long={ds['dropped_too_long']} "
            f"(of {len(data[split])}), prompt_truncated={ds['prompt_truncated']}"
        )
    torch.save(out, cache)
    save_json(P["processed"] / "tokenized_stats.json", out["stats"])
    return out


# ---------------------------------------------------------------------------
# Shared training helpers
# ---------------------------------------------------------------------------

def lr_at_step(step: int, total_steps: int, base_lr: float, warmup_steps: int, min_lr_ratio: float = 0.1) -> float:
    """Linear warmup followed by cosine decay to min_lr_ratio * base_lr."""
    if total_steps <= 0:
        return base_lr
    step = max(0, min(int(step), int(total_steps)))
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    min_lr = base_lr * float(min_lr_ratio)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


class OptimizerSpec:
    """AdamW + linear warmup + cosine decay, stepped once per optimizer step."""

    def __init__(self, params, lr: float, weight_decay: float, total_steps: int, warmup_frac: float, min_lr_ratio: float):
        self.params = [p for p in params if p.requires_grad]
        self.opt = torch.optim.AdamW(self.params, lr=lr, betas=(0.9, 0.95), weight_decay=weight_decay)
        self.base_lr = float(lr)
        self.total_steps = int(total_steps)
        self.warmup_steps = int(round(float(total_steps) * float(warmup_frac)))
        self.min_lr_ratio = float(min_lr_ratio)
        self.step_idx = 0

    def zero_grad(self) -> None:
        self.opt.zero_grad(set_to_none=True)

    def step(self, grad_clip: float = 1.0) -> float:
        lr = lr_at_step(self.step_idx, self.total_steps, self.base_lr, self.warmup_steps, self.min_lr_ratio)
        for group in self.opt.param_groups:
            group["lr"] = lr
        if grad_clip and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.params, float(grad_clip))
        self.opt.step()
        self.step_idx += 1
        return lr


def _batch_indices(n: int, batch_size: int, gen: torch.Generator | None = None) -> torch.Tensor:
    return torch.randint(0, n, (min(int(batch_size), n),), generator=gen)


def _save_history(artifacts: Path, name: str, history: list[dict[str, Any]]) -> None:
    save_json(artifacts / "logs" / f"{name}_history.json", history)


def _training_meta(model: torch.nn.Module, elapsed: float, steps: int, device: torch.device, cfg: dict[str, Any]) -> dict[str, Any]:
    return {
        "params_total": count_parameters(model),
        "params_trainable": count_parameters(model, trainable_only=True),
        "train_seconds": float(elapsed),
        "optimizer_steps": int(steps),
        "steps_per_second": float(steps / elapsed) if elapsed > 0 else 0.0,
        "seconds_per_step": float(elapsed / steps) if steps > 0 else 0.0,
        "peak_cuda_memory_mb": float(cuda_memory_mb(device)),
        "batch_size": int(get(cfg, "train.batch_size", 32)),
    }


def _val_batches(n: int, batch_size: int, max_batches: int):
    bs = max(1, int(batch_size))
    for b in range(min(int(max_batches), max(1, math.ceil(n / bs)))):
        start = b * bs
        end = min(n, start + bs)
        if start >= end:
            break
        yield start, end


def _device_tensors(ds: dict[str, Any], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    return ds["prompt_ids"].to(device), ds["target_ids"].to(device)


def _copy_ds_to_device(ds: dict[str, Any], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "prompt_ids": ds["prompt_ids"].to(device),
        "target_ids": ds["target_ids"].to(device),
    }


# ---------------------------------------------------------------------------
# VQ-VAE codec
# ---------------------------------------------------------------------------

@torch.no_grad()
def _validate_codec(model: VQVAE, val: dict[str, torch.Tensor], pad_id: int, batch_size: int, max_batches: int) -> dict[str, Any]:
    model.eval()
    loss_m = AverageMeter()
    acc_m = AverageMeter()
    recon_exact = 0
    n_examples = 0
    n = val["target_ids"].shape[0]
    for start, end in _val_batches(n, batch_size, max_batches):
        idx = val["target_ids"][start:end]
        logits, vq_loss, _ = model(idx, return_info=True)
        V = logits.shape[-1]
        ce_sum = F.cross_entropy(logits.reshape(-1, V).float(), idx.reshape(-1), ignore_index=int(pad_id), reduction="sum")
        valid = int((idx != int(pad_id)).sum().item())
        loss_m.update(float((ce_sum / max(1, valid)).item()) + float(vq_loss.item()), n=end - start)
        pred = logits.argmax(dim=-1)
        correct = ((pred == idx) & (idx != int(pad_id))).sum().item()
        acc_m.update(float(correct / max(1, valid)), n=end - start)
        exact = ((pred == idx) | (idx == int(pad_id))).all(dim=1)
        recon_exact += int(exact.sum().item())
        n_examples += end - start
    return {
        "val_loss": loss_m.avg,
        "val_token_acc": acc_m.avg,
        "val_exact_match": float(recon_exact / max(1, n_examples)),
        "val_examples": n_examples,
    }


def train_codec(cfg: dict[str, Any], device_name: str = "auto") -> dict[str, Any]:
    seed = int(get(cfg, "seed", 42))
    set_seed(seed)
    device = pick_device(device_name)
    torch.set_float32_matmul_precision("high")
    P = paths(cfg)
    artifacts = ensure_dir(P["artifacts"])
    ckpt_dir = ensure_dir(artifacts / "checkpoints")

    tok = load_project_tokenizer(cfg)
    ds = build_tokenized_datasets(cfg, tok)
    train_ds = _copy_ds_to_device(ds["train"], device)
    val_ds = _copy_ds_to_device(ds["val"], device)
    if train_ds["target_ids"].shape[0] == 0:
        raise RuntimeError("No usable training examples after length filtering; increase target_len or data")

    model = VQVAE(**codec_kwargs_from_cfg(cfg, tok.vocab_size)).to(device)
    steps = int(get(cfg, "train.codec_steps", 1000))
    batch_size = int(get(cfg, "train.batch_size", 32))
    lr = float(get(cfg, "train.codec_lr", get(cfg, "train.lr", 1e-3)))
    spec = OptimizerSpec(
        model.parameters(),
        lr=lr,
        weight_decay=float(get(cfg, "train.weight_decay", 0.01)),
        total_steps=steps,
        warmup_frac=float(get(cfg, "train.warmup_frac", 0.05)),
        min_lr_ratio=float(get(cfg, "train.min_lr_ratio", 0.1)),
    )
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    eval_every = int(get(cfg, "train.eval_every", 100))
    eval_batches = int(get(cfg, "train.eval_batches", 8))
    log_every = int(get(cfg, "train.log_every", 25))
    log(f"[codec] device={device} params={count_parameters(model):,} steps={steps} batch={batch_size} train_examples={train_ds['target_ids'].shape[0]}")

    history: list[dict[str, Any]] = []
    timer = Timer()
    running = AverageMeter()
    model.train()
    for step in range(1, steps + 1):
        idxs = _batch_indices(train_ds["target_ids"].shape[0], batch_size, gen).to(device)
        idx = train_ds["target_ids"][idxs]
        logits, vq_loss, info = model(idx, return_info=True)
        V = logits.shape[-1]
        ce = F.cross_entropy(logits.reshape(-1, V).float(), idx.reshape(-1), ignore_index=tok.pad_id)
        loss = ce + vq_loss
        spec.zero_grad()
        loss.backward()
        cur_lr = spec.step(grad_clip=float(get(cfg, "train.grad_clip", 1.0)))
        running.update(float(loss.item()))
        if step % log_every == 0 or step == 1 or step == steps:
            util = [float(u) for u in info["utilization"]]
            log(
                f"[codec] step {step:5d}/{steps} loss={running.avg:.4f} (ce={float(ce.item()):.4f} vq={float(vq_loss.item()):.4f}) "
                f"lr={cur_lr:.2e} util={sum(util)/len(util):.3f} keep={info['keep_levels']} elapsed={timer.elapsed:.1f}s"
            )
        rec: dict[str, Any] = {"step": step, "loss": float(loss.item()), "ce": float(ce.item()), "vq": float(vq_loss.item()), "lr": cur_lr}
        if step % eval_every == 0 or step == steps:
            v = _validate_codec(model, val_ds, tok.pad_id, batch_size, eval_batches)
            rec.update(v)
            history.append(rec)
            log(f"[codec] val @ {step}: loss={v['val_loss']:.4f} tok_acc={v['val_token_acc']:.3f} exact={v['val_exact_match']:.3f}")
            model.train()
        else:
            history.append(rec)

    elapsed = timer.elapsed
    model.eval()
    final_val = _validate_codec(model, val_ds, tok.pad_id, batch_size, max(eval_batches, 64))
    meta = _training_meta(model, elapsed, steps, device, cfg)
    meta.update(final_val)
    meta["train_examples"] = int(train_ds["target_ids"].shape[0])
    meta["val_examples"] = int(val_ds["target_ids"].shape[0])
    meta["tokenized_stats"] = ds["stats"]
    ckpt = ckpt_dir / "codec.pt"
    model.save(ckpt, extra={"training": meta})
    save_json(P["results"] / "metrics" / "codec_train.json", {"training": meta, "config": {k: v for k, v in cfg.items() if k != "_config_path"}})
    _save_history(artifacts, "codec", history)
    log(f"[codec] done in {elapsed:.1f}s -> {ckpt}")
    return {"model": model, "meta": meta, "checkpoint": str(ckpt)}


def load_codec(cfg: dict[str, Any], device: str | torch.device = "cpu") -> VQVAE:
    path = paths(cfg)["artifacts"] / "checkpoints" / "codec.pt"
    if not path.exists():
        raise FileNotFoundError(f"Codec checkpoint not found at {path}; run `train-codec` first")
    model = VQVAE.from_checkpoint(path, map_location="cpu")
    model.eval()
    return model.to(device)


def load_ncm(cfg: dict[str, Any], codec: VQVAE, device: str | torch.device = "cpu", name: str = "ncm") -> NCMTransformer:
    path = paths(cfg)["artifacts"] / "checkpoints" / f"{name}.pt"
    if not path.exists():
        raise FileNotFoundError(f"NCM checkpoint not found at {path}; run `train-ncm` first")
    model = NCMTransformer.from_checkpoint(path, codec, map_location="cpu")
    model.eval()
    return model.to(device)


# ---------------------------------------------------------------------------
# Pre-encoding target codes for NCM training
# ---------------------------------------------------------------------------

@torch.no_grad()
def encode_split_codes(codec: VQVAE, target_ids: torch.Tensor, batch_size: int = 128, device: torch.device | None = None) -> torch.Tensor:
    """Encode target token ids [N,L] into concatenated hierarchy codes [N,sum(levels)]."""
    codec.eval()
    out: list[torch.Tensor] = []
    bs = max(1, int(batch_size))
    for start in range(0, target_ids.shape[0], bs):
        batch = target_ids[start : start + bs]
        if device is not None:
            batch = batch.to(device)
        codes = codec.encode_indices(batch)
        out.append(codes.cpu())
    return torch.cat(out, dim=0) if out else torch.empty((0, codec.num_codes), dtype=torch.long)


# ---------------------------------------------------------------------------
# NCM generator
# ---------------------------------------------------------------------------

@torch.no_grad()
def _validate_ncm(model: NCMTransformer, val: dict[str, torch.Tensor], codes: torch.Tensor, cfg: dict[str, Any], batch_size: int, max_batches: int) -> dict[str, Any]:
    model.eval()
    loss_m = AverageMeter()
    acc_m = [AverageMeter() for _ in range(model.K)]
    n = codes.shape[0]
    corruption = float(get(cfg, "ncm.eval_corruption_mean", 0.0))
    alpha = float(get(cfg, "ncm.loss_alpha", 0.0))
    for start, end in _val_batches(n, batch_size, max_batches):
        out = model.training_loss(val["prompt_ids"][start:end], None, codes[start:end], corruption_mean=corruption, loss_alpha=alpha)
        loss_m.update(out["loss"].detach().item(), n=end - start)
        for k, a in enumerate(out["level_acc"]):
            acc_m[k].update(a, n=end - start)
    return {
        "val_loss": loss_m.avg,
        "val_level_acc": [m.avg for m in acc_m],
        "val_level_acc_mean": float(sum(m.avg for m in acc_m) / max(1, len(acc_m))),
        "val_examples": min(n, max_batches * batch_size),
    }


def train_ncm(cfg: dict[str, Any], device_name: str = "auto") -> dict[str, Any]:
    seed = int(get(cfg, "seed", 42)) + 1
    set_seed(seed)
    device = pick_device(device_name)
    torch.set_float32_matmul_precision("high")
    P = paths(cfg)
    artifacts = ensure_dir(P["artifacts"])
    ckpt_dir = ensure_dir(artifacts / "checkpoints")

    tok = load_project_tokenizer(cfg)
    ds = build_tokenized_datasets(cfg, tok)
    codec = load_codec(cfg, device)
    codec.eval()
    for p in codec.parameters():
        p.requires_grad_(False)

    train_targets = ds["train"]["target_ids"]
    val_targets = ds["val"]["target_ids"]
    if train_targets.shape[0] == 0:
        raise RuntimeError("No usable NCM training examples")
    codes = encode_split_codes(codec, train_targets, batch_size=int(get(cfg, "train.encode_batch_size", 128)), device=device)
    val_codes = encode_split_codes(codec, val_targets, batch_size=int(get(cfg, "train.encode_batch_size", 128)), device=device)
    codes = codes.to(device)
    val_codes = val_codes.to(device)

    model = NCMTransformer(codec, ncm_config_from_cfg(cfg, pad_id=tok.pad_id)).to(device)
    steps = int(get(cfg, "train.ncm_steps", get(cfg, "train.steps", 1000)))
    batch_size = int(get(cfg, "train.batch_size", 32))
    lr = float(get(cfg, "train.ncm_lr", get(cfg, "train.lr", 1e-3)))
    spec = OptimizerSpec(
        model.parameters(),
        lr=lr,
        weight_decay=float(get(cfg, "train.weight_decay", 0.01)),
        total_steps=steps,
        warmup_frac=float(get(cfg, "train.warmup_frac", 0.05)),
        min_lr_ratio=float(get(cfg, "train.min_lr_ratio", 0.1)),
    )
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    train_prompts = ds["train"]["prompt_ids"].to(device)
    val_prompts = ds["val"]["prompt_ids"].to(device)
    corruption_mean = float(get(cfg, "ncm.corruption_mean", 0.3))
    loss_alpha = float(get(cfg, "ncm.loss_alpha", 0.0))
    eval_every = int(get(cfg, "train.eval_every", 100))
    eval_batches = int(get(cfg, "train.eval_batches", 8))
    log_every = int(get(cfg, "train.log_every", 25))
    log(
        f"[ncm] device={device} params={count_parameters(model):,} steps={steps} batch={batch_size} "
        f"train_examples={train_prompts.shape[0]} levels={model.levels} "
        f"corruption_mean={corruption_mean} loss_alpha={loss_alpha}"
    )

    history: list[dict[str, Any]] = []
    timer = Timer()
    running = AverageMeter()
    model.train()
    for step in range(1, steps + 1):
        idxs = _batch_indices(train_prompts.shape[0], batch_size, gen)
        p = train_prompts[idxs]
        c = codes[idxs]
        out = model.training_loss(p, None, c, corruption_mean=corruption_mean, loss_alpha=loss_alpha)
        loss = out["loss"]
        spec.zero_grad()
        loss.backward()
        cur_lr = spec.step(grad_clip=float(get(cfg, "train.grad_clip", 1.0)))
        running.update(float(loss.item()))
        if step % log_every == 0 or step == 1 or step == steps:
            acc_mean = sum(out["level_acc"]) / len(out["level_acc"])
            log(
                f"[ncm] step {step:5d}/{steps} loss={running.avg:.4f} acc={acc_mean:.3f} lr={cur_lr:.2e} "
                f"level_losses={[round(x, 3) for x in out['level_losses']]} elapsed={timer.elapsed:.1f}s"
            )
        rec: dict[str, Any] = {
            "step": step,
            "loss": float(loss.item()),
            "lr": cur_lr,
            "level_losses": out["level_losses"],
            "level_acc": out["level_acc"],
        }
        if step % eval_every == 0 or step == steps:
            v = _validate_ncm(
                model,
                {"prompt_ids": val_prompts, "target_ids": val_targets},
                val_codes,
                cfg,
                batch_size,
                eval_batches,
            )
            rec.update(v)
            history.append(rec)
            log(f"[ncm] val @ {step}: loss={v['val_loss']:.4f} mean_level_acc={v['val_level_acc_mean']:.3f}")
            model.train()
        else:
            history.append(rec)

    elapsed = timer.elapsed
    final_val = _validate_ncm(
        model,
        {"prompt_ids": val_prompts, "target_ids": val_targets},
        val_codes,
        cfg,
        batch_size,
        max(eval_batches, 64),
    )
    meta = _training_meta(model, elapsed, steps, device, cfg)
    meta.update(final_val)
    meta["train_examples"] = int(train_prompts.shape[0])
    meta["val_examples"] = int(val_prompts.shape[0])
    meta["levels"] = model.levels
    meta["corruption_mean"] = corruption_mean
    meta["loss_alpha"] = loss_alpha
    ckpt = ckpt_dir / "ncm.pt"
    model.save(ckpt, extra={"training": meta})
    save_json(P["results"] / "metrics" / "ncm_train.json", {"training": meta, "config": {k: v for k, v in cfg.items() if k != "_config_path"}})
    _save_history(artifacts, "ncm", history)
    log(f"[ncm] done in {elapsed:.1f}s -> {ckpt}")
    return {"model": model, "meta": meta, "checkpoint": str(ckpt)}


# ---------------------------------------------------------------------------
# Autoregressive baseline
# ---------------------------------------------------------------------------

@torch.no_grad()
def _validate_ar(model: ARTransformer, val: dict[str, torch.Tensor], pad_id: int, batch_size: int, max_batches: int) -> dict[str, Any]:
    model.eval()
    loss_m = AverageMeter()
    acc_m = AverageMeter()
    n = val["target_ids"].shape[0]
    for start, end in _val_batches(n, batch_size, max_batches):
        out = model.loss(val["prompt_ids"][start:end], val["target_ids"][start:end], pad_id)
        loss_m.update(float(out["loss"].item()), n=end - start)
        acc_m.update(out["token_acc"], n=end - start)
    return {"val_loss": loss_m.avg, "val_token_acc": acc_m.avg, "val_examples": min(n, max_batches * batch_size)}


def train_ar(cfg: dict[str, Any], device_name: str = "auto") -> dict[str, Any]:
    seed = int(get(cfg, "seed", 42)) + 2
    set_seed(seed)
    device = pick_device(device_name)
    torch.set_float32_matmul_precision("high")
    P = paths(cfg)
    artifacts = ensure_dir(P["artifacts"])
    ckpt_dir = ensure_dir(artifacts / "checkpoints")

    tok = load_project_tokenizer(cfg)
    ds = build_tokenized_datasets(cfg, tok)
    train_ds = _copy_ds_to_device(ds["train"], device)
    val_ds = _copy_ds_to_device(ds["val"], device)
    if train_ds["target_ids"].shape[0] == 0:
        raise RuntimeError("No usable AR training examples")

    model = build_ar(cfg, tok.vocab_size).to(device)
    steps = int(get(cfg, "train.ar_steps", get(cfg, "train.steps", 1000)))
    batch_size = int(get(cfg, "train.batch_size", 32))
    lr = float(get(cfg, "train.ar_lr", get(cfg, "train.lr", 1e-3)))
    spec = OptimizerSpec(
        model.parameters(),
        lr=lr,
        weight_decay=float(get(cfg, "train.weight_decay", 0.01)),
        total_steps=steps,
        warmup_frac=float(get(cfg, "train.warmup_frac", 0.05)),
        min_lr_ratio=float(get(cfg, "train.min_lr_ratio", 0.1)),
    )
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    eval_every = int(get(cfg, "train.eval_every", 100))
    eval_batches = int(get(cfg, "train.eval_batches", 8))
    log_every = int(get(cfg, "train.log_every", 25))
    log(f"[ar] device={device} params={count_parameters(model):,} steps={steps} batch={batch_size} train_examples={train_ds['target_ids'].shape[0]}")

    history: list[dict[str, Any]] = []
    timer = Timer()
    running = AverageMeter()
    running_acc = AverageMeter()
    model.train()
    for step in range(1, steps + 1):
        idxs = _batch_indices(train_ds["target_ids"].shape[0], batch_size, gen).to(device)
        out = model.loss(train_ds["prompt_ids"][idxs], train_ds["target_ids"][idxs], tok.pad_id)
        loss = out["loss"]
        spec.zero_grad()
        loss.backward()
        cur_lr = spec.step(grad_clip=float(get(cfg, "train.grad_clip", 1.0)))
        running.update(float(loss.item()))
        running_acc.update(out["token_acc"])
        if step % log_every == 0 or step == 1 or step == steps:
            log(
                f"[ar] step {step:5d}/{steps} loss={running.avg:.4f} tok_acc={running_acc.avg:.3f} lr={cur_lr:.2e} elapsed={timer.elapsed:.1f}s"
            )
        rec: dict[str, Any] = {"step": step, "loss": float(loss.item()), "lr": cur_lr, "token_acc": out["token_acc"]}
        if step % eval_every == 0 or step == steps:
            v = _validate_ar(model, val_ds, tok.pad_id, batch_size, eval_batches)
            rec.update(v)
            history.append(rec)
            log(f"[ar] val @ {step}: loss={v['val_loss']:.4f} tok_acc={v['val_token_acc']:.3f}")
            model.train()
        else:
            history.append(rec)

    elapsed = timer.elapsed
    final_val = _validate_ar(model, val_ds, tok.pad_id, batch_size, max(eval_batches, 64))
    meta = _training_meta(model, elapsed, steps, device, cfg)
    meta.update(final_val)
    meta["train_examples"] = int(train_ds["target_ids"].shape[0])
    meta["val_examples"] = int(val_ds["target_ids"].shape[0])
    ckpt = ckpt_dir / "ar.pt"
    model.save(ckpt, extra={"training": meta})
    save_json(P["results"] / "metrics" / "ar_train.json", {"training": meta, "config": {k: v for k, v in cfg.items() if k != "_config_path"}})
    _save_history(artifacts, "ar", history)
    log(f"[ar] done in {elapsed:.1f}s -> {ckpt}")
    return {"model": model, "meta": meta, "checkpoint": str(ckpt)}


# ---------------------------------------------------------------------------
# Distilled masked diffusion: MDLM teacher stage + progressive distillation
# ---------------------------------------------------------------------------

@torch.no_grad()
def _validate_diffusion(model: MaskedDiffusionLM, val: dict[str, torch.Tensor], batch_size: int, max_batches: int) -> dict[str, Any]:
    model.eval()
    loss_m = AverageMeter()
    acc_m = AverageMeter()
    len_loss_m = AverageMeter()
    len_acc_m = AverageMeter()
    n = val["target_ids"].shape[0]
    for start, end in _val_batches(n, batch_size, max_batches):
        out = model.mdlm_loss(val["prompt_ids"][start:end], val["target_ids"][start:end])
        loss_m.update(float(out["loss"].item()), n=end - start)
        acc_m.update(out["mask_acc"], n=end - start)
        if getattr(model, "use_length_head", False):
            lout = model.length_loss(val["prompt_ids"][start:end], val["target_ids"][start:end])
            len_loss_m.update(float(lout["loss"].item()), n=end - start)
            len_acc_m.update(lout["length_acc"], n=end - start)
    metrics: dict[str, Any] = {
        "val_mdlm_loss": loss_m.avg,
        "val_mask_acc": acc_m.avg,
        "val_examples": min(n, max_batches * batch_size),
    }
    if getattr(model, "use_length_head", False):
        metrics["val_length_loss"] = len_loss_m.avg
        metrics["val_length_acc"] = len_acc_m.avg
    return metrics


def train_diffusion(cfg: dict[str, Any], device_name: str = "auto") -> dict[str, Any]:
    seed = int(get(cfg, "seed", 42)) + 3
    set_seed(seed)
    device = pick_device(device_name)
    torch.set_float32_matmul_precision("high")
    P = paths(cfg)
    artifacts = ensure_dir(P["artifacts"])
    ckpt_dir = ensure_dir(artifacts / "checkpoints")

    tok = load_project_tokenizer(cfg)
    ds = build_tokenized_datasets(cfg, tok)
    train_ds = _copy_ds_to_device(ds["train"], device)
    val_ds = _copy_ds_to_device(ds["val"], device)
    if train_ds["target_ids"].shape[0] == 0:
        raise RuntimeError("No usable diffusion training examples")

    total_steps = int(get(cfg, "train.diffusion_steps", get(cfg, "train.steps", 1000)))
    teacher_frac = float(get(cfg, "diffusion.teacher_fraction", 0.6))
    teacher_steps = max(1, int(round(total_steps * teacher_frac)))
    student_steps = max(1, total_steps - teacher_steps)
    batch_size = int(get(cfg, "train.batch_size", 32))
    lr = float(get(cfg, "train.diffusion_lr", get(cfg, "train.lr", 1e-3)))
    weight_decay = float(get(cfg, "train.weight_decay", 0.01))
    warmup_frac = float(get(cfg, "train.warmup_frac", 0.05))
    min_lr_ratio = float(get(cfg, "train.min_lr_ratio", 0.1))
    grad_clip = float(get(cfg, "train.grad_clip", 1.0))
    eval_every = int(get(cfg, "train.eval_every", 100))
    eval_batches = int(get(cfg, "train.eval_batches", 8))
    log_every = int(get(cfg, "train.log_every", 25))
    distill_step_choices = [int(x) for x in get(cfg, "diffusion.distill_steps", [1, 2, 4, 8])]
    if not distill_step_choices or min(distill_step_choices) < 1:
        distill_step_choices = [1]
    length_weight = float(get(cfg, "diffusion.length_loss_weight", 1.0))
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    # ---- Stage 1: MDLM teacher -------------------------------------------
    teacher = build_diffusion(cfg, tok.vocab_size, tok.pad_id, tok.mask_id).to(device)
    log(f"[diffusion] teacher device={device} params={count_parameters(teacher):,} steps={teacher_steps}/{total_steps} batch={batch_size}")
    t_spec = OptimizerSpec(teacher.parameters(), lr=lr, weight_decay=weight_decay, total_steps=teacher_steps, warmup_frac=warmup_frac, min_lr_ratio=min_lr_ratio)
    history: list[dict[str, Any]] = []
    timer = Timer()
    teacher_time = 0.0
    running = AverageMeter()
    running_acc = AverageMeter()
    running_len = AverageMeter()
    running_len_acc = AverageMeter()
    teacher.train()
    for step in range(1, teacher_steps + 1):
        idxs = _batch_indices(train_ds["target_ids"].shape[0], batch_size, gen).to(device)
        p_batch = train_ds["prompt_ids"][idxs]
        t_batch = train_ds["target_ids"][idxs]
        out = teacher.mdlm_loss(p_batch, t_batch)
        loss = out["loss"]
        rec: dict[str, Any] = {
            "step": step,
            "stage": "teacher",
            "total_step": step,
            "mdlm_loss": float(out["loss"].item()),
            "mask_acc": out["mask_acc"],
            "mean_mask": out["mean_mask"],
        }
        if getattr(teacher, "use_length_head", False):
            lout = teacher.length_loss(p_batch, t_batch)
            loss = loss + length_weight * lout["loss"]
            running_len.update(float(lout["loss"].item()))
            running_len_acc.update(lout["length_acc"])
            rec["length_loss"] = float(lout["loss"].item())
            rec["length_acc"] = lout["length_acc"]
        t_spec.zero_grad()
        loss.backward()
        cur_lr = t_spec.step(grad_clip=grad_clip)
        running.update(float(loss.item()))
        running_acc.update(out["mask_acc"])
        rec["loss"] = float(loss.item())
        rec["lr"] = cur_lr
        if step % log_every == 0 or step == 1 or step == teacher_steps:
            len_msg = (
                f" len_loss={running_len.avg:.4f} len_acc={running_len_acc.avg:.3f}"
                if getattr(teacher, "use_length_head", False)
                else ""
            )
            log(
                f"[diffusion:teacher] step {step:5d}/{teacher_steps} loss={running.avg:.4f} mask_acc={running_acc.avg:.3f}"
                f"{len_msg} mask_frac={out['mean_mask']:.3f} lr={cur_lr:.2e} elapsed={timer.elapsed:.1f}s"
            )
        if step % eval_every == 0 or step == teacher_steps:
            v = _validate_diffusion(teacher, val_ds, batch_size, eval_batches)
            rec.update(v)
            len_msg = f" len_acc={v['val_length_acc']:.3f}" if "val_length_acc" in v else ""
            log(f"[diffusion:teacher] val @ {step}: mdlm_loss={v['val_mdlm_loss']:.4f} mask_acc={v['val_mask_acc']:.3f}{len_msg}")
            teacher.train()
        history.append(rec)
    teacher_time = timer.elapsed
    teacher.eval()
    teacher_final_val = _validate_diffusion(teacher, val_ds, batch_size, max(eval_batches, 64))
    teacher_meta = _training_meta(teacher, teacher_time, teacher_steps, device, cfg)
    teacher_meta.update(teacher_final_val)
    teacher_meta["stage"] = "mdlm_teacher"
    teacher_meta["train_examples"] = int(train_ds["target_ids"].shape[0])
    teacher_path = ckpt_dir / "diffusion_teacher.pt"
    teacher.save(teacher_path, extra={"training": teacher_meta})
    save_json(
        P["results"] / "metrics" / "diffusion_teacher_train.json",
        {"training": teacher_meta, "config": {k: v for k, v in cfg.items() if k != "_config_path"}},
    )
    log(f"[diffusion:teacher] done in {teacher_time:.1f}s -> {teacher_path}")

    # ---- Stage 2: progressive distillation ---------------------
    student = clone_teacher_to_student(teacher).to(device)
    log(f"[diffusion] student (distillation) steps={student_steps}/{total_steps} params={count_parameters(student):,}")
    if getattr(student, "use_length_head", False):
        # The prompt-only length head is already trained with the teacher and
        # is not part of the denoising distillation objective; keep it frozen.
        for p in student.length_head.parameters():
            p.requires_grad_(False)
    s_spec = OptimizerSpec(
        [p for p in student.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=weight_decay,
        total_steps=student_steps,
        warmup_frac=warmup_frac,
        min_lr_ratio=min_lr_ratio,
    )
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    running = AverageMeter()
    running_agree = AverageMeter()
    teacher.zero_grad(set_to_none=True)
    for step in range(1, student_steps + 1):
        idxs = _batch_indices(train_ds["target_ids"].shape[0], batch_size, gen).to(device)
        p = train_ds["prompt_ids"][idxs]
        t = train_ds["target_ids"][idxs]
        k_steps = distill_step_choices[(step - 1) % len(distill_step_choices)]
        out = student.distill_loss(teacher, p, t, steps=k_steps)
        loss = out["loss"]
        s_spec.zero_grad()
        loss.backward()
        cur_lr = s_spec.step(grad_clip=grad_clip)
        running.update(float(loss.item()))
        running_agree.update(out["agree_with_teacher"])
        total_step = teacher_steps + step
        if step % log_every == 0 or step == 1 or step == student_steps:
            log(
                f"[diffusion:student] step {step:5d}/{student_steps} (total {total_step}) loss={running.avg:.4f} "
                f"agree={running_agree.avg:.3f} k={k_steps} rem_mask={out['remaining_mask_frac']:.3f} "
                f"lr={cur_lr:.2e} elapsed={timer.elapsed:.1f}s"
            )
        rec = {
            "step": step,
            "stage": "student",
            "total_step": total_step,
            "loss": float(loss.item()),
            "lr": cur_lr,
            "agree_with_teacher": out["agree_with_teacher"],
            "remaining_mask_frac": out["remaining_mask_frac"],
            "distill_steps": k_steps,
        }
        if step % eval_every == 0 or step == student_steps:
            v = _validate_diffusion(student, val_ds, batch_size, eval_batches)
            rec.update(v)
            log(f"[diffusion:student] val @ {step}: mdlm_loss={v['val_mdlm_loss']:.4f} mask_acc={v['val_mask_acc']:.3f}")
            student.train()
        history.append(rec)

    # timer.elapsed includes both the teacher and student stages.
    total_time = timer.elapsed
    student.eval()
    student_final_val = _validate_diffusion(student, val_ds, batch_size, max(eval_batches, 64))
    student_meta = _training_meta(student, total_time, total_steps, device, cfg)
    student_meta.update(student_final_val)
    student_meta.update(
        {
            "stage": "distill_student",
            "teacher_fraction": teacher_frac,
            "teacher_steps": teacher_steps,
            "student_steps": student_steps,
            "teacher_train_seconds": teacher_time,
            "student_train_seconds": max(0.0, total_time - teacher_time),
            "teacher_val_mdlm_loss": teacher_final_val["val_mdlm_loss"],
            "teacher_val_mask_acc": teacher_final_val["val_mask_acc"],
            "distill_steps": distill_step_choices,
            "train_examples": int(train_ds["target_ids"].shape[0]),
            "val_examples": int(val_ds["target_ids"].shape[0]),
        }
    )
    ckpt = ckpt_dir / "diffusion.pt"
    student.save(ckpt, extra={"training": student_meta, "teacher_checkpoint": str(teacher_path)})
    save_json(
        P["results"] / "metrics" / "diffusion_train.json",
        {"training": student_meta, "config": {k: v for k, v in cfg.items() if k != "_config_path"}},
    )
    _save_history(artifacts, "diffusion", history)
    log(f"[diffusion] done teacher={teacher_steps} + student={student_steps} steps in {total_time:.1f}s -> {ckpt}")
    return {"model": student, "teacher": teacher, "meta": student_meta, "teacher_meta": teacher_meta, "checkpoint": str(ckpt)}


def load_generator(cfg: dict[str, Any], kind: str, device: str | torch.device = "cpu", codec: VQVAE | None = None):
    """Load a generator checkpoint by kind: ncm, ar, diffusion, diffusion_teacher."""
    ckpt_dir = paths(cfg)["artifacts"] / "checkpoints"
    if kind == "ncm":
        if codec is None:
            codec = load_codec(cfg, device)
        return load_ncm(cfg, codec, device=device)
    if kind == "ar":
        path = ckpt_dir / "ar.pt"
    elif kind == "diffusion":
        path = ckpt_dir / "diffusion.pt"
    elif kind in ("diffusion_teacher", "teacher"):
        path = ckpt_dir / "diffusion_teacher.pt"
    else:
        raise ValueError(f"Unknown generator kind: {kind}")
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {path}")
    model, _, _ = load_model_checkpoint(path, map_location="cpu")
    model.eval()
    return model.to(device)
