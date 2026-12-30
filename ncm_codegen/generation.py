"""Generation wrappers and timing for NCM, AR, and diffusion models."""
from __future__ import annotations

import statistics
import time
from typing import Any, Sequence

import torch

from .config import get
from .ncm import NCMTransformer
from .baselines import ARTransformer, MaskedDiffusionLM
from .tokenizer import CodeTokenizer


def prompt_tensor(tok: CodeTokenizer, prompts: Sequence[str], prompt_len: int, device: torch.device) -> torch.Tensor:
    rows = [tok.encode_fixed(p, prompt_len, pad_id=tok.pad_id, add_eos=False) for p in prompts]
    return torch.tensor(rows, dtype=torch.long, device=device)


def cut_at_eos(ids: Sequence[int], eos_id: int) -> list[int]:
    out: list[int] = []
    for t in ids:
        t = int(t)
        if t == eos_id:
            break
        out.append(t)
    return out


def decode_target_tokens(tok: CodeTokenizer, tokens: Sequence[int]) -> str:
    """Decode generated target tokens, stopping at EOS and skipping specials."""
    ids = cut_at_eos(tokens, tok.eos_id)
    return tok.decode(ids, skip_special=True)


def _sync(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _model_device(model: torch.nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _target_len(cfg: dict[str, Any]) -> int:
    return int(get(cfg, "data.target_len", 192))


def kind_steps(kind: str, model: torch.nn.Module, cfg: dict[str, Any], steps: int | None = None) -> int:
    if kind == "ncm":
        return int(model.K)  # type: ignore[attr-defined]
    if kind == "ar":
        return int(steps) if steps is not None else _target_len(cfg)
    return int(steps) if steps is not None else int(get(cfg, "evaluation.diffusion_steps", 8))


def generate_batch_codes(
    cfg: dict[str, Any],
    kind: str,
    model: torch.nn.Module,
    tok: CodeTokenizer,
    prompt_ids: torch.Tensor,
    steps: int | None = None,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
) -> dict[str, Any]:
    """Generate one batch of target code strings; returns codes, per-sample NFE, and wall time."""
    device = _model_device(model)
    prompt_ids = prompt_ids.to(device)
    B = prompt_ids.shape[0]
    _sync(device)
    t0 = time.perf_counter()
    if kind == "ncm":
        assert isinstance(model, NCMTransformer)
        out = model.generate(prompt_ids, temperature=temperature, top_k=top_k, top_p=top_p)
        codec = model.codec[0]
        token_ids = codec.decode_codes(out["codes_concat"]).argmax(dim=-1)  # [B,L]
        nfe_list = [int(out["nfe"])] * B
    elif kind == "ar":
        assert isinstance(model, ARTransformer)
        L = _target_len(cfg)
        out = model.generate(
            prompt_ids,
            max_new_tokens=L,
            pad_id=tok.pad_id,
            eos_id=tok.eos_id,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )
        token_ids = out["tokens"]
        nfe_list = []
        for row in token_ids.tolist():
            eos_pos = [i for i, t in enumerate(row) if t == tok.eos_id]
            nfe_list.append(int(eos_pos[0] + 1) if eos_pos else int(len(row)))
    elif kind in ("diffusion", "diffusion_teacher", "teacher"):
        assert isinstance(model, MaskedDiffusionLM)
        st = int(steps) if steps is not None else int(get(cfg, "evaluation.diffusion_steps", 8))
        L = _target_len(cfg)
        out = model.generate(
            prompt_ids,
            steps=st,
            target_len=L,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )
        token_ids = out["tokens"]
        nfe_list = [int(st)] * B
    else:
        raise ValueError(f"Unknown generator kind: {kind}")
    _sync(device)
    dt = time.perf_counter() - t0
    tokens_cpu = token_ids.detach().cpu().tolist()
    codes = [decode_target_tokens(tok, row) for row in tokens_cpu]
    return {
        "codes": codes,
        "token_ids": tokens_cpu,
        "nfe": nfe_list,
        "batch_seconds": float(dt),
    }


def generate_for_prompts(
    cfg: dict[str, Any],
    kind: str,
    model: torch.nn.Module,
    tok: CodeTokenizer,
    prompts: Sequence[str],
    steps: int | None = None,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    batch_size: int | None = None,
    seed: int | None = None,
) -> list[dict[str, Any]]:
    """Generate one completion per prompt, batching, and return per-example records."""
    device = _model_device(model)
    prompt_len = int(get(cfg, "data.prompt_len", 128))
    bs = int(batch_size if batch_size is not None else get(cfg, "evaluation.batch_size", 8))
    bs = max(1, bs)
    results: list[dict[str, Any]] = []
    for start in range(0, len(prompts), bs):
        batch_prompts = prompts[start : start + bs]
        if seed is not None:
            torch.manual_seed(int(seed) + start)
        p_ids = prompt_tensor(tok, batch_prompts, prompt_len, device)
        out = generate_batch_codes(
            cfg, kind, model, tok, p_ids, steps=steps, temperature=temperature, top_k=top_k, top_p=top_p
        )
        b = len(batch_prompts)
        per_example_seconds = out["batch_seconds"] / max(1, b)
        for j in range(b):
            results.append(
                {
                    "prompt": batch_prompts[j],
                    "code": out["codes"][j],
                    "token_ids": out["token_ids"][j],
                    "nfe": int(out["nfe"][j]),
                    "seconds": float(per_example_seconds),
                    "batch_seconds": float(out["batch_seconds"]),
                    "batch_size": b,
                }
            )
    return results


def measure_single_example_latency(
    cfg: dict[str, Any],
    kind: str,
    model: torch.nn.Module,
    tok: CodeTokenizer,
    prompts: Sequence[str],
    steps: int | None = None,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    n_examples: int = 8,
    warmup: int = 1,
) -> dict[str, Any]:
    """Measure batch-size-1 end-to-end latency (mean/median) on a few prompts."""
    device = _model_device(model)
    prompt_len = int(get(cfg, "data.prompt_len", 128))
    subset = list(prompts[: max(0, int(n_examples))])
    if not subset:
        return {"n": 0, "mean_seconds": 0.0, "median_seconds": 0.0, "min_seconds": 0.0, "max_seconds": 0.0}
    p0 = prompt_tensor(tok, subset[:1], prompt_len, device)
    for _ in range(max(0, int(warmup))):
        generate_batch_codes(cfg, kind, model, tok, p0, steps=steps, temperature=0.0)
    timings: list[float] = []
    for prompt in subset:
        p_ids = prompt_tensor(tok, [prompt], prompt_len, device)
        out = generate_batch_codes(cfg, kind, model, tok, p_ids, steps=steps, temperature=0.0)
        timings.append(float(out["batch_seconds"]))
    return {
        "n": len(timings),
        "mean_seconds": float(statistics.mean(timings)),
        "median_seconds": float(statistics.median(timings)),
        "min_seconds": float(min(timings)),
        "max_seconds": float(max(timings)),
    }
