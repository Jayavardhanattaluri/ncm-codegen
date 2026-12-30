"""Stage 2 overfit gate: can AR and fixed masked diffusion memorize 50 functions?

The review/rebuild plan asks for an overfit check before scaling data:
train AR and the (padding-fixed) distilled masked-diffusion baseline on the
same 50 training functions and require each to reproduce at least 90% of them.
This module is intentionally isolated from the main pilot pipeline: its config
points checkpoints/results at separate ``artifacts/overfit50`` and
``results/overfit50`` directories, reusing the existing tokenizer and processed
data read-only.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import torch

from .baselines import build_ar, build_diffusion, clone_teacher_to_student
from .config import PROJECT_ROOT, get, paths
from .data import load_processed
from .evaluate import is_syntax_valid
from .generation import generate_for_prompts
from .tokenizer import CodeTokenizer
from .training import (
    OptimizerSpec,
    _batch_indices,
    _copy_ds_to_device,
    _save_history,
    _tokenize_split,
    _training_meta,
    _validate_ar,
    _validate_diffusion,
    load_project_tokenizer,
)
from .utils import (
    AverageMeter,
    Timer,
    count_parameters,
    ensure_dir,
    log,
    pick_device,
    save_json,
    set_seed,
    write_jsonl,
)

GATE_MODELS = ("ar", "diffusion")
SWEEP_MODELS = ("diffusion", "diffusion_teacher")


def _through_first_eos(ids: Sequence[int], eos_id: int) -> list[int]:
    """Return generated/target ids up to and including the first EOS."""
    out: list[int] = []
    for t in ids:
        out.append(int(t))
        if int(t) == int(eos_id):
            break
    return out


def select_overfit_rows(
    cfg: dict[str, Any],
    tok: CodeTokenizer,
    n: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deterministically pick the first ``n`` usable processed-train functions.

    A row is eligible when both its prompt and its code+EOS fit the configured
    prompt/target lengths, so the overfit check has no truncation confound.
    """
    n = int(n if n is not None else get(cfg, "overfit.n_functions", 50))
    prompt_len = int(get(cfg, "data.prompt_len", 128))
    target_len = int(get(cfg, "data.target_len", 192))
    all_rows = load_processed(cfg)["train"]
    selected: list[dict[str, Any]] = []
    skipped_target = 0
    skipped_prompt = 0
    for row in all_rows:
        t_ids = tok.encode(row["code"])
        if len(t_ids) + 1 > target_len:  # leave room for EOS
            skipped_target += 1
            continue
        p_ids = tok.encode(row["prompt"])
        if len(p_ids) > prompt_len:
            skipped_prompt += 1
            continue
        selected.append(row)
        if len(selected) >= n:
            break
    if len(selected) < n:
        raise RuntimeError(f"Only found {len(selected)} usable train rows for overfit; need {n}")
    stats = {
        "available_rows": len(all_rows),
        "requested": n,
        "selected": len(selected),
        "skipped_target_too_long": skipped_target,
        "skipped_prompt_too_long": skipped_prompt,
        "selected_ids": [r.get("id") for r in selected],
        "selection_policy": "first N processed-train rows whose prompt fits prompt_len and code+EOS fits target_len",
    }
    return selected, stats


def build_overfit_dataset(
    cfg: dict[str, Any],
    tok: CodeTokenizer,
    rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    prompt_len = int(get(cfg, "data.prompt_len", 128))
    target_len = int(get(cfg, "data.target_len", 192))
    ds = _tokenize_split(list(rows), tok, prompt_len, target_len)
    if ds["kept"] != len(rows):
        raise RuntimeError(f"Overfit tokenization kept {ds['kept']} of {len(rows)} rows")
    return {
        "prompt_ids": ds["prompt_ids"],
        "target_ids": ds["target_ids"],
        "prompt_len": prompt_len,
        "target_len": target_len,
    }


def reproduction_metrics(
    rows: Sequence[dict[str, Any]],
    gens: Sequence[dict[str, Any]],
    target_ids: torch.Tensor,
    eos_id: int,
    threshold: float = 0.9,
) -> dict[str, Any]:
    """Measure exact reproduction of the training targets.

    ``exact_code_match`` compares generated code (decoded up to the first EOS)
    with the stored training code.  ``token_exact_match`` additionally requires
    the generated token sequence through the first EOS to equal the target
    token sequence + EOS exactly.  The gate passes when both rates reach
    ``threshold``.
    """
    n = len(rows)
    if n == 0:
        raise ValueError("no overfit examples to score")
    code_hits = 0
    token_hits = 0
    syntax_hits = 0
    records: list[dict[str, Any]] = []
    for i, (row, gen) in enumerate(zip(rows, gens)):
        code = str(gen.get("code", ""))
        code_ok = code == row["code"]
        gen_ids = _through_first_eos(gen.get("token_ids", []), eos_id)
        tgt_ids = _through_first_eos(target_ids[i].tolist(), eos_id)
        token_ok = gen_ids == tgt_ids
        syntax_ok = is_syntax_valid(code)
        code_hits += int(code_ok)
        token_hits += int(token_ok)
        syntax_hits += int(syntax_ok)
        records.append(
            {
                "id": row.get("id", f"overfit/{i}"),
                "exact_code_match": bool(code_ok),
                "token_exact_match": bool(token_ok),
                "strict_syntax_valid": bool(syntax_ok),
                "nfe": int(gen.get("nfe", 0)),
                "seconds": float(gen.get("seconds", 0.0)),
                "target_code": row["code"],
                "generated_code": code,
            }
        )
    code_rate = code_hits / n
    token_rate = token_hits / n
    return {
        "examples": n,
        "exact_code_match": code_hits,
        "exact_code_match_rate": code_rate,
        "token_exact_match": token_hits,
        "token_exact_match_rate": token_rate,
        "strict_syntax_valid": syntax_hits,
        "strict_syntax_valid_rate": syntax_hits / n,
        "threshold": float(threshold),
        "passed": bool(code_rate >= threshold and token_rate >= threshold),
        "records": records,
    }


def _gens_stats(gens: Sequence[dict[str, Any]]) -> dict[str, float]:
    n = max(1, len(gens))
    return {
        "mean_nfe": float(sum(float(g.get("nfe", 0)) for g in gens) / n),
        "mean_seconds_per_answer": float(sum(float(g.get("seconds", 0.0)) for g in gens) / n),
    }


def evaluate_overfit_model(
    cfg: dict[str, Any],
    tok: CodeTokenizer,
    kind: str,
    model: torch.nn.Module,
    rows: Sequence[dict[str, Any]],
    ds: dict[str, Any],
    steps: int | None = None,
    out_dir: Path | None = None,
    filename: str | None = None,
) -> dict[str, Any]:
    """Greedy/deterministic generation on the overfit prompts and exact-match stats."""
    device = next(model.parameters()).device
    prompts = [r["prompt"] for r in rows]
    batch_size = int(get(cfg, "evaluation.batch_size", 8))
    if kind == "ar":
        use_steps = None
    else:
        use_steps = int(steps if steps is not None else get(cfg, "evaluation.diffusion_steps", 8))
    gens = generate_for_prompts(
        cfg,
        kind,
        model,
        tok,
        prompts,
        steps=use_steps,
        temperature=0.0,
        top_k=0,
        top_p=1.0,
        batch_size=batch_size,
    )
    threshold = float(get(cfg, "overfit.threshold", 0.9))
    stats = reproduction_metrics(rows, gens, ds["target_ids"], tok.eos_id, threshold=threshold)
    records = stats.pop("records")
    stats.update({"model": kind, "sampling_steps": use_steps if use_steps is not None else "until_eos_or_target_len"})
    stats.update(_gens_stats(gens))
    if out_dir is not None:
        name = filename or f"{kind}.jsonl"
        write_jsonl(out_dir / name, records)
    model.train(False)
    return stats


def train_ar_overfit(
    cfg: dict[str, Any],
    tok: CodeTokenizer,
    ds: dict[str, Any],
    device_name: str = "auto",
) -> dict[str, Any]:
    """Train the matched AR baseline on only the overfit split."""
    seed = int(get(cfg, "seed", 42)) + 2
    set_seed(seed)
    device = pick_device(device_name)
    torch.set_float32_matmul_precision("high")
    P = paths(cfg)
    artifacts = ensure_dir(P["artifacts"])
    ckpt_dir = ensure_dir(artifacts / "checkpoints")
    results_dir = ensure_dir(P["results"])
    metrics_dir = ensure_dir(results_dir / "metrics")

    train_ds = _copy_ds_to_device({"prompt_ids": ds["prompt_ids"], "target_ids": ds["target_ids"]}, device)
    val_ds = train_ds  # overfit set doubles as its own validation set
    model = build_ar(cfg, tok.vocab_size).to(device)
    steps = int(get(cfg, "overfit.ar_steps", get(cfg, "train.ar_steps", 1500)))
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
    log(
        f"[overfit:ar] device={device} params={count_parameters(model):,} steps={steps} "
        f"batch={batch_size} examples={train_ds['target_ids'].shape[0]}"
    )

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
                f"[overfit:ar] step {step:5d}/{steps} loss={running.avg:.4f} "
                f"tok_acc={running_acc.avg:.3f} lr={cur_lr:.2e} elapsed={timer.elapsed:.1f}s"
            )
        rec: dict[str, Any] = {"step": step, "loss": float(loss.item()), "lr": cur_lr, "token_acc": out["token_acc"]}
        if step % eval_every == 0 or step == steps:
            v = _validate_ar(model, val_ds, tok.pad_id, batch_size, eval_batches)
            rec.update(v)
            log(f"[overfit:ar] fit @ {step}: loss={v['val_loss']:.4f} tok_acc={v['val_token_acc']:.3f}")
            model.train()
        history.append(rec)

    elapsed = timer.elapsed
    final_fit = _validate_ar(model, val_ds, tok.pad_id, batch_size, max(eval_batches, 64))
    meta = _training_meta(model, elapsed, steps, device, cfg)
    meta.update(final_fit)
    meta["stage"] = "overfit50"
    meta["train_examples"] = int(train_ds["target_ids"].shape[0])
    meta["val_examples"] = int(val_ds["target_ids"].shape[0])
    ckpt = ckpt_dir / "ar.pt"
    model.save(ckpt, extra={"training": meta})
    save_json(metrics_dir / "ar_train.json", {"training": meta, "config": {k: v for k, v in cfg.items() if k != "_config_path"}})
    _save_history(artifacts, "ar", history)
    log(f"[overfit:ar] done in {elapsed:.1f}s -> {ckpt}")
    return {"model": model, "meta": meta, "checkpoint": str(ckpt)}


def train_diffusion_overfit(
    cfg: dict[str, Any],
    tok: CodeTokenizer,
    ds: dict[str, Any],
    device_name: str = "auto",
) -> dict[str, Any]:
    """Train the padding-fixed distilled masked-diffusion baseline on the overfit split."""
    seed = int(get(cfg, "seed", 42)) + 3
    set_seed(seed)
    device = pick_device(device_name)
    torch.set_float32_matmul_precision("high")
    P = paths(cfg)
    artifacts = ensure_dir(P["artifacts"])
    ckpt_dir = ensure_dir(artifacts / "checkpoints")
    results_dir = ensure_dir(P["results"])
    metrics_dir = ensure_dir(results_dir / "metrics")

    train_ds = _copy_ds_to_device({"prompt_ids": ds["prompt_ids"], "target_ids": ds["target_ids"]}, device)
    val_ds = train_ds  # overfit set doubles as its own validation set
    total_steps = int(get(cfg, "overfit.diffusion_steps", get(cfg, "train.diffusion_steps", 2000)))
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

    # ---- Teacher: MDLM objective with target padding ignored --------------
    teacher = build_diffusion(cfg, tok.vocab_size, tok.pad_id, tok.mask_id).to(device)
    log(
        f"[overfit:diffusion] teacher device={device} params={count_parameters(teacher):,} "
        f"steps={teacher_steps}/{total_steps} batch={batch_size} examples={train_ds['target_ids'].shape[0]}"
    )
    t_spec = OptimizerSpec(teacher.parameters(), lr=lr, weight_decay=weight_decay, total_steps=teacher_steps, warmup_frac=warmup_frac, min_lr_ratio=min_lr_ratio)
    history: list[dict[str, Any]] = []
    timer = Timer()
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
                f"[overfit:diffusion:teacher] step {step:5d}/{teacher_steps} loss={running.avg:.4f} "
                f"mask_acc={running_acc.avg:.3f}{len_msg} mask_frac={out['mean_mask']:.3f} lr={cur_lr:.2e} elapsed={timer.elapsed:.1f}s"
            )
        if step % eval_every == 0 or step == teacher_steps:
            v = _validate_diffusion(teacher, val_ds, batch_size, eval_batches)
            rec.update(v)
            len_msg = f" len_acc={v['val_length_acc']:.3f}" if "val_length_acc" in v else ""
            log(
                f"[overfit:diffusion:teacher] fit @ {step}: mdlm_loss={v['val_mdlm_loss']:.4f} "
                f"mask_acc={v['val_mask_acc']:.3f}{len_msg}"
            )
            teacher.train()
        history.append(rec)
    teacher_time = timer.elapsed
    teacher.eval()
    teacher_final_fit = _validate_diffusion(teacher, val_ds, batch_size, max(eval_batches, 64))
    teacher_meta = _training_meta(teacher, teacher_time, teacher_steps, device, cfg)
    teacher_meta.update(teacher_final_fit)
    teacher_meta["stage"] = "overfit50_mdlm_teacher"
    teacher_meta["train_examples"] = int(train_ds["target_ids"].shape[0])
    teacher_path = ckpt_dir / "diffusion_teacher.pt"
    teacher.save(teacher_path, extra={"training": teacher_meta})
    save_json(metrics_dir / "diffusion_teacher_train.json", {"training": teacher_meta, "config": {k: v for k, v in cfg.items() if k != "_config_path"}})
    log(f"[overfit:diffusion:teacher] done in {teacher_time:.1f}s -> {teacher_path}")

    # ---- Student: progressive distillation from the overfit teacher ------
    student = clone_teacher_to_student(teacher).to(device)
    log(f"[overfit:diffusion] student steps={student_steps}/{total_steps} params={count_parameters(student):,}")
    if getattr(student, "use_length_head", False):
        # Prompt-only length head is already trained with the teacher and is
        # frozen during denoising distillation.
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
                f"[overfit:diffusion:student] step {step:5d}/{student_steps} (total {total_step}) "
                f"loss={running.avg:.4f} agree={running_agree.avg:.3f} k={k_steps} "
                f"rem_mask={out['remaining_mask_frac']:.3f} lr={cur_lr:.2e} elapsed={timer.elapsed:.1f}s"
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
            len_msg = f" len_acc={v['val_length_acc']:.3f}" if "val_length_acc" in v else ""
            log(
                f"[overfit:diffusion:student] fit @ {step}: mdlm_loss={v['val_mdlm_loss']:.4f} "
                f"mask_acc={v['val_mask_acc']:.3f}{len_msg}"
            )
            student.train()
        history.append(rec)

    total_time = timer.elapsed
    student.eval()
    student_final_fit = _validate_diffusion(student, val_ds, batch_size, max(eval_batches, 64))
    student_meta = _training_meta(student, total_time, total_steps, device, cfg)
    student_meta.update(student_final_fit)
    student_meta.update(
        {
            "stage": "overfit50_distill_student",
            "teacher_fraction": teacher_frac,
            "teacher_steps": teacher_steps,
            "student_steps": student_steps,
            "teacher_train_seconds": teacher_time,
            "student_train_seconds": max(0.0, total_time - teacher_time),
            "teacher_val_mdlm_loss": teacher_final_fit["val_mdlm_loss"],
            "teacher_val_mask_acc": teacher_final_fit["val_mask_acc"],
            "distill_steps": distill_step_choices,
            "train_examples": int(train_ds["target_ids"].shape[0]),
            "val_examples": int(val_ds["target_ids"].shape[0]),
        }
    )
    ckpt = ckpt_dir / "diffusion.pt"
    student.save(ckpt, extra={"training": student_meta, "teacher_checkpoint": str(teacher_path)})
    save_json(metrics_dir / "diffusion_train.json", {"training": student_meta, "config": {k: v for k, v in cfg.items() if k != "_config_path"}})
    _save_history(artifacts, "diffusion", history)
    log(f"[overfit:diffusion] done teacher={teacher_steps} + student={student_steps} steps in {total_time:.1f}s -> {ckpt}")
    return {"model": student, "teacher": teacher, "meta": student_meta, "teacher_meta": teacher_meta, "checkpoint": str(ckpt)}


def _fmt_pct(x: float) -> str:
    return f"{100.0 * float(x):.1f}%"


def write_overfit_summary(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Stage 2 overfit gate (50 functions)",
        "",
        f"**Gate status: {'PASS' if summary['gate']['passed'] else 'FAIL'}** "
        f"(AR: {'PASS' if summary['gate']['ar_passed'] else 'FAIL'}, "
        f"diffusion: {'PASS' if summary['gate']['diffusion_passed'] else 'FAIL'})",
        "",
        "This is a **memorization check**, not a benchmark result: the same 50 processed training "
        "functions are used for training and evaluation. A model passes when it reproduces at least "
        f"{_fmt_pct(summary['gate']['threshold'])} of them exactly, both as decoded code and as the "
        "exact token sequence through EOS.",
        "",
        "Diffusion sampling is padding-aware: the prompt-only length head "
        "(`diffusion.length_head: true`) predicts each active target length including EOS from the "
        "prompt, so MASK is used only before the predicted EOS and later positions stay PAD; no "
        "target length is used at generation time. Distillation includes the fully masked state "
        "(`k=1`) and rolls the teacher out on each example's true active length with PAD after EOS.",
        "",
        f"- Config: `{summary['config']}`",
        f"- Selected rows: {summary['dataset']['selected']} (first usable processed-train rows; "
        f"skipped {summary['dataset']['skipped_target_too_long']} target-too-long, "
        f"{summary['dataset']['skipped_prompt_too_long']} prompt-too-long)",
        f"- Selected ids: {', '.join(str(x) for x in summary['dataset']['selected_ids'])}",
        "",
        "| model | sampling steps | optimizer steps | train seconds | exact code | exact tokens (incl EOS) | strict syntax | gate |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for kind in ("ar", "diffusion", "diffusion_teacher"):
        m = summary["models"].get(kind)
        if not m:
            continue
        label = {"ar": "AR baseline", "diffusion": "Distilled masked diffusion (student)", "diffusion_teacher": "MDLM teacher"}[kind]
        steps = m.get("sampling_steps")
        steps_s = str(steps) if steps is not None else "to EOS"
        gate = "PASS" if m["passed"] else "FAIL"
        if kind not in GATE_MODELS:
            gate = "(reference)"
        lines.append(
            "| {label} | {steps} | {opt} | {sec:.1f} | {code} | {tok} | {syn} | {gate} |".format(
                label=label,
                steps=steps_s,
                opt=m.get("optimizer_steps", "-"),
                sec=float(m.get("train_seconds", 0.0)),
                code=f"{m['exact_code_match']}/{m['examples']} ({_fmt_pct(m['exact_code_match_rate'])})",
                tok=f"{m['token_exact_match']}/{m['examples']} ({_fmt_pct(m['token_exact_match_rate'])})",
                syn=_fmt_pct(m["strict_syntax_valid_rate"]),
                gate=gate,
            )
        )
    sweep = summary.get("sweep") or {}
    if sweep:
        lines += [
            "",
            "## Diffusion sampling-step sweep on the overfit set (pilot diagnostic)",
            "",
            "| model | steps | exact code | exact tokens (incl EOS) | strict syntax |",
            "| --- | --- | --- | --- | --- |",
        ]
        for kind, rows in sweep.items():
            for r in rows:
                lines.append(
                    f"| {kind} | {r['sampling_steps']} | {r['exact_code_match']}/{r['examples']} ({_fmt_pct(r['exact_code_match_rate'])}) "
                    f"| {r['token_exact_match']}/{r['examples']} ({_fmt_pct(r['token_exact_match_rate'])}) "
                    f"| {_fmt_pct(r['strict_syntax_valid_rate'])} |"
                )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def run_overfit(
    cfg: dict[str, Any],
    device_name: str = "auto",
    do_ar: bool = True,
    do_diffusion: bool = True,
) -> dict[str, Any]:
    """Run the Stage 2 overfit gate for AR and/or fixed masked diffusion."""
    seed = int(get(cfg, "seed", 42))
    set_seed(seed)
    P = paths(cfg)
    artifacts = ensure_dir(P["artifacts"])
    results_dir = ensure_dir(P["results"])
    gen_dir = ensure_dir(results_dir / "generations")
    tok = load_project_tokenizer(cfg)
    rows, selection = select_overfit_rows(cfg, tok)
    ds = build_overfit_dataset(cfg, tok, rows)
    threshold = float(get(cfg, "overfit.threshold", 0.9))
    save_json(results_dir / "overfit_selection.json", selection)
    write_jsonl(results_dir / "overfit_rows.jsonl", rows)
    log(
        f"[overfit] selected {len(rows)} functions (skipped {selection['skipped_target_too_long']} "
        f"target-too-long, {selection['skipped_prompt_too_long']} prompt-too-long)"
    )

    models: dict[str, torch.nn.Module] = {}
    train_meta: dict[str, dict[str, Any]] = {}
    if do_ar:
        ar_out = train_ar_overfit(cfg, tok, ds, device_name=device_name)
        models["ar"] = ar_out["model"]
        train_meta["ar"] = ar_out["meta"]
    if do_diffusion:
        diff_out = train_diffusion_overfit(cfg, tok, ds, device_name=device_name)
        models["diffusion"] = diff_out["model"]
        models["diffusion_teacher"] = diff_out["teacher"]
        train_meta["diffusion"] = diff_out["meta"]
        train_meta["diffusion_teacher"] = diff_out["teacher_meta"]

    eval_results: dict[str, dict[str, Any]] = {}
    for kind, model in models.items():
        stats = evaluate_overfit_model(cfg, tok, kind, model, rows, ds, out_dir=gen_dir)
        stats["optimizer_steps"] = train_meta[kind].get("optimizer_steps")
        stats["train_seconds"] = train_meta[kind].get("train_seconds")
        stats["params_trainable"] = train_meta[kind].get("params_trainable")
        eval_results[kind] = stats
        log(
            f"[overfit:{kind}] exact_code={stats['exact_code_match']}/{stats['examples']} "
            f"token_exact={stats['token_exact_match']}/{stats['examples']} "
            f"strict_syntax={stats['strict_syntax_valid_rate']:.3f} passed={stats['passed']}"
        )

    sweep_results: dict[str, list[dict[str, Any]]] = {}
    sweep_steps = [int(x) for x in (get(cfg, "evaluation.diffusion_steps_sweep", []) or [])]
    if do_diffusion and sweep_steps:
        for kind in ("diffusion", "diffusion_teacher"):
            sweep_results[kind] = []
            for st in sweep_steps:
                stats = evaluate_overfit_model(
                    cfg,
                    tok,
                    kind,
                    models[kind],
                    rows,
                    ds,
                    steps=st,
                    out_dir=gen_dir,
                    filename=f"{kind}_steps{st}.jsonl",
                )
                stats["optimizer_steps"] = train_meta[kind].get("optimizer_steps")
                stats["train_seconds"] = train_meta[kind].get("train_seconds")
                sweep_results[kind].append(stats)

    ar_passed = bool(eval_results.get("ar", {}).get("passed", False)) if do_ar else False
    diff_passed = bool(eval_results.get("diffusion", {}).get("passed", False)) if do_diffusion else False
    gate_passed = bool((not do_ar or ar_passed) and (not do_diffusion or diff_passed))
    cfg_path = Path(str(cfg.get("_config_path", "")))
    try:
        config_display = cfg_path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except (OSError, ValueError):
        config_display = str(cfg.get("_config_path", ""))
    summary: dict[str, Any] = {
        "stage": "stage2_overfit50",
        "note": "Memorization gate on 50 training functions; not a benchmark generalization result.",
        "config": config_display,
        "dataset": selection,
        "gate": {
            "threshold": threshold,
            "ar_passed": ar_passed,
            "diffusion_passed": diff_passed,
            "passed": gate_passed,
        },
        "models": eval_results,
        "sweep": sweep_results,
    }
    save_json(results_dir / "overfit_summary.json", summary)
    write_overfit_summary(results_dir / "summary.md", summary)
    log(f"[overfit] gate_passed={gate_passed} (ar={ar_passed}, diffusion={diff_passed}) -> {results_dir}")
    return summary
