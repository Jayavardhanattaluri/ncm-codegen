"""Command-line interface: `python -m ncm_codegen.cli <command> --config ...`."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

from .config import get, load_config, paths, save_config
from .data import load_processed, prepare_data
from .evaluate import run_evaluation, tokenizer_codec_metrics
from .overfit import run_overfit
from .report import generate_report
from .tokenizer import CodeTokenizer, save_tokenizer_meta
from .training import (
    load_project_tokenizer,
    tokenizer_dir,
    train_ar,
    train_codec,
    train_diffusion,
    train_ncm,
)
from .utils import AverageMeter, ensure_dir, load_json, log, save_json, set_seed


def cmd_prepare_data(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    stats = prepare_data(cfg, force=args.force)
    log(f"[prepare-data] done: {stats}")


def cmd_train_tokenizer(args: argparse.Namespace) -> None:
    """Train the byte-level BPE tokenizer and record its round-trip trial."""
    cfg = load_config(args.config)
    set_seed(int(get(cfg, "seed", 42)))
    P = paths(cfg)
    data = load_processed(cfg)
    train_rows = data["train"]
    val_rows = data["val"]
    if not train_rows:
        raise RuntimeError("No training rows; run prepare-data first")
    max_chars = int(get(cfg, "tokenizer.max_chars", 2_000_000))
    texts: list[str] = []
    used = 0
    for row in train_rows:
        text = row["prompt"] + row["code"]
        if used + len(text) > max_chars and texts:
            break
        texts.append(text)
        used += len(text)
    vocab_size = int(get(cfg, "tokenizer.vocab_size", 4096))
    min_frequency = int(get(cfg, "tokenizer.min_frequency", 2))
    out_dir = ensure_dir(tokenizer_dir(cfg))
    log(f"[tokenizer] training ByteLevel BPE vocab={vocab_size} on {len(texts)} functions ({used:,} chars)")
    t0 = time.perf_counter()
    tok = CodeTokenizer.train(texts, vocab_size=vocab_size, min_frequency=min_frequency, save_path=out_dir / "tokenizer.json")
    train_seconds = time.perf_counter() - t0
    save_tokenizer_meta(tok, out_dir / "tokenizer_meta.json")

    # Trial: exact reconstruction on validation completions + prompts.
    exact_code = 0
    exact_prompt = 0
    chars = 0
    ntok = 0
    code_tokens: list[int] = []
    for row in val_rows:
        for key, counter_name in (("code", "code"), ("prompt", "prompt")):
            text = row[key]
            ids = tok.encode(text)
            ok = tok.decode(ids) == text
            if counter_name == "code":
                exact_code += int(ok)
                chars += len(text)
                ntok += len(ids)
                code_tokens.extend(ids)
            else:
                exact_prompt += int(ok)
    trial = {
        "vocab_size": tok.vocab_size,
        "trained_on_functions": len(texts),
        "trained_on_chars": used,
        "train_seconds": train_seconds,
        "val_examples": len(val_rows),
        "val_code_exact_roundtrip": exact_code / max(1, len(val_rows)),
        "val_prompt_exact_roundtrip": exact_prompt / max(1, len(val_rows)),
        "val_chars_per_token": chars / max(1, ntok),
        "lossless_by_construction": True,
        "note": "Byte-level BPE is lossless for valid UTF-8; near-exact/exact reconstruction is checked on held-out functions after encode->decode.",
    }
    save_json(out_dir / "trial.json", trial)
    log(
        f"[tokenizer] vocab={tok.vocab_size} val code exact round-trip={trial['val_code_exact_roundtrip']:.4f} "
        f"chars/token={trial['val_chars_per_token']:.3f} train={train_seconds:.1f}s"
    )


def cmd_train_codec(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    train_codec(cfg, device_name=args.device)


def cmd_train_ncm(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    train_ncm(cfg, device_name=args.device)


def cmd_train_ar(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    train_ar(cfg, device_name=args.device)


def cmd_train_diffusion(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    train_diffusion(cfg, device_name=args.device)


def cmd_evaluate(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    models = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else None
    benchmarks = [b.strip() for b in args.benchmarks.split(",") if b.strip()] if args.benchmarks else None
    run_evaluation(
        cfg,
        models=models,
        benchmarks=benchmarks,
        retry=not args.no_retry,
        device_name=args.device,
        sweep=not args.no_sweep,
        latency=not args.no_latency,
    )


def cmd_report(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    generate_report(cfg)


def cmd_overfit(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    run_overfit(
        cfg,
        device_name=args.device,
        do_ar=not args.skip_ar,
        do_diffusion=not args.skip_diffusion,
    )


def cmd_run_all(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    P = paths(cfg)
    cfg_snapshot = P["artifacts"] / "config_used.yaml"
    save_config(cfg, cfg_snapshot)
    t0 = time.perf_counter()
    if not args.skip_prepare:
        prepare_data(cfg, force=args.force)
    cmd_train_tokenizer(args)
    train_codec(cfg, device_name=args.device)
    train_ncm(cfg, device_name=args.device)
    train_ar(cfg, device_name=args.device)
    train_diffusion(cfg, device_name=args.device)
    run_evaluation(
        cfg,
        models=["ncm", "ar", "diffusion", "diffusion_teacher"],
        benchmarks=["mbpp", "humaneval"],
        retry=True,
        device_name=args.device,
        sweep=True,
        latency=True,
    )
    generate_report(cfg)
    log(f"[run-all] total wall time: {(time.perf_counter() - t0) / 60:.2f} min")


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default="configs/laptop.yaml", help="YAML config path (relative to project root)")
    common.add_argument("--device", default="auto", help="torch device: auto, cpu, cuda")

    parser = argparse.ArgumentParser(prog="ncm-codegen", description="Next-Concept Modeling for Python code generation (minor project)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare-data", parents=[common], help="Download benchmarks + CodeParrot-clean rows, filter leakage, write train/val")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_prepare_data)

    p = sub.add_parser("train-tokenizer", parents=[common], help="Train ByteLevel BPE tokenizer and record round-trip trial")
    p.set_defaults(func=cmd_train_tokenizer)

    p = sub.add_parser("train-codec", parents=[common], help="Train multiscale residual VQ-VAE codec")
    p.set_defaults(func=cmd_train_codec)

    p = sub.add_parser("train-ncm", parents=[common], help="Train NCM transformer on frozen codec codes")
    p.set_defaults(func=cmd_train_ncm)

    p = sub.add_parser("train-ar", parents=[common], help="Train autoregressive baseline")
    p.set_defaults(func=cmd_train_ar)

    p = sub.add_parser("train-diffusion", parents=[common], help="Train MDLM teacher + distilled masked-diffusion student")
    p.set_defaults(func=cmd_train_diffusion)

    p = sub.add_parser("evaluate", parents=[common], help="Evaluate generators on MBPP/HumanEval (+ retry extension)")
    p.add_argument("--models", default="ncm,ar,diffusion,diffusion_teacher")
    p.add_argument("--benchmarks", default="mbpp,humaneval")
    p.add_argument("--no-retry", action="store_true")
    p.add_argument("--no-sweep", action="store_true")
    p.add_argument("--no-latency", action="store_true")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("metrics", parents=[common], help="Recompute tokenizer/codec quality metrics only")
    p.set_defaults(func=lambda a: tokenizer_codec_metrics(load_config(a.config), a.device))

    p = sub.add_parser("report", parents=[common], help="Build markdown summary, CSV tables, and figures")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("overfit", parents=[common], help="Stage 2 gate: overfit AR and fixed diffusion on 50 training functions")
    p.add_argument("--skip-ar", action="store_true")
    p.add_argument("--skip-diffusion", action="store_true")
    p.set_defaults(func=cmd_overfit)

    p = sub.add_parser("run-all", parents=[common], help="Run full pipeline end-to-end")
    p.add_argument("--skip-prepare", action="store_true")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_run_all)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
