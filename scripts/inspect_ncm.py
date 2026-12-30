"""Manually inspect the trained NCM model and verify one saved benchmark result.

Examples:
    python scripts/inspect_ncm.py --benchmark mbpp --index 0
    python scripts/inspect_ncm.py --benchmark humaneval --index 0
    python scripts/inspect_ncm.py --benchmark humaneval --task-id humaneval/HumanEval/0
    python scripts/inspect_ncm.py --benchmark mbpp --index 0 --no-generate
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from ncm_codegen.config import load_config, paths
from ncm_codegen.evaluate import load_benchmark, score_single
from ncm_codegen.generation import generate_for_prompts
from ncm_codegen.training import load_codec, load_ncm, load_project_tokenizer
from ncm_codegen.utils import read_jsonl

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _short(text: str, limit: int) -> str:
    text = text.replace("\r\n", "\n")
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [{len(text) - limit} more chars]"


def _show_result(
    label: str,
    row: dict,
    code: str,
    scored: dict,
    nfe: int | None = None,
    sec: float | None = None,
    sec_label: str = "generation seconds (this run)",
) -> None:
    print(f"\n[{label}]")
    print(f"  id={row.get('id')}  entry_point={row.get('entry_point')}")
    if nfe is not None:
        print(f"  network evaluations: {nfe}")
    if sec is not None:
        print(f"  {sec_label}: {sec:.4f}")
    print(f"  syntax_valid={scored['syntax_valid']}  passed={scored['passed']}  fallback_used={scored['fallback_used']}")
    if scored.get("error"):
        print(f"  error: {scored['error']}")
    print("  generated/reconstructed code:")
    print("  " + _short(code, 1500).replace("\n", "\n  "))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/laptop.yaml")
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda")
    parser.add_argument("--benchmark", choices=["mbpp", "humaneval"], default="mbpp")
    parser.add_argument("--index", type=int, default=0, help="0-based index in the benchmark file (default 0)")
    parser.add_argument("--task-id", default=None, help="e.g. mbpp/1 or humaneval/HumanEval/0 (overrides --index)")
    parser.add_argument("--no-generate", action="store_true", help="only re-score the saved generation; do not load/generate with NCM")
    parser.add_argument("--temperature", type=float, default=0.0, help="0.0 = greedy (matches the reported run)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    P = paths(cfg)
    rows = load_benchmark(cfg, args.benchmark)

    if args.task_id:
        matches = [r for r in rows if r.get("id") == args.task_id]
        if not matches:
            raise SystemExit(f"task id {args.task_id!r} not found in {args.benchmark}")
        row = matches[0]
    else:
        if not (0 <= args.index < len(rows)):
            raise SystemExit(f"--index must be in [0, {len(rows) - 1}]")
        row = rows[args.index]

    print(f"config: {args.config}")
    print(f"benchmark: {args.benchmark} ({len(rows)} tasks)")
    print(f"task: {row.get('id')}")
    print("\nPROMPT:")
    print(row.get("prompt", ""))

    saved_path = P["results"] / "generations" / f"ncm_{args.benchmark}.jsonl"
    saved = None
    if saved_path.exists():
        saved = next((r for r in read_jsonl(saved_path) if r.get("id") == row.get("id")), None)
    if saved is None:
        print(f"\nNo saved NCM generation found for this task in {saved_path}")
    else:
        saved_score = score_single(row, saved.get("code", ""))
        _show_result(
            "SAVED REPORTED NCM GENERATION (re-scored now)",
            row,
            saved.get("code", ""),
            saved_score,
            nfe=saved.get("nfe"),
            sec=saved.get("seconds"),
            sec_label="reported batched generation seconds/answer",
        )
        print(
            f"  saved record says: syntax_valid={saved.get('syntax_valid')} passed={saved.get('passed')} "
            f"fallback_used={saved.get('fallback_used')}"
        )
        match = (
            bool(saved_score["syntax_valid"]) == bool(saved.get("syntax_valid"))
            and bool(saved_score["passed"]) == bool(saved.get("passed"))
        )
        print(f"  re-score matches saved record: {match}")

    if not args.no_generate:
        device = "cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device)
        print(f"\nLoading codec + NCM checkpoint and generating on {device} (greedy, batch 1) ...")
        tok = load_project_tokenizer(cfg)
        codec = load_codec(cfg, device)
        ncm = load_ncm(cfg, codec, device)
        gen = generate_for_prompts(
            cfg,
            "ncm",
            ncm,
            tok,
            [row["prompt"]],
            batch_size=1,
            temperature=args.temperature,
        )[0]
        fresh_score = score_single(row, gen["code"])
        _show_result("FRESH NCM GENERATION (from artifacts/checkpoints/ncm.pt)", row, gen["code"], fresh_score, nfe=gen["nfe"], sec=gen["seconds"])
        if saved is not None:
            same = gen["code"] == saved.get("code", "")
            print(f"  identical to saved greedy generation: {same}")
            if not same and args.temperature > 0:
                print("  (sampling with temperature > 0 is stochastic, so exact equality is not expected)")

    print("\nPaths:")
    print(f"  checkpoint: {P['artifacts'] / 'checkpoints' / 'ncm.pt'}")
    print(f"  saved generations: {saved_path}")
    print(f"  summary: {P['results'] / 'summary.md'}")


if __name__ == "__main__":
    main()
