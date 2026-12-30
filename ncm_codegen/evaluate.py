"""Evaluation: syntax validity, unit-test execution, cost metrics, retry extension.

Generated programs are executed in isolated Python subprocesses (`python -I -c`)
with a per-test timeout.  Passing the benchmark's unit tests is the correctness
criterion; syntax validity is measured separately with `ast.parse`.
"""
from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Sequence

import torch

from .config import get, paths
from .data import load_processed
from .generation import (
    generate_for_prompts,
    measure_single_example_latency,
    prompt_tensor,
    decode_target_tokens,
)
from .tokenizer import CodeTokenizer
from .training import (
    build_tokenized_datasets,
    encode_split_codes,
    load_codec,
    load_generator,
    load_project_tokenizer,
    _copy_ds_to_device,
)
from .utils import AverageMeter, ensure_dir, load_json, log, pick_device, save_json, set_seed, write_jsonl
from .vqvae import VQVAE


# ---------------------------------------------------------------------------
# Code extraction and program construction
# ---------------------------------------------------------------------------

_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n?(.*?)```", flags=re.S | re.I)


def strip_code_fences(code: str) -> str:
    """Remove markdown code fences if a model emitted them."""
    if "```" not in code:
        return code
    m = _FENCE_RE.search(code)
    if m:
        return m.group(1)
    return code.replace("```python", "").replace("```py", "").replace("```", "")


def is_syntax_valid(code: str) -> bool:
    # `compile` performs the full syntax check (e.g. duplicate argument names
    # are rejected by compile but accepted by the AST parser alone).
    try:
        compile(code, "<candidate>", "exec")
        return True
    except (SyntaxError, ValueError, MemoryError):
        return False


def _is_docstring_or_placeholder(stmt: ast.stmt) -> bool:
    if isinstance(stmt, ast.Pass):
        return True
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
        return isinstance(stmt.value.value, str) or stmt.value.value is Ellipsis
    return False


def _defines_function(code: str, name: str) -> bool:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return True
    return False


def _defines_function_with_body(code: str, name: str) -> bool:
    """True iff `code` defines requested function with a non-placeholder body."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return any(not _is_docstring_or_placeholder(stmt) for stmt in node.body)
    return False


def _official_imports(official_prompt: str) -> str:
    """Import lines appearing before the first function definition."""
    imports: list[str] = []
    for line in official_prompt.splitlines():
        stripped = line.strip()
        if stripped.startswith("def ") or stripped.startswith("async def "):
            break
        if stripped.startswith("import ") or stripped.startswith("from "):
            imports.append(stripped)
    return "\n".join(imports)


def benchmark_imports(row: dict[str, Any]) -> str:
    if row.get("source") == "humaneval":
        return _official_imports(row.get("official_prompt") or "")
    return "\n".join(row.get("test_imports") or [])


def build_program(row: dict[str, Any], generated: str) -> tuple[str, bool]:
    """Build a runnable program from generated code and benchmark tests.

    If the completion does not define the benchmark's entry point (e.g. the
    model emitted only a body or continued the prompt), we fall back to
    `official_prompt + generated`, marking `fallback_used=True`.  MBPP-style
    rows with no tests are executed as-is.
    """
    entry = row.get("entry_point", "solution")
    generated = strip_code_fences(generated).strip("\n")
    imports = benchmark_imports(row)
    if _defines_function(generated, entry):
        body = generated
        fallback = False
    else:
        prefix = row.get("official_prompt") if row.get("source") == "humaneval" else row.get("prompt", "")
        body = (prefix or "").rstrip("\n") + "\n" + generated
        fallback = True
    tests = (row.get("tests") or "").rstrip("\n")
    parts = []
    if imports.strip():
        parts.append(imports.strip())
    if body.strip():
        parts.append(body.rstrip("\n"))
    if tests.strip():
        parts.append(tests)
    return "\n\n".join(parts) + "\n", fallback


def _short_error(stderr: str, stdout: str = "") -> str:
    text = (stderr or "").strip() or (stdout or "").strip()
    if not text:
        return ""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1][:300]


def run_program(program: str, timeout: float = 5.0, cwd: str | None = None) -> tuple[bool, str]:
    """Run a program in an isolated subprocess; pass iff exit code is 0."""
    env = {
        "PATH": os.environ.get("PATH", ""),
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", os.environ.get("SystemRoot", "")),
        "PYTHONIOENCODING": "utf-8",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", program],
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=max(0.1, float(timeout)),
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except subprocess.TimeoutExpired:
        return False, f"TimeoutExpired({timeout}s)"
    except Exception as e:  # pragma: no cover - environment-specific
        return False, f"ExecutionError: {type(e).__name__}: {e}"
    if proc.returncode == 0:
        return True, ""
    return False, _short_error(proc.stderr, proc.stdout) or f"exit code {proc.returncode}"


# ---------------------------------------------------------------------------
# Scoring predictions
# ---------------------------------------------------------------------------

def score_single(row: dict[str, Any], generated: str, timeout: float = 5.0, cwd: str | None = None) -> dict[str, Any]:
    """Score one completion: parse validity, real-function validity, and unit tests.

    `parse_valid` says the completion parses in its execution context (standalone
    or as a prompt continuation).  `syntax_valid` is strict: the program must
    parse AND define the requested entry point with a real body (not only a
    docstring/`pass`/`...`).  Outputs failing the strict check are `junk`.
    """
    code = strip_code_fences(generated)
    program, fallback = build_program(row, code)
    base = {"syntax_valid": False, "parse_valid": False, "junk": True, "passed": False, "fallback_used": bool(fallback)}
    if not is_syntax_valid(program):
        return {**base, "error": "SyntaxError"}
    entry = row.get("entry_point", "solution")
    if not _defines_function_with_body(program, entry):
        return {**base, "parse_valid": True, "error": "JunkOutput"}
    base.update({"syntax_valid": True, "parse_valid": True, "junk": False})
    if not (row.get("tests") or "").strip():
        return {**base, "error": "no_tests"}
    passed, err = run_program(program, timeout=timeout, cwd=cwd)
    return {**base, "passed": bool(passed), "error": err}


def _error_bucket(error: str) -> str:
    if not error:
        return ""
    e = error.strip()
    if e.startswith("TimeoutExpired"):
        return "timeout"
    if e == "SyntaxError":
        return "syntax_error"
    if e == "JunkOutput":
        return "junk"
    if e == "no_tests":
        return "no_tests"
    # e.g. "AssertionError" or "AssertionError: ..."
    name = e.split(":", 1)[0].strip()
    if name and " " not in name and len(name) < 60:
        return name
    return e[:60]


def evaluate_predictions(
    rows: Sequence[dict[str, Any]],
    generations: Sequence[dict[str, Any]],
    timeout: float = 5.0,
    workers: int = 4,
    workdir: str | None = None,
) -> list[dict[str, Any]]:
    if len(rows) != len(generations):
        raise ValueError(f"rows ({len(rows)}) and generations ({len(generations)}) differ in length")
    own_dir = None
    if workdir is None:
        own_dir = tempfile.mkdtemp(prefix="ncm_eval_")
        workdir = own_dir
    try:
        def _job(i: int) -> dict[str, Any]:
            gen = generations[i]
            row = rows[i]
            sc = score_single(row, gen.get("code", ""), timeout=timeout, cwd=workdir)
            code = strip_code_fences(gen.get("code", ""))
            return {
                "id": row.get("id", f"task/{i}"),
                "source": row.get("source", ""),
                "syntax_valid": sc["syntax_valid"],
                "parse_valid": sc["parse_valid"],
                "junk": sc["junk"],
                "passed": sc["passed"],
                "fallback_used": sc["fallback_used"],
                "error": sc["error"],
                "error_type": _error_bucket(sc["error"]),
                "nfe": int(gen.get("nfe", 0)),
                "seconds": float(gen.get("seconds", 0.0)),
                "code": code,
                "prompt": row.get("prompt", ""),
                "reference_code": row.get("canonical_code", "") if sc["passed"] else None,
            }
        n = len(rows)
        if int(workers) <= 1 or n <= 1:
            out = [_job(i) for i in range(n)]
        else:
            with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
                out = list(ex.map(_job, range(n)))
        return out
    finally:
        if own_dir is not None:
            shutil.rmtree(own_dir, ignore_errors=True)


def aggregate_results(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n = len(results)
    if n == 0:
        return {"examples": 0}
    passed = sum(1 for r in results if r["passed"])
    syntax = sum(1 for r in results if r["syntax_valid"])
    parsed = sum(1 for r in results if r.get("parse_valid", r["syntax_valid"]))
    junk = sum(1 for r in results if r.get("junk", not r["syntax_valid"]))
    fallback = sum(1 for r in results if r["fallback_used"])
    empty = sum(1 for r in results if not str(r.get("code", "")).strip())
    steps = [float(r["nfe"]) for r in results]
    secs = [float(r["seconds"]) for r in results]
    errs = Counter(r["error_type"] for r in results if not r["passed"] and r.get("error_type"))
    return {
        "examples": n,
        "pass@1": passed / n,
        "passed": passed,
        "parse_rate": parsed / n,
        "parse_valid": parsed,
        "syntax_valid_rate": syntax / n,
        "syntax_valid": syntax,
        "junk_share": junk / n,
        "junk": junk,
        "steps_per_answer": sum(steps) / n,
        "seconds_per_answer": sum(secs) / n,
        "nfe_max": max(steps),
        "fallback_used_rate": fallback / n,
        "empty_output_rate": empty / n,
        "failures_by_type": dict(errs.most_common()),
    }


def summarize_by_source(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for src in sorted({r.get("source", "") for r in results}):
        sub = [r for r in results if r.get("source", "") == src]
        agg = aggregate_results(sub)
        out[src] = {
            "examples": agg["examples"],
            "pass@1": agg["pass@1"],
            "parse_rate": agg["parse_rate"],
            "syntax_valid_rate": agg["syntax_valid_rate"],
            "junk_share": agg["junk_share"],
        }
    return out


# ---------------------------------------------------------------------------
# Benchmark loading / limits
# ---------------------------------------------------------------------------

def load_benchmark(cfg: dict[str, Any], name: str) -> list[dict[str, Any]]:
    proc = paths(cfg)["processed"] / "benchmarks"
    path = proc / f"{name}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Benchmark file not found: {path}; run `prepare-data` first")
    from .utils import read_jsonl

    rows = read_jsonl(path)
    limit_key = f"evaluation.{name}_limit"
    limit = get(cfg, limit_key, None)
    if limit is not None and int(limit) > 0:
        rows = rows[: int(limit)]
    return rows


# ---------------------------------------------------------------------------
# Retry extension: retry only when unit tests fail
# ---------------------------------------------------------------------------

def retry_extension(
    cfg: dict[str, Any],
    kind: str,
    model: torch.nn.Module,
    tok: CodeTokenizer,
    rows: Sequence[dict[str, Any]],
    first_gens: Sequence[dict[str, Any]],
    first_eval: Sequence[dict[str, Any]],
    max_retries: int | None = None,
    temperature: float | None = None,
    top_k: int | None = None,
    top_p: float | None = None,
    timeout: float | None = None,
    workers: int | None = None,
    batch_size: int | None = None,
    steps: int | None = None,
) -> dict[str, Any]:
    """Oracle-verifier retry: run unit tests and resample only failing answers."""
    r_cfg = get(cfg, "evaluation.retry", {}) or {}
    max_retries = int(max_retries if max_retries is not None else r_cfg.get("max_retries", 4))
    temperature = float(temperature if temperature is not None else r_cfg.get("temperature", 0.8))
    top_k = int(top_k if top_k is not None else r_cfg.get("top_k", 50))
    top_p = float(top_p if top_p is not None else r_cfg.get("top_p", 1.0))
    timeout = float(timeout if timeout is not None else get(cfg, "evaluation.timeout_seconds", 5.0))
    workers = int(workers if workers is not None else get(cfg, "evaluation.workers", 4))
    batch_size = int(batch_size if batch_size is not None else get(cfg, "evaluation.batch_size", 8))
    n = len(rows)
    solved = [bool(r["passed"]) for r in first_eval]
    attempts = [1] * n
    total_steps = [float(g["nfe"]) for g in first_gens]
    total_seconds = [float(g["seconds"]) for g in first_gens]
    final_code = [strip_code_fences(g["code"]) for g in first_gens]
    final_syntax = [bool(r["syntax_valid"]) for r in first_eval]
    pending = [i for i in range(n) if not solved[i]]
    round_log: list[dict[str, Any]] = []

    for rnd in range(1, max_retries + 1):
        if not pending:
            break
        round_start = time.perf_counter()
        prompts = [rows[i]["prompt"] for i in pending]
        gens = generate_for_prompts(
            cfg,
            kind,
            model,
            tok,
            prompts,
            steps=steps,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            batch_size=batch_size,
            seed=7919 + 1009 * rnd,
        )
        sub_rows = [rows[i] for i in pending]
        sub_eval = evaluate_predictions(sub_rows, gens, timeout=timeout, workers=workers)
        still: list[int] = []
        newly_solved = 0
        for j, i in enumerate(pending):
            attempts[i] += 1
            total_steps[i] += float(gens[j]["nfe"])
            total_seconds[i] += float(gens[j]["seconds"])
            final_code[i] = sub_eval[j]["code"]
            final_syntax[i] = bool(sub_eval[j]["syntax_valid"])
            if sub_eval[j]["passed"]:
                solved[i] = True
                newly_solved += 1
            else:
                still.append(i)
        round_log.append(
            {
                "round": rnd,
                "attempted": len(pending),
                "newly_solved": newly_solved,
                "still_failing": len(still),
                "wall_seconds": float(time.perf_counter() - round_start),
            }
        )
        log(f"[retry:{kind}] round {rnd}: attempted={len(pending)} solved={newly_solved} remaining={len(still)}")
        pending = still

    passed = sum(1 for s in solved if s)
    first_passed = sum(1 for r in first_eval if r["passed"])
    return {
        "examples": n,
        "max_retries": max_retries,
        "retry_temperature": temperature,
        "retry_top_k": top_k,
        "first_attempt_pass@1": first_passed / n if n else 0.0,
        "first_attempt_passed": first_passed,
        "solved_rate": passed / n if n else 0.0,
        "solved": passed,
        "extra_solved": passed - first_passed,
        "mean_attempts": sum(attempts) / n if n else 0.0,
        "mean_attempts_solved": (sum(a for a, s in zip(attempts, solved) if s) / passed) if passed else 0.0,
        "cumulative_steps_per_answer": sum(total_steps) / n if n else 0.0,
        "cumulative_seconds_per_answer": sum(total_seconds) / n if n else 0.0,
        "final_syntax_valid_rate": sum(1 for s in final_syntax if s) / n if n else 0.0,
        "attempt_histogram": {str(k): int(v) for k, v in sorted(Counter(attempts).items())},
        "rounds": round_log,
        "records": [
            {
                "id": rows[i].get("id", f"task/{i}"),
                "solved": bool(solved[i]),
                "first_attempt_passed": bool(first_eval[i]["passed"]),
                "attempts": int(attempts[i]),
                "total_steps": float(total_steps[i]),
                "total_seconds": float(total_seconds[i]),
                "final_code": final_code[i],
                "final_syntax_valid": bool(final_syntax[i]),
            }
            for i in range(n)
        ],
    }


# ---------------------------------------------------------------------------
# Tokenizer / codec quality metrics
# ---------------------------------------------------------------------------

@torch.no_grad()
def tokenizer_codec_metrics(cfg: dict[str, Any], device_name: str = "auto") -> dict[str, Any]:
    """Measure tokenizer round-trip and VQ-VAE hierarchy reconstruction/utilization."""
    device = pick_device(device_name)
    tok = load_project_tokenizer(cfg)
    P = paths(cfg)
    data = load_processed(cfg)
    val_rows = data["val"]
    train_rows = data["train"]
    exact_val = 0
    chars = 0
    tokens = 0
    for row in val_rows:
        code = row["code"]
        ids = tok.encode(code)
        if tok.decode(ids) == code:
            exact_val += 1
        chars += len(code)
        tokens += len(ids)
    tok_metrics = {
        "vocab_size": tok.vocab_size,
        "eos_id": tok.eos_id,
        "pad_id": tok.pad_id,
        "mask_id": tok.mask_id,
        "val_examples": len(val_rows),
        "val_exact_roundtrip": exact_val / max(1, len(val_rows)),
        "val_exact_roundtrip_count": exact_val,
        "chars_per_token_val": chars / max(1, tokens),
        "special_tokens": 3,
    }
    out: dict[str, Any] = {"tokenizer": tok_metrics}

    codec_path = P["artifacts"] / "checkpoints" / "codec.pt"
    if codec_path.exists():
        codec = load_codec(cfg, device)
        ds = build_tokenized_datasets(cfg, tok)
        ds = _copy_ds_to_device(ds["val"], device)
        targets = ds["target_ids"]
        if targets.shape[0] == 0:
            out["codec"] = {"error": "no validation examples"}
        else:
            codes = encode_split_codes(codec, targets, batch_size=128, device=device).to(device)
            level_stats: list[dict[str, Any]] = []
            for i, l_k in enumerate(codec.levels):
                c = codes[:, sum(codec.levels[:i]) : sum(codec.levels[: i + 1])]
                uniq = int(torch.unique(c).numel())
                level_stats.append(
                    {
                        "level": i,
                        "resolution": int(l_k),
                        "unique_codes": uniq,
                        "codebook_size": int(codec.vq.codebook_size),
                        "utilization": float(uniq / codec.vq.codebook_size),
                    }
                )
            # Partial decodes after each level for hierarchy analysis.
            n = targets.shape[0]
            hits = [0] * len(codec.levels)
            valid_tokens = 0
            exact_hits = 0
            for start in range(0, n, 64):
                t = targets[start : start + 64]
                c = codes[start : start + 64]
                preds = codec.partial_decodes(c)  # list of [B,L]
                mask = t != tok.pad_id
                valid_tokens += int(mask.sum().item())
                for i, p in enumerate(preds):
                    hits[i] += int(((p == t) & mask).sum().item())
                final_pred = preds[-1]
                exact_hits += int((((final_pred == t) | (~mask))).all(dim=1).sum().item())
            for i, st in enumerate(level_stats):
                st["token_accuracy"] = hits[i] / max(1, valid_tokens)
            out["codec"] = {
                "val_examples": int(n),
                "levels": level_stats,
                "val_exact_match_full_level": exact_hits / max(1, n),
                "val_token_accuracy_full_level": hits[-1] / max(1, valid_tokens),
                "note": "token_accuracy ignores padding; final-level greedy decode is the codec reconstruction used by NCM sampling.",
            }
    save_json(P["results"] / "metrics" / "tokenizer_codec.json", out)
    log(
        f"[metrics] tokenizer roundtrip={tok_metrics['val_exact_roundtrip']:.4f} "
        f"chars/token={tok_metrics['chars_per_token_val']:.3f}"
        + (
            f" | codec level token acc={[round(l['token_accuracy'], 3) for l in out['codec']['levels']]}"
            if "codec" in out and "levels" in out["codec"]
            else ""
        )
    )
    return out


# ---------------------------------------------------------------------------
# Full evaluation orchestration
# ---------------------------------------------------------------------------

def _model_steps_for_kind(cfg: dict[str, Any], kind: str) -> int | None:
    if kind in ("diffusion", "diffusion_teacher", "teacher"):
        return int(get(cfg, "evaluation.diffusion_steps", 8))
    return None


def _write_generation_jsonl(path: Path, rows: Sequence[dict[str, Any]], gens: Sequence[dict[str, Any]], ev: Sequence[dict[str, Any]]) -> None:
    out = []
    for i, (row, gen, res) in enumerate(zip(rows, gens, ev)):
        out.append(
            {
                "id": row.get("id", f"task/{i}"),
                "source": row.get("source", ""),
                "prompt": row.get("prompt", ""),
                "code": res["code"],
                "raw_code": gen.get("code", ""),
                "nfe": int(gen.get("nfe", res["nfe"])),
                "seconds": float(gen.get("seconds", res["seconds"])),
                "syntax_valid": bool(res["syntax_valid"]),
                "parse_valid": bool(res.get("parse_valid", res["syntax_valid"])),
                "junk": bool(res.get("junk", not res["syntax_valid"])),
                "passed": bool(res["passed"]),
                "fallback_used": bool(res["fallback_used"]),
                "error": res["error"],
            }
        )
    write_jsonl(path, out)


def run_evaluation(
    cfg: dict[str, Any],
    models: Sequence[str] | None = None,
    benchmarks: Sequence[str] | None = None,
    retry: bool = True,
    device_name: str = "auto",
    sweep: bool = True,
    latency: bool = True,
) -> dict[str, Any]:
    """Evaluate requested generators on requested benchmarks; saves metrics & generations."""
    seed = int(get(cfg, "seed", 42))
    set_seed(seed)
    device = pick_device(device_name)
    P = paths(cfg)
    metrics_dir = ensure_dir(P["results"] / "metrics")
    gen_dir = ensure_dir(P["results"] / "generations")
    retry_dir = ensure_dir(P["results"] / "generations_retry")

    tok = load_project_tokenizer(cfg)
    models = list(models) if models else ["ncm", "ar", "diffusion", "diffusion_teacher"]
    benchmarks = list(benchmarks) if benchmarks else ["mbpp", "humaneval"]
    batch_size = int(get(cfg, "evaluation.batch_size", 8))
    temperature = float(get(cfg, "evaluation.temperature", 0.0))
    top_k = int(get(cfg, "evaluation.top_k", 0))
    top_p = float(get(cfg, "evaluation.top_p", 1.0))
    timeout = float(get(cfg, "evaluation.timeout_seconds", 5.0))
    workers = int(get(cfg, "evaluation.workers", 4))
    latency_n = int(get(cfg, "evaluation.single_latency_examples", 8))
    sweep_steps = [int(x) for x in (get(cfg, "evaluation.diffusion_steps_sweep", [1, 2, 4, 8, 16]) or [])]
    retry_enabled_default = bool(get(cfg, "evaluation.retry.enabled", True))
    retry_models = list(get(cfg, "evaluation.retry.models", ["ncm"]) or ["ncm"])

    # Tokenizer + codec metrics are refreshed once per evaluation run.
    tok_codec = tokenizer_codec_metrics(cfg, device_name)
    summary: dict[str, Any] = {"benchmarks": {}, "tokenizer_codec": tok_codec}

    bench_rows: dict[str, list[dict[str, Any]]] = {b: load_benchmark(cfg, b) for b in benchmarks}
    codec: VQVAE | None = None
    for kind in models:
        log("=" * 70)
        log(f"[eval] model={kind} device={device}")
        if kind == "ncm" and codec is None:
            codec = load_codec(cfg, device)
        model = load_generator(cfg, kind, device=device, codec=codec)
        steps = _model_steps_for_kind(cfg, kind)

        for bench in benchmarks:
            rows = bench_rows[bench]
            log(f"[eval:{kind}] generating {len(rows)} {bench} answers ...")
            gens = generate_for_prompts(
                cfg,
                kind,
                model,
                tok,
                [r["prompt"] for r in rows],
                steps=steps,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                batch_size=batch_size,
            )
            ev = evaluate_predictions(rows, gens, timeout=timeout, workers=workers)
            agg = aggregate_results([{**r, "nfe": int(g["nfe"]), "seconds": float(g["seconds"])} for r, g in zip(ev, gens)])
            agg["by_source"] = summarize_by_source(ev)
            agg["model"] = kind
            agg["benchmark"] = bench
            agg["temperature"] = temperature
            agg["batch_size"] = batch_size
            agg["diffusion_steps"] = steps if kind in ("diffusion", "diffusion_teacher", "teacher") else None
            if latency and latency_n > 0:
                lat = measure_single_example_latency(
                    cfg,
                    kind,
                    model,
                    tok,
                    [r["prompt"] for r in rows],
                    steps=steps,
                    n_examples=latency_n,
                )
                agg["latency_batch1"] = lat
                agg["latency_batch1_seconds_median"] = lat["median_seconds"]
            _write_generation_jsonl(gen_dir / f"{kind}_{bench}.jsonl", rows, gens, ev)
            save_json(metrics_dir / f"{kind}_{bench}.json", agg)
            summary["benchmarks"][f"{kind}_{bench}"] = agg
            log(
                f"[eval:{kind}:{bench}] pass@1={agg['pass@1']:.4f} parse_rate={agg['parse_rate']:.4f} "
                f"syntax_valid={agg['syntax_valid_rate']:.4f} junk={agg['junk_share']:.4f} "
                f"steps={agg['steps_per_answer']:.2f} sec/ans={agg['seconds_per_answer']:.3f} "
                f"latency_batch1_med={agg.get('latency_batch1_seconds_median', float('nan')):.3f}"
            )

            # Diffusion step sweep (student only): accuracy/cost Pareto data.
            if sweep and kind == "diffusion" and sweep_steps:
                for st in sweep_steps:
                    if st == steps:
                        sw_agg = dict(agg)
                    else:
                        sw_gens = generate_for_prompts(
                            cfg,
                            kind,
                            model,
                            tok,
                            [r["prompt"] for r in rows],
                            steps=st,
                            temperature=temperature,
                            top_k=top_k,
                            top_p=top_p,
                            batch_size=batch_size,
                        )
                        sw_ev = evaluate_predictions(rows, sw_gens, timeout=timeout, workers=workers)
                        sw_agg = aggregate_results(
                            [{**r, "nfe": int(g["nfe"]), "seconds": float(g["seconds"])} for r, g in zip(sw_ev, sw_gens)]
                        )
                        sw_agg["by_source"] = summarize_by_source(sw_ev)
                    sw_agg.update({"model": kind, "benchmark": bench, "diffusion_steps": int(st), "batch_size": batch_size})
                    save_json(metrics_dir / f"{kind}_steps{st}_{bench}.json", sw_agg)
                    log(
                        f"[eval:diffusion-sweep:{bench}] steps={st} pass@1={sw_agg['pass@1']:.4f} "
                        f"syntax_valid={sw_agg['syntax_valid_rate']:.4f} sec/ans={sw_agg['seconds_per_answer']:.3f}"
                    )

            # Oracle-verifier retry extension (resample only failing unit tests).
            if retry and retry_enabled_default and kind in retry_models:
                ret = retry_extension(cfg, kind, model, tok, rows, gens, ev, batch_size=batch_size, steps=steps)
                save_json(metrics_dir / f"retry_{kind}_{bench}.json", ret)
                write_jsonl(retry_dir / f"{kind}_{bench}.jsonl", ret["records"])
                summary.setdefault("retry", {})[f"{kind}_{bench}"] = {k: v for k, v in ret.items() if k != "records"}
                log(
                    f"[eval:retry:{kind}:{bench}] first={ret['first_attempt_pass@1']:.4f} "
                    f"with_retry={ret['solved_rate']:.4f} mean_attempts={ret['mean_attempts']:.2f} "
                    f"cumsec/ans={ret['cumulative_seconds_per_answer']:.3f}"
                )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    save_json(metrics_dir / "summary.json", summary)
    log(f"[eval] saved summary -> {metrics_dir / 'summary.json'}")
    return summary
