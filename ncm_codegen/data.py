"""Leakage-safe data preparation for CodeParrot-clean, MBPP, and HumanEval.

Sources
-------
* CodeParrot-clean: HuggingFace dataset `codeparrot/codeparrot-clean`, read through
  the datasets-server rows API (no multi-GB download needed).
* MBPP: google-research/mbpp/mbpp.jsonl
* HumanEval: openai/human-eval/data/HumanEval.jsonl.gz

Training examples are extracted from top-level Python functions in CodeParrot-clean
files.  The prompt is the function signature plus docstring (a docstring is
synthesized when missing); the target is the complete function source.  This
mirrors the signature+docstring prompt format of HumanEval and MBPP.
"""
from __future__ import annotations

import ast
import copy
import gzip
import hashlib
import io
import json
import re
import sys
import time
import tokenize
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import requests

from .config import get, paths
from .utils import ensure_dir, load_json, log, read_jsonl, save_json, set_seed, write_jsonl

MBPP_URL = "https://raw.githubusercontent.com/google-research/google-research/master/mbpp/mbpp.jsonl"
HUMANEVAL_URL = "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz"
CODEPARROT_ROWS_URL = "https://datasets-server.huggingface.co/rows"


# ---------------------------------------------------------------------------
# Normalization and leakage fingerprinting
# ---------------------------------------------------------------------------

def _code_tokens(code: str) -> list[str]:
    """Tokenizer-level tokens, ignoring layout/comments (stable for dedup)."""
    out: list[str] = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(code).readline):
            if tok.type in (
                tokenize.ENCODING,
                tokenize.ENDMARKER,
                tokenize.NL,
                tokenize.NEWLINE,
                tokenize.INDENT,
                tokenize.DEDENT,
                tokenize.COMMENT,
            ):
                continue
            out.append(tok.string)
    except (tokenize.TokenError, IndentationError, SyntaxError):
        out = re.findall(r"[A-Za-z_]\w*|\d+|==|!=|<=|>=|//|\*\*|[^\s]", code)
    return out


def normalized_code(code: str) -> str:
    return " ".join(_code_tokens(code))


def code_hash(code: str) -> str:
    return hashlib.sha1(normalized_code(code).encode("utf-8")).hexdigest()


def code_ngrams(code: str, n: int = 8) -> set[tuple[str, ...]]:
    toks = _code_tokens(code)
    if len(toks) < n:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


_LONG_LINE_MIN = 24


def long_line_hashes(code: str) -> set[str]:
    out: set[str] = set()
    for line in code.splitlines():
        s = " ".join(line.strip().split())
        if len(s) >= _LONG_LINE_MIN and not s.startswith("#"):
            out.add(hashlib.sha1(s.encode("utf-8")).hexdigest())
    return out


class LeakageFilter:
    """Removes training code that shares token n-grams or long lines with benchmarks."""

    def __init__(self, benchmark_codes: Iterable[str], ngram_size: int = 8):
        self.ngram_size = int(ngram_size)
        self.ngrams: set[tuple[str, ...]] = set()
        self.lines: set[str] = set()
        self.hashes: set[str] = set()
        for code in benchmark_codes:
            if not code:
                continue
            self.ngrams |= code_ngrams(code, self.ngram_size)
            self.lines |= long_line_hashes(code)
            self.hashes.add(code_hash(code))

    def check(self, code: str) -> tuple[bool, list[str]]:
        reasons: list[str] = []
        if code_hash(code) in self.hashes:
            reasons.append("exact_code")
        shared = code_ngrams(code, self.ngram_size) & self.ngrams
        if shared:
            reasons.append(f"token_{self.ngram_size}gram")
        if long_line_hashes(code) & self.lines:
            reasons.append("long_line")
        return (len(reasons) > 0, reasons)


# ---------------------------------------------------------------------------
# Raw downloads
# ---------------------------------------------------------------------------

def _requests_get_retry(url: str, params: dict | None = None, timeout: int = 60, retries: int = 4):
    last: Exception | None = None
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, timeout=timeout)
            if r.status_code == 200:
                return r
            last = RuntimeError(f"HTTP {r.status_code} for {url}")
        except Exception as e:  # network hiccup
            last = e
        time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Request failed after {retries} attempts: {url}: {last}")


def download_file(url: str, path: Path, force: bool = False, timeout: int = 120) -> Path:
    if path.exists() and path.stat().st_size > 0 and not force:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    with requests.get(url, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 16):
                if chunk:
                    f.write(chunk)
    tmp.replace(path)
    return path


def download_codeparrot_rows(
    cache_path: Path, max_files: int, page_size: int = 100, force: bool = False
) -> list[dict[str, Any]]:
    """Fetch up to max_files rows, caching each page's rows as JSONL."""
    rows: list[dict[str, Any]] = []
    if cache_path.exists() and not force:
        rows = read_jsonl(cache_path)
    if len(rows) >= max_files:
        return rows[:max_files]

    offset = len(rows)
    last_save = time.time()
    while len(rows) < max_files:
        want = min(page_size, max_files - len(rows))
        r = _requests_get_retry(
            CODEPARROT_ROWS_URL,
            params={
                "dataset": "codeparrot/codeparrot-clean",
                "config": "default",
                "split": "train",
                "offset": offset,
                "length": want,
            },
            timeout=90,
        )
        data = r.json()
        batch = data.get("rows", [])
        if not batch:
            break
        for item in batch:
            row = item.get("row", {})
            rows.append(
                {
                    "repo_name": row.get("repo_name"),
                    "path": row.get("path"),
                    "content": row.get("content", ""),
                    "license": row.get("license"),
                }
            )
        offset += len(batch)
        if time.time() - last_save > 5:
            write_jsonl(cache_path, rows)
            last_save = time.time()
        total = data.get("num_rows_total")
        if total is not None and offset >= int(total):
            break
    write_jsonl(cache_path, rows)
    return rows[:max_files]


# ---------------------------------------------------------------------------
# Function extraction
# ---------------------------------------------------------------------------

def _signature_of(node: ast.FunctionDef) -> str:
    """Return `name(args) -> ret` using ast.unparse on a body-less copy."""
    tmp = copy.copy(node)
    tmp.body = [ast.Pass()]
    tmp.decorator_list = []
    src = ast.unparse(tmp)
    first = src.splitlines()[0].strip()
    if first.startswith("def "):
        first = first[4:]
    if first.endswith(":"):
        first = first[:-1]
    return first.strip()


def format_prompt(signature: str, docstring: str) -> str:
    doc = (docstring or "").strip()
    if doc:
        doc_lines = doc.splitlines()
        doc_block = "\n".join("    " + line if line.strip() else "" for line in doc_lines)
        return f'def {signature}:\n    """\n{doc_block}\n    """\n'
    return f'def {signature}:\n    """Implement the Python function `{signature.split("(")[0]}`."""\n'


def extract_function_examples(
    content: str,
    path: str = "",
    min_chars: int = 40,
    max_chars: int = 5000,
) -> list[dict[str, Any]]:
    """Extract top-level functions as (prompt, target code) pairs."""
    try:
        tree = ast.parse(content)
    except (SyntaxError, ValueError, MemoryError):
        return []
    lines = content.splitlines()
    out: list[dict[str, Any]] = []
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        if node.decorator_list:
            continue
        name = node.name
        if not name or name.startswith("__"):
            continue
        try:
            source = ast.get_source_segment(content, node)
            if not source:
                start = (node.lineno or 1) - 1
                end = node.end_lineno or start + 1
                source = "\n".join(lines[start:end])
        except Exception:
            continue
        source = source.strip("\n")
        if len(source) < min_chars or len(source) > max_chars:
            continue
        # Reject functions whose source is not standalone-parseable.
        try:
            ast.parse(source)
        except SyntaxError:
            continue
        doc = ast.get_docstring(node, clean=True) or ""
        try:
            sig = _signature_of(node)
        except Exception:
            continue
        prompt = format_prompt(sig, doc)
        out.append(
            {
                "prompt": prompt,
                "code": source + "\n",
                "function_name": name,
                "has_docstring": bool(doc),
                "path": path,
            }
        )
    return out


# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------

def _first_function_info(code: str, fallback_name: str = "solution") -> tuple[str, str]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return fallback_name, f"{fallback_name}()"
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return node.name, _signature_of(node)  # type: ignore[arg-type]
    return fallback_name, f"{fallback_name}()"


def load_mbpp(raw_dir: Path, force: bool = False) -> list[dict[str, Any]]:
    path = download_file(MBPP_URL, raw_dir / "mbpp.jsonl", force=force)
    rows = read_jsonl(path)
    out: list[dict[str, Any]] = []
    for row in rows:
        code = (row.get("code") or "").strip() + "\n"
        entry, sig = _first_function_info(code, fallback_name=f"task_{row.get('task_id')}")
        text = (row.get("text") or "").strip()
        prompt = format_prompt(sig, text)
        test_list = row.get("test_list") or []
        test_imports = row.get("test_imports") or []
        tests = "\n".join(test_list) + "\n"
        out.append(
            {
                "id": f"mbpp/{row.get('task_id')}",
                "source": "mbpp",
                "task_id": row.get("task_id"),
                "prompt": prompt,
                "description": text,
                "signature": sig,
                "entry_point": entry,
                "canonical_code": code,
                "tests": tests,
                "test_imports": test_imports,
                "raw": row,
            }
        )
    return out


def load_humaneval(raw_dir: Path, force: bool = False) -> list[dict[str, Any]]:
    gz_path = download_file(HUMANEVAL_URL, raw_dir / "HumanEval.jsonl.gz", force=force)
    with gzip.open(gz_path, "rb") as f:
        raw_lines = f.read().decode("utf-8").splitlines()
    rows = [json.loads(line) for line in raw_lines if line.strip()]
    out: list[dict[str, Any]] = []
    for row in rows:
        official_prompt = (row.get("prompt") or "").strip() + "\n"
        # Preserve the leading indentation of the reference body: `.strip()`
        # would dedent the first body line and make the canonical solution
        # unparseable when appended to the official prompt.
        canonical = (row.get("canonical_solution") or "").replace("\r\n", "\n").rstrip()
        entry = row.get("entry_point") or "solution"
        # Extract the full signature (including annotated parameters) from the
        # official prompt.  Do NOT split on the first colon: type annotations
        # such as `numbers: List[float]` contain colons before the header colon.
        sig = f"{entry}()"
        try:
            prompt_tree = ast.parse(official_prompt)
            for node in prompt_tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == entry:
                    sig = _signature_of(node)  # type: ignore[arg-type]
                    break
        except SyntaxError:
            for line in official_prompt.splitlines():
                s = line.strip()
                if s.startswith("def "):
                    sig = s[4:].rsplit(":", 1)[0].strip()
                    break
        # Keep official imports/annotations available to the executor, but the
        # model prompt is the same signature+docstring format used in training.
        doc_match = re.search(r'"""(.*?)"""', official_prompt, flags=re.S)
        doc = doc_match.group(1).strip() if doc_match else ""
        prompt = format_prompt(sig, doc)
        tests = (row.get("test") or "") + f"\ncheck({entry})\n"
        out.append(
            {
                "id": f"humaneval/{row.get('task_id')}",
                "source": "humaneval",
                "task_id": row.get("task_id"),
                "prompt": prompt,
                "official_prompt": official_prompt,
                "description": doc,
                "signature": sig,
                "entry_point": entry,
                "canonical_code": canonical + "\n",
                "tests": tests,
                "test_imports": [],
                "raw": row,
            }
        )
    return out


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def prepare_data(cfg: dict[str, Any], force: bool = False) -> dict[str, Any]:
    P = paths(cfg)
    raw_dir = ensure_dir(P["raw"])
    proc_dir = ensure_dir(P["processed"])
    bench_dir = ensure_dir(proc_dir / "benchmarks")
    seed = int(get(cfg, "seed", 42))
    set_seed(seed)

    log("[data] downloading benchmarks ...")
    mbpp = load_mbpp(raw_dir, force=force)
    humaneval = load_humaneval(raw_dir, force=force)
    write_jsonl(bench_dir / "mbpp.jsonl", mbpp)
    write_jsonl(bench_dir / "humaneval.jsonl", humaneval)

    # Leakage fingerprints include canonical code, tests, and HumanEval prompts.
    leak_sources: list[str] = []
    for r in mbpp:
        leak_sources.append(r["canonical_code"])
        leak_sources.append(r["tests"])
    for r in humaneval:
        leak_sources.append(r["canonical_code"])
        leak_sources.append(r["official_prompt"])
        leak_sources.append(r["tests"])
    ngram = int(get(cfg, "data.leakage_ngram", 8))
    leak_filter = LeakageFilter(leak_sources, ngram_size=ngram)

    max_files = int(get(cfg, "data.max_files", 3000))
    log(f"[data] fetching up to {max_files} CodeParrot-clean files ...")
    files = download_codeparrot_rows(raw_dir / "codeparrot_rows.jsonl", max_files=max_files, force=force)

    max_candidates = int(get(cfg, "data.max_candidates", 20000))
    seen_hashes: set[str] = set()
    candidates: list[dict[str, Any]] = []
    stats = Counter(files=len(files), extracted=0, duplicate=0, leaked=0, kept=0, parse_fail=0)
    leak_examples: list[dict[str, str]] = []
    reason_counts: Counter = Counter()

    for row in files:
        content = row.get("content") or ""
        try:
            ast.parse(content)
        except (SyntaxError, ValueError, MemoryError):
            stats["parse_fail"] += 1
            continue
        examples = extract_function_examples(content, path=str(row.get("path") or ""))
        for ex in examples:
            stats["extracted"] += 1
            h = code_hash(ex["code"])
            if h in seen_hashes:
                stats["duplicate"] += 1
                continue
            leaked, reasons = leak_filter.check(ex["code"])
            if leaked:
                stats["leaked"] += 1
                for reason in reasons:
                    reason_counts[reason] += 1
                if len(leak_examples) < 25:
                    leak_examples.append(
                        {
                            "path": ex["path"],
                            "function": ex["function_name"],
                            "reasons": ",".join(reasons),
                            "code_preview": ex["code"][:240],
                        }
                    )
                continue
            seen_hashes.add(h)
            ex["id"] = f"train/{len(candidates)}"
            candidates.append(ex)
            stats["kept"] += 1
            if len(candidates) >= max_candidates:
                break
        if len(candidates) >= max_candidates:
            break

    max_train = int(get(cfg, "data.max_train", 2000))
    max_val = int(get(cfg, "data.max_val", 128))
    # Deterministic shuffle before splitting.
    import random

    rng = random.Random(seed)
    rng.shuffle(candidates)
    val = candidates[:max_val]
    train = candidates[max_val : max_val + max_train]
    write_jsonl(proc_dir / "train.jsonl", train)
    write_jsonl(proc_dir / "val.jsonl", val)

    leakage_report = {
        "ngram_size": ngram,
        "benchmark_sources": ["mbpp", "humaneval"],
        "stats": dict(stats),
        "leak_reason_counts": dict(reason_counts),
        "examples_removed": leak_examples,
        "note": "A training function is removed if its token set shares any 8-gram, "
        "any normalized line of length >= 24, or its normalized code matches a "
        "benchmark solution/test/prompt fingerprint.",
    }
    save_json(proc_dir / "leakage_report.json", leakage_report)

    all_stats = {
        "files_fetched": len(files),
        "candidates_after_filters": len(candidates),
        "train": len(train),
        "val": len(val),
        "docstring_fraction_train": (
            sum(1 for r in train if r.get("has_docstring")) / len(train) if train else 0.0
        ),
        "benchmarks": {"mbpp": len(mbpp), "humaneval": len(humaneval)},
        "leakage": dict(stats),
    }
    save_json(proc_dir / "stats.json", all_stats)
    log(f"[data] train={len(train)} val={len(val)} benchmark mbpp={len(mbpp)} humaneval={len(humaneval)}")
    log(f"[data] extraction/rejection stats: {dict(stats)}")
    return all_stats


def load_processed(cfg: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    P = paths(cfg)["processed"]
    out = {
        "train": read_jsonl(P / "train.jsonl"),
        "val": read_jsonl(P / "val.jsonl"),
        "mbpp": read_jsonl(P / "benchmarks" / "mbpp.jsonl"),
        "humaneval": read_jsonl(P / "benchmarks" / "humaneval.jsonl"),
        "stats": load_json(P / "stats.json", {}) or {},
        "leakage": load_json(P / "leakage_report.json", {}) or {},
    }
    return out
