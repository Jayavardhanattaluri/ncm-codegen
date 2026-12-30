from __future__ import annotations

from pathlib import Path

import pytest

from ncm_codegen.data import (
    LeakageFilter,
    code_ngrams,
    extract_function_examples,
    format_prompt,
    load_humaneval,
    load_mbpp,
    normalized_code,
)
from ncm_codegen.training import _tokenize_split
from ncm_codegen.utils import read_jsonl

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SAMPLE_FILE = '''
import os

@decorator
def skipped(a):
    """Decorated functions are skipped."""
    return a + 1

def add_values(a, b):
    """Add two values and return the result."""
    result = a + b
    return result

def outer(x):
    """Outer function with a nested helper."""
    def inner(y):
        return y * 2
    return inner(x) + 1

def _private_helper(a):
    """Leading underscore helper."""
    return a * 3

def __dunder__(a):
    """Dunder functions are skipped."""
    return a
'''


def test_extract_function_examples_filters_and_formats():
    examples = extract_function_examples(SAMPLE_FILE, path="sample.py")
    names = [e["function_name"] for e in examples]
    assert "add_values" in names
    assert "outer" in names
    assert "skipped" not in names
    assert "__dunder__" not in names
    # Nested function `inner` is not top-level and must not be extracted.
    assert "inner" not in names
    for ex in examples:
        assert ex["prompt"].startswith("def " + ex["function_name"] + "(")
        assert '"""' in ex["prompt"]
        assert ex["code"].startswith("def " + ex["function_name"] + "(")
        assert ex["has_docstring"] is True
        assert ex["path"] == "sample.py"
    # Invalid Python produces no examples.
    assert extract_function_examples("def broken(:\n    pass\n") == []


def test_format_prompt_without_and_with_docstring():
    p = format_prompt("f(x)", "Return x.")
    assert p == 'def f(x):\n    """\n    Return x.\n    """\n'
    synth = format_prompt("g(a, b=1) -> int", "")
    assert synth.startswith("def g(a, b=1) -> int:\n")
    assert "Implement the Python function `g`" in synth


def test_leakage_filter_exact_ngram_long_line_and_clean():
    bench = (
        "def compute_total(numbers):\n"
        '    label = "this is a very long benchmark specific string literal used for hashing"\n'
        "    total = 0\n"
        "    for number in numbers:\n"
        "        total += number * 2\n"
        "    return total\n"
    )
    filt = LeakageFilter([bench], ngram_size=8)
    # Exact same function is flagged.
    leaked, reasons = filt.check(bench)
    assert leaked and "exact_code" in reasons
    # Re-formatted copy in a different function keeps an 8-gram overlap.
    ngram_leak = (
        "def other_function(values):\n"
        "    accumulated = 0\n"
        "    for number in numbers:\n"
        "        total += number * 2\n"
        "    return total\n"
    )
    assert len(code_ngrams(bench, 8) & code_ngrams(ngram_leak, 8)) >= 1
    leaked2, reasons2 = filt.check(ngram_leak)
    assert leaked2 and "token_8gram" in reasons2
    # Long-line-only leak (shared string line, no 8-gram overlap).
    long_line_leak = (
        "def unrelated(flag):\n"
        '    label = "this is a very long benchmark specific string literal used for hashing"\n'
        "    return flag\n"
    )
    assert not (code_ngrams(bench, 8) & code_ngrams(long_line_leak, 8))
    leaked3, reasons3 = filt.check(long_line_leak)
    assert leaked3 and "long_line" in reasons3
    # Completely unrelated code is accepted.
    clean = "def multiply(a, b):\n    product = a * b\n    return product + 7\n"
    leaked4, reasons4 = filt.check(clean)
    assert not leaked4 and reasons4 == []


def test_normalized_code_ignores_layout_and_comments():
    a = "def f(x):\n    # a comment\n    return x + 1\n"
    b = "def f( x ):\n\n    return   x+1"
    assert normalized_code(a) == normalized_code(b)


def test_tokenize_split_truncates_prompts_and_drops_long_targets(tiny_tok):
    short_target = "def f(x):\n    return x\n"
    long_target = "def g(x):\n" + "".join(f"    x += {i}\n" for i in range(200)) + "    return x\n"
    long_prompt = "def f(" + ", ".join(f"arg{i}" for i in range(100)) + "):\n"
    rows = [
        {"prompt": long_prompt, "code": long_target},  # prompt truncated, target dropped
        {"prompt": "def f(x):\n", "code": short_target},  # kept
        {"prompt": "def h(y):\n", "code": short_target * 20},  # target too long -> dropped
    ]
    ds = _tokenize_split(rows, tiny_tok, prompt_len=16, target_len=24)
    assert ds["kept"] == 1
    assert ds["dropped_too_long"] == 2
    assert ds["prompt_truncated"] == 1
    assert ds["prompt_ids"].shape == (1, 16)
    assert ds["target_ids"].shape == (1, 24)
    t = ds["target_ids"][0].tolist()
    assert tiny_tok.eos_id in t
    # Everything after EOS is padding.
    eos_pos = t.index(tiny_tok.eos_id)
    assert all(x == tiny_tok.pad_id for x in t[eos_pos + 1 :])
    # Prompt beyond its real length is right-padded.
    p = ds["prompt_ids"][0].tolist()
    assert p[-1] == tiny_tok.pad_id and p[0] != tiny_tok.pad_id


def test_benchmark_rows_have_expected_fields(tmp_path):
    mbpp = load_mbpp(tmp_path / "raw", force=False)
    he = load_humaneval(tmp_path / "raw", force=False)
    assert len(mbpp) >= 100
    assert len(he) == 164
    row = mbpp[0]
    for key in ("id", "prompt", "signature", "entry_point", "canonical_code", "tests", "test_imports"):
        assert key in row
    assert row["prompt"].startswith("def ")
    assert row["tests"].strip().startswith("assert ")
    hrow = he[0]
    assert hrow["official_prompt"].startswith("from typing")
    assert hrow["tests"].rstrip().endswith(f"check({hrow['entry_point']})")
    assert hrow["prompt"].startswith("def " + hrow["entry_point"] + "(")
    # Regression: annotated parameter types contain colons; the full signature
    # must survive (HumanEval/0 is `has_close_elements(numbers: List[float], threshold: float) -> bool`).
    assert "numbers: List[float]" in hrow["signature"]
    assert "threshold: float" in hrow["signature"]
    assert hrow["signature"].endswith("-> bool")
    import ast as _ast

    for row_he in he:
        _ast.parse(row_he["prompt"] + "    pass\n")
    # The harness accepts a correct canonical solution for both benchmark formats.
    from ncm_codegen.evaluate import score_single

    res_mbpp = score_single(row, row["canonical_code"], timeout=10)
    assert res_mbpp["syntax_valid"] and res_mbpp["passed"], res_mbpp
    # Regression: the stored HumanEval reference body must keep its first-line
    # indentation so it passes when appended to the official prompt.
    assert hrow["canonical_code"].startswith("    "), repr(hrow["canonical_code"][:40])
    res_he = score_single(hrow, hrow["canonical_code"], timeout=10)
    assert res_he["syntax_valid"] and res_he["passed"], res_he


@pytest.mark.skipif(
    not (PROJECT_ROOT / "data" / "processed" / "benchmarks" / "humaneval.jsonl").exists(),
    reason="processed benchmarks not prepared",
)
def test_processed_reference_solutions_pass_harness():
    from ncm_codegen.evaluate import score_single

    he = read_jsonl(PROJECT_ROOT / "data" / "processed" / "benchmarks" / "humaneval.jsonl")
    mbpp = read_jsonl(PROJECT_ROOT / "data" / "processed" / "benchmarks" / "mbpp.jsonl")
    assert len(he) == 164
    for row in he:
        res = score_single(row, row["canonical_code"], timeout=10)
        assert res["syntax_valid"] and res["passed"], (row["id"], res)
    for row in mbpp[:25]:
        res = score_single(row, row["canonical_code"], timeout=10)
        assert res["syntax_valid"] and res["passed"], (row["id"], res)


@pytest.mark.skipif(not (PROJECT_ROOT / "data" / "processed" / "train.jsonl").exists(), reason="processed data not prepared")
def test_processed_training_data_has_no_benchmark_leakage():
    proc = PROJECT_ROOT / "data" / "processed"
    train = read_jsonl(proc / "train.jsonl")
    val = read_jsonl(proc / "val.jsonl")
    mbpp = read_jsonl(proc / "benchmarks" / "mbpp.jsonl")
    he = read_jsonl(proc / "benchmarks" / "humaneval.jsonl")
    assert train and val
    sources = []
    for r in mbpp:
        sources.extend([r["canonical_code"], r["tests"]])
    for r in he:
        sources.extend([r["canonical_code"], r["official_prompt"], r["tests"]])
    filt = LeakageFilter(sources, ngram_size=8)
    for split_name, rows in (("train", train), ("val", val)):
        for row in rows:
            leaked, reasons = filt.check(row["code"])
            assert not leaked, f"{split_name} row {row.get('id')} leaks benchmark via {reasons}"
    # Benchmark canonical functions must not be present verbatim either.
    train_codes = {normalized_code(r["code"]) for r in train}
    for r in mbpp + he:
        assert normalized_code(r["canonical_code"]) not in train_codes
