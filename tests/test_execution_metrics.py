from __future__ import annotations

import time

from ncm_codegen import evaluate as evaluate_mod
from ncm_codegen.evaluate import (
    aggregate_results,
    build_program,
    evaluate_predictions,
    retry_extension,
    run_program,
    score_single,
    strip_code_fences,
)


def mbpp_row(**overrides):
    row = {
        "id": "mbpp/1",
        "source": "mbpp",
        "prompt": 'def add(a, b):\n    """Return the sum of a and b."""\n',
        "entry_point": "add",
        "tests": "assert add(1, 2) == 3\nassert add(-1, 1) == 0\n",
        "test_imports": [],
        "canonical_code": "def add(a, b):\n    return a + b\n",
    }
    row.update(overrides)
    return row


def humaneval_row(**overrides):
    row = {
        "id": "humaneval/0",
        "source": "humaneval",
        "prompt": 'def double(x: int) -> int:\n    """Return twice x."""\n',
        "official_prompt": 'from typing import List\n\n\ndef double(x: int) -> int:\n    """Return twice x."""\n',
        "entry_point": "double",
        "tests": "def check(candidate):\n    assert candidate(3) == 6\n\ncheck(double)\n",
        "test_imports": [],
        "canonical_code": "    return x * 2\n",
    }
    row.update(overrides)
    return row


def test_strip_code_fences():
    assert strip_code_fences("```python\ndef f():\n    return 1\n```") == "def f():\n    return 1\n"
    assert strip_code_fences("no fences") == "no fences"


def test_build_program_defines_entry_no_fallback():
    row = mbpp_row()
    prog, fallback = build_program(row, "def add(a, b):\n    return a + b\n")
    assert fallback is False
    assert "assert add(1, 2) == 3" in prog
    assert "def add(a, b):" in prog


def test_build_program_body_only_uses_prompt_fallback():
    row = mbpp_row()
    prog, fallback = build_program(row, "    return a + b\n")
    assert fallback is True
    assert 'def add(a, b):\n    """Return the sum of a and b."""\n    return a + b' in prog


def test_build_program_humaneval_includes_official_imports_and_fallback():
    row = humaneval_row()
    prog, fallback = build_program(row, "def double(x: int) -> int:\n    return x * 2\n")
    assert fallback is False
    assert prog.startswith("from typing import List")
    assert "check(double)" in prog
    prog2, fallback2 = build_program(row, "    return x * 2\n")
    assert fallback2 is True
    assert "from typing import List" in prog2
    assert 'def double(x: int) -> int:' in prog2


def test_score_single_pass_fail_syntax_and_fallback():
    row = mbpp_row()
    ok = score_single(row, "def add(a, b):\n    return a + b\n")
    assert ok == {"syntax_valid": True, "passed": True, "fallback_used": False, "error": ""}
    bad = score_single(row, "def add(a, b):\n    return a - b\n")
    assert bad["syntax_valid"] and not bad["passed"] and "AssertionError" in bad["error"]
    syn = score_single(row, "def add(a, b)\n    return a + b\n")
    assert syn["syntax_valid"] is False and syn["passed"] is False and syn["error"] == "SyntaxError"
    fb = score_single(row, "    return a + b\n")
    assert fb["passed"] and fb["fallback_used"] is True
    fenced = score_single(row, "```python\ndef add(a, b):\n    return a + b\n```\n")
    assert fenced["passed"] and fenced["syntax_valid"]
    # HumanEval uses imports from the official prompt.
    he = humaneval_row(
        prompt="def first(xs: List[int]) -> int:\n    \"\"\"Return first element.\"\"\"\n",
        official_prompt="from typing import List\n\n\ndef first(xs: List[int]) -> int:\n    \"\"\"Return first element.\"\"\"\n",
        entry_point="first",
        tests="def check(candidate):\n    assert candidate([4, 5]) == 4\n\ncheck(first)\n",
    )
    res = score_single(he, "def first(xs: List[int]) -> int:\n    return xs[0]\n")
    assert res["passed"] and not res["fallback_used"]


def test_timeout_and_missing_tests():
    row = mbpp_row()
    t0 = time.perf_counter()
    res = score_single(row, "def add(a, b):\n    while True:\n        pass\n", timeout=0.4)
    elapsed = time.perf_counter() - t0
    assert not res["passed"] and res["error"].startswith("TimeoutExpired")
    assert elapsed < 5.0
    no_tests = mbpp_row(tests="")
    res2 = score_single(no_tests, "def add(a, b):\n    return a + b\n")
    assert not res2["passed"] and res2["error"] == "no_tests"


def test_run_program_nonzero_exit():
    ok, err = run_program("print('hi')\n")
    assert ok and err == ""
    ok2, err2 = run_program("raise ValueError('boom')\n")
    assert not ok2 and "ValueError" in err2


def test_evaluate_predictions_and_aggregate():
    rows = [mbpp_row(), mbpp_row(id="mbpp/2"), mbpp_row(id="mbpp/3")]
    gens = [
        {"code": "def add(a, b):\n    return a + b\n", "nfe": 4, "seconds": 0.5},
        {"code": "def add(a, b):\n    return a - b\n", "nfe": 8, "seconds": 1.5},
        {"code": "def add(a, b)\n    return a + b\n", "nfe": 8, "seconds": 1.0},
    ]
    res = evaluate_predictions(rows, gens, timeout=5.0, workers=2)
    assert len(res) == 3
    assert [r["passed"] for r in res] == [True, False, False]
    assert [r["syntax_valid"] for r in res] == [True, True, False]
    assert res[1]["error_type"] == "AssertionError"
    assert res[2]["error_type"] == "syntax_error"
    agg = aggregate_results(res)
    assert agg["examples"] == 3
    assert abs(agg["pass@1"] - 1 / 3) < 1e-9
    assert abs(agg["syntax_valid_rate"] - 2 / 3) < 1e-9
    assert abs(agg["steps_per_answer"] - (4 + 8 + 8) / 3) < 1e-9
    assert abs(agg["seconds_per_answer"] - (0.5 + 1.5 + 1.0) / 3) < 1e-9
    assert agg["failures_by_type"]["AssertionError"] == 1
    assert agg["failures_by_type"]["syntax_error"] == 1


def test_retry_extension_retries_only_failures(monkeypatch):
    rows = [{"id": f"t{i}", "prompt": f"p{i}", "source": "mbpp"} for i in range(3)]
    first_gens = [{"code": f"c1_{i}", "nfe": 5, "seconds": 0.5} for i in range(3)]
    first_eval = [
        {"passed": True, "syntax_valid": True},
        {"passed": False, "syntax_valid": True},
        {"passed": False, "syntax_valid": False},
    ]
    calls: list[list[str]] = []

    def fake_generate(cfg, kind, model, tok, prompts, **kwargs):
        calls.append(list(prompts))
        rnd = len(calls)
        return [{"code": f"{p}_r{rnd}", "nfe": 5, "seconds": 0.25} for p in prompts]

    def fake_eval(rows_, gens, **kwargs):
        out = []
        for r, g in zip(rows_, gens):
            passed = (r["prompt"] == "p1" and "r1" in g["code"]) or (r["prompt"] == "p2" and "r2" in g["code"])
            out.append({"code": g["code"], "passed": passed, "syntax_valid": True})
        return out

    monkeypatch.setattr(evaluate_mod, "generate_for_prompts", fake_generate)
    monkeypatch.setattr(evaluate_mod, "evaluate_predictions", fake_eval)
    cfg = {"evaluation": {"retry": {"max_retries": 3, "temperature": 0.8, "top_k": 20}, "timeout_seconds": 5.0, "workers": 1, "batch_size": 2}}
    out = retry_extension(cfg, "ncm", None, None, rows, first_gens, first_eval)
    # Only failing prompts are resampled; round 2 only retries p2.
    assert calls == [["p1", "p2"], ["p2"]]
    assert out["solved"] == 3 and abs(out["solved_rate"] - 1.0) < 1e-9
    assert out["first_attempt_passed"] == 1 and out["extra_solved"] == 2
    attempts = [r["attempts"] for r in out["records"]]
    assert attempts == [1, 2, 3]
    assert abs(out["mean_attempts"] - 2.0) < 1e-9
    # task0: 0.5s; task1: 0.75s; task2: 1.0s -> mean 0.75s; steps 5,10,15 -> mean 10.
    assert abs(out["cumulative_seconds_per_answer"] - 0.75) < 1e-9
    assert abs(out["cumulative_steps_per_answer"] - 10.0) < 1e-9
    assert out["attempt_histogram"] == {"1": 1, "2": 1, "3": 1}
    assert len(out["rounds"]) == 2
    assert out["final_syntax_valid_rate"] == 1.0
