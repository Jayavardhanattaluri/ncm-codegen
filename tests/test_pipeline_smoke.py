from __future__ import annotations

import json

import pytest
import yaml

from ncm_codegen import cli
from ncm_codegen.utils import save_json, write_jsonl


def _make_rows(n=18):
    rows = []
    for i in range(n):
        prompt = f'def func_{i}(x):\n    """Return x plus {i}."""\n'
        code = prompt + f"    return x + {i}\n"
        rows.append(
            {
                "id": f"train/{i}",
                "prompt": prompt,
                "code": code,
                "function_name": f"func_{i}",
                "has_docstring": True,
                "path": f"file_{i}.py",
            }
        )
    return rows


def _benchmark_rows():
    mbpp = [
        {
            "id": "mbpp/1",
            "source": "mbpp",
            "task_id": 1,
            "prompt": 'def add(a, b):\n    """Return the sum of a and b."""\n',
            "signature": "add(a, b)",
            "entry_point": "add",
            "canonical_code": "def add(a, b):\n    return a + b\n",
            "tests": "assert add(2, 3) == 5\n",
            "test_imports": [],
        },
        {
            "id": "mbpp/2",
            "source": "mbpp",
            "task_id": 2,
            "prompt": 'def square(x):\n    """Return x squared."""\n',
            "signature": "square(x)",
            "entry_point": "square",
            "canonical_code": "def square(x):\n    return x * x\n",
            "tests": "assert square(4) == 16\n",
            "test_imports": [],
        },
    ]
    humaneval = [
        {
            "id": "humaneval/0",
            "source": "humaneval",
            "task_id": "HumanEval/0",
            "prompt": 'def double(x: int) -> int:\n    """Return twice x."""\n',
            "official_prompt": 'from typing import List\n\n\ndef double(x: int) -> int:\n    """Return twice x."""\n',
            "description": "Return twice x.",
            "signature": "double(x: int) -> int",
            "entry_point": "double",
            "canonical_code": "    return x * 2\n",
            "tests": "def check(candidate):\n    assert candidate(3) == 6\n\ncheck(double)\n",
            "test_imports": [],
        },
        {
            "id": "humaneval/1",
            "source": "humaneval",
            "task_id": "HumanEval/1",
            "prompt": 'def first(xs: List[int]) -> int:\n    """Return the first element."""\n',
            "official_prompt": 'from typing import List\n\n\ndef first(xs: List[int]) -> int:\n    """Return the first element."""\n',
            "description": "Return the first element.",
            "signature": "first(xs: List[int]) -> int",
            "entry_point": "first",
            "canonical_code": "    return xs[0]\n",
            "tests": "def check(candidate):\n    assert candidate([7, 8]) == 7\n\ncheck(first)\n",
            "test_imports": [],
        },
    ]
    return mbpp, humaneval


def _smoke_cfg(tmp_path):
    data_dir = tmp_path / "data"
    proc = data_dir / "processed"
    (proc / "benchmarks").mkdir(parents=True, exist_ok=True)
    train = _make_rows(18)
    val = _make_rows(4)
    for i, r in enumerate(val):
        r["id"] = f"val/{i}"
    mbpp, he = _benchmark_rows()
    write_jsonl(proc / "train.jsonl", train)
    write_jsonl(proc / "val.jsonl", val)
    write_jsonl(proc / "benchmarks" / "mbpp.jsonl", mbpp)
    write_jsonl(proc / "benchmarks" / "humaneval.jsonl", he)
    save_json(
        proc / "stats.json",
        {
            "files_fetched": 2,
            "candidates_after_filters": 22,
            "train": len(train),
            "val": len(val),
            "docstring_fraction_train": 1.0,
            "benchmarks": {"mbpp": len(mbpp), "humaneval": len(he)},
            "leakage": {"extracted": 26, "kept": 22, "leaked": 2, "duplicate": 2},
        },
    )
    save_json(
        proc / "leakage_report.json",
        {"ngram_size": 8, "stats": {"extracted": 26, "kept": 22, "leaked": 2, "duplicate": 2}, "leak_reason_counts": {"token_8gram": 2}, "examples_removed": []},
    )
    cfg = {
        "seed": 7,
        "paths": {
            "data_dir": str(data_dir),
            "raw_dir": str(data_dir / "raw"),
            "processed_dir": str(proc),
            "artifacts_dir": str(tmp_path / "artifacts"),
            "results_dir": str(tmp_path / "results"),
        },
        "data": {"max_files": 2, "max_candidates": 30, "max_train": 14, "max_val": 4, "prompt_len": 32, "target_len": 64, "leakage_ngram": 8},
        "tokenizer": {"vocab_size": 320, "min_frequency": 1, "max_chars": 50000},
        "vqvae": {
            "context_length": 64,
            "embed_dim": 16,
            "codebook_size": 16,
            "levels": [4, 8, 16, 32, 64],
            "n_head": 2,
            "dec_layers": 1,
            "dropout": 0.0,
            "commitment_cost": 0.25,
            "ema_decay": 0.9,
            "nested_dropout": 0.5,
            "min_keep_levels": 2,
            "quant_resi": True,
            "quant_resi_ratio": 0.5,
            "dead_code_threshold": 0.0,
        },
        "train": {
            "batch_size": 2,
            "lr": 0.003,
            "weight_decay": 0.01,
            "grad_clip": 1.0,
            "warmup_frac": 0.1,
            "min_lr_ratio": 0.1,
            "eval_every": 2,
            "eval_batches": 1,
            "log_every": 1,
            "encode_batch_size": 8,
            "codec_steps": 4,
            "ncm_steps": 4,
            "ar_steps": 4,
            "diffusion_steps": 4,
        },
        "ncm": {"n_embd": 16, "n_layer": 1, "n_head": 2, "dropout": 0.0, "corruption_mean": 0.3, "eval_corruption_mean": 0.0, "loss_alpha": 0.0},
        "ar": {"n_embd": 16, "n_layer": 1, "n_head": 2, "dropout": 0.0},
        "diffusion": {"n_embd": 16, "n_layer": 1, "n_head": 2, "dropout": 0.0, "teacher_fraction": 0.5, "distill_steps": [1, 2]},
        "evaluation": {
            "batch_size": 2,
            "temperature": 0.0,
            "top_k": 0,
            "top_p": 1.0,
            "diffusion_steps": 2,
            "diffusion_steps_sweep": [1, 2],
            "timeout_seconds": 3.0,
            "workers": 1,
            "single_latency_examples": 1,
            "mbpp_limit": None,
            "humaneval_limit": None,
            "retry": {"enabled": True, "models": ["ncm"], "max_retries": 1, "temperature": 0.8, "top_k": 8, "top_p": 1.0},
        },
    }
    cfg_path = tmp_path / "smoke.yaml"
    with cfg_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return cfg, cfg_path


def test_full_pipeline_smoke_cpu(tmp_path):
    cfg, cfg_path = _smoke_cfg(tmp_path)
    base = ["--config", str(cfg_path), "--device", "cpu"]

    cli.main(["train-tokenizer"] + base)
    tok_dir = tmp_path / "artifacts" / "tokenizer"
    assert (tok_dir / "tokenizer.json").exists()
    trial = json.loads((tok_dir / "trial.json").read_text(encoding="utf-8"))
    assert trial["val_code_exact_roundtrip"] == 1.0
    assert 259 <= trial["vocab_size"] <= 320

    cli.main(["train-codec"] + base)
    assert (tmp_path / "artifacts" / "checkpoints" / "codec.pt").exists()

    cli.main(["train-ncm"] + base)
    assert (tmp_path / "artifacts" / "checkpoints" / "ncm.pt").exists()

    cli.main(["train-ar"] + base)
    assert (tmp_path / "artifacts" / "checkpoints" / "ar.pt").exists()

    cli.main(["train-diffusion"] + base)
    assert (tmp_path / "artifacts" / "checkpoints" / "diffusion.pt").exists()
    assert (tmp_path / "artifacts" / "checkpoints" / "diffusion_teacher.pt").exists()
    dmeta = json.loads((tmp_path / "results" / "metrics" / "diffusion_train.json").read_text(encoding="utf-8"))["training"]
    assert dmeta["teacher_steps"] + dmeta["student_steps"] == 4
    assert dmeta["optimizer_steps"] == 4

    cli.main(["evaluate"] + base + ["--models", "ncm,ar,diffusion,diffusion_teacher", "--benchmarks", "mbpp,humaneval"])
    metrics_dir = tmp_path / "results" / "metrics"
    summary = json.loads((metrics_dir / "summary.json").read_text(encoding="utf-8"))
    for kind in ("ncm", "ar", "diffusion", "diffusion_teacher"):
        for bench in ("mbpp", "humaneval"):
            key = f"{kind}_{bench}"
            assert key in summary["benchmarks"], key
            m = summary["benchmarks"][key]
            assert m["examples"] == 2
            assert 0.0 <= m["pass@1"] <= 1.0
            assert 0.0 <= m["syntax_valid_rate"] <= 1.0
            assert m["steps_per_answer"] > 0
            assert m["seconds_per_answer"] > 0
            assert (metrics_dir / f"{key}.json").exists()
            assert (tmp_path / "results" / "generations" / f"{key}.jsonl").exists()
    # NCM always uses K=5 network evaluations; diffusion uses configured 2 steps.
    assert summary["benchmarks"]["ncm_mbpp"]["steps_per_answer"] == 5.0
    assert summary["benchmarks"]["diffusion_mbpp"]["steps_per_answer"] == 2.0
    # Retry extension ran only for ncm and on both benchmarks.
    assert "retry" in summary and "ncm_mbpp" in summary["retry"] and "ncm_humaneval" in summary["retry"]
    assert (metrics_dir / "retry_ncm_mbpp.json").exists()
    # Diffusion sweep artifacts exist for both step counts.
    for st in (1, 2):
        assert (metrics_dir / f"diffusion_steps{st}_mbpp.json").exists()
    # Tokenizer/codec metrics.
    tc = summary["tokenizer_codec"]
    assert tc["tokenizer"]["val_exact_roundtrip"] == 1.0
    assert len(tc["codec"]["levels"]) == 5
    assert all(0.0 <= lv["token_accuracy"] <= 1.0 for lv in tc["codec"]["levels"])

    cli.main(["report"] + base)
    summary_md = tmp_path / "results" / "summary.md"
    assert summary_md.exists()
    text = summary_md.read_text(encoding="utf-8")
    for needle in ("## 1. Data, tokenizer, and codec", "## 2. Training cost", "## 3. Main comparison", "## 4. Test-failure retry extension"):
        assert needle in text
    assert (tmp_path / "results" / "report" / "training_curves.png").exists()
    assert (tmp_path / "results" / "report" / "pass_at_1.png").exists()
    assert (tmp_path / "results" / "report" / "cost_vs_accuracy.png").exists()
    assert (tmp_path / "results" / "metrics" / "models.csv").exists()
    assert (tmp_path / "results" / "metrics" / "retries.csv").exists()
