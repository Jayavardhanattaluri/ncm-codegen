from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from ncm_codegen.config import load_config, paths
from ncm_codegen.overfit import (
    _through_first_eos,
    reproduction_metrics,
    run_overfit,
    select_overfit_rows,
)
from ncm_codegen.training import load_project_tokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_READY = (
    (PROJECT_ROOT / "data" / "processed" / "train.jsonl").exists()
    and (PROJECT_ROOT / "artifacts" / "tokenizer" / "tokenizer.json").exists()
)


def test_through_first_eos():
    assert _through_first_eos([5, 6, 0, 7, 0], 0) == [5, 6, 0]
    assert _through_first_eos([5, 6, 7], 0) == [5, 6, 7]
    assert _through_first_eos([0, 5], 0) == [0]


def test_reproduction_metrics_requires_code_and_tokens():
    rows = [
        {"id": "a", "code": "def f():\n    return 1\n"},
        {"id": "b", "code": "def g():\n    return 2\n"},
        {"id": "c", "code": "def h():\n    return 3\n"},
    ]
    # target_ids: real tokens + EOS (0), padded with pad id 1
    target_ids = torch.tensor(
        [
            [10, 11, 0, 1],
            [12, 13, 0, 1],
            [14, 15, 0, 1],
        ]
    )
    gens = [
        {"code": rows[0]["code"], "token_ids": [10, 11, 0, 99], "nfe": 3, "seconds": 0.1},  # exact incl EOS
        {"code": rows[1]["code"], "token_ids": [12, 13, 0, 99], "nfe": 3, "seconds": 0.1},  # exact code too
        {"code": "def h():\n    return 3", "token_ids": [14, 15, 16, 0], "nfe": 3, "seconds": 0.1},  # wrong code/tokens
    ]
    res = reproduction_metrics(rows, gens, target_ids, eos_id=0, threshold=2 / 3)
    assert res["exact_code_match"] == 2
    assert res["token_exact_match"] == 2
    assert abs(res["exact_code_match_rate"] - 2 / 3) < 1e-9
    assert abs(res["token_exact_match_rate"] - 2 / 3) < 1e-9
    assert res["passed"] is True


def test_reproduction_metrics_text_match_without_correct_eos_fails_token_gate():
    rows = [{"id": "a", "code": "def f():\n    return 1\n"}]
    target_ids = torch.tensor([[10, 11, 0, 1]])
    gens = [{"code": rows[0]["code"], "token_ids": [10, 11, 12, 12], "nfe": 1, "seconds": 0.0}]
    res = reproduction_metrics(rows, gens, target_ids, eos_id=0, threshold=0.9)
    assert res["exact_code_match_rate"] == 1.0
    assert res["token_exact_match_rate"] == 0.0
    assert res["passed"] is False


def test_paths_tokenizer_override(tmp_path):
    base = {
        "paths": {
            "data_dir": str(tmp_path / "data"),
            "raw_dir": str(tmp_path / "raw"),
            "processed_dir": str(tmp_path / "processed"),
            "artifacts_dir": str(tmp_path / "artifacts"),
            "results_dir": str(tmp_path / "results"),
        }
    }
    assert paths(base)["tokenizer"] == tmp_path / "artifacts" / "tokenizer"
    base["paths"]["tokenizer_dir"] = str(tmp_path / "shared_tok")
    assert paths(base)["tokenizer"] == tmp_path / "shared_tok"


@pytest.mark.skipif(not DATA_READY, reason="processed data/tokenizer not prepared")
def test_select_overfit_rows_are_first_fitting_rows_and_fit():
    cfg = load_config("configs/overfit50.yaml")
    tok = load_project_tokenizer(cfg)
    rows, stats = select_overfit_rows(cfg, tok, n=5)
    assert len(rows) == 5 and stats["selected"] == 5
    assert [r["id"] for r in rows] == stats["selected_ids"]
    for row in rows:
        assert len(tok.encode(row["prompt"])) <= 128
        assert len(tok.encode(row["code"])) + 1 <= 192
    # Deterministic
    again, _ = select_overfit_rows(cfg, tok, n=5)
    assert [r["id"] for r in again] == [r["id"] for r in rows]


@pytest.mark.skipif(not DATA_READY, reason="processed data/tokenizer not prepared")
def test_run_overfit_tiny_cpu_end_to_end(tmp_path):
    cfg = {
        "seed": 1,
        "_config_path": "tiny-overfit-test",
        "paths": {
            "data_dir": str(tmp_path / "data"),
            "raw_dir": str(tmp_path / "raw"),
            "processed_dir": str(PROJECT_ROOT / "data" / "processed"),
            "tokenizer_dir": str(PROJECT_ROOT / "artifacts" / "tokenizer"),
            "artifacts_dir": str(tmp_path / "artifacts"),
            "results_dir": str(tmp_path / "results"),
        },
        "data": {"prompt_len": 128, "target_len": 192},
        "ar": {"n_embd": 16, "n_layer": 1, "n_head": 2, "dropout": 0.0},
        "diffusion": {
            "n_embd": 16,
            "n_layer": 1,
            "n_head": 2,
            "dropout": 0.0,
            "length_head": True,
            "teacher_fraction": 0.5,
            "distill_steps": [1, 2],
        },
        "train": {
            "batch_size": 2,
            "lr": 0.001,
            "weight_decay": 0.0,
            "grad_clip": 1.0,
            "warmup_frac": 0.0,
            "min_lr_ratio": 1.0,
            "eval_every": 100,
            "eval_batches": 1,
            "log_every": 10,
        },
        "overfit": {"n_functions": 3, "threshold": 0.0, "ar_steps": 2, "diffusion_steps": 2},
        "evaluation": {"batch_size": 2, "temperature": 0.0, "diffusion_steps": 2, "diffusion_steps_sweep": []},
    }
    summary = run_overfit(cfg, device_name="cpu")
    assert summary["dataset"]["selected"] == 3
    assert summary["gate"]["passed"] is True  # threshold 0.0 smoke only
    for kind in ("ar", "diffusion", "diffusion_teacher"):
        assert summary["models"][kind]["examples"] == 3
        assert summary["models"][kind]["optimizer_steps"] >= 1
    res_dir = tmp_path / "results"
    assert (res_dir / "overfit_summary.json").exists()
    assert (res_dir / "summary.md").exists()
    assert (res_dir / "overfit_rows.jsonl").exists()
    saved = json.loads((res_dir / "overfit_summary.json").read_text(encoding="utf-8"))
    assert saved["stage"] == "stage2_overfit50"
    for kind in ("ar", "diffusion", "diffusion_teacher"):
        assert (res_dir / "generations" / f"{kind}.jsonl").exists()
    ckpt_dir = tmp_path / "artifacts" / "checkpoints"
    assert (ckpt_dir / "ar.pt").exists()
    assert (ckpt_dir / "diffusion.pt").exists()
    assert (ckpt_dir / "diffusion_teacher.pt").exists()
