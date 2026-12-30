"""Configuration and path helpers."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config at {path} must be a mapping")
    # Keep the source path for reproducible reports.
    cfg = copy.deepcopy(cfg)
    cfg.setdefault("_config_path", str(path))
    return cfg


def save_config(cfg: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = {k: v for k, v in cfg.items() if not k.startswith("_")}
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(clean, f, sort_keys=False)


def resolve_path(path: str | Path, root: str | Path | None = None) -> Path:
    """Resolve a config path relative to the project root unless absolute."""
    p = Path(path)
    if p.is_absolute():
        return p
    return (Path(root) if root is not None else PROJECT_ROOT) / p


def get(cfg: dict[str, Any], key: str, default: Any = None) -> Any:
    """Read a dotted key from nested dicts."""
    cur: Any = cfg
    for part in key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def paths(cfg: dict[str, Any]) -> dict[str, Path]:
    p = cfg.get("paths", {})
    artifacts = resolve_path(p.get("artifacts_dir", "artifacts"))
    out = {
        "data": resolve_path(p.get("data_dir", "data")),
        "raw": resolve_path(p.get("raw_dir", "data/raw")),
        "processed": resolve_path(p.get("processed_dir", "data/processed")),
        "artifacts": artifacts,
        "results": resolve_path(p.get("results_dir", "results")),
        "tokenizer": resolve_path(p["tokenizer_dir"]) if p.get("tokenizer_dir") else artifacts / "tokenizer",
    }
    for v in out.values():
        v.mkdir(parents=True, exist_ok=True)
    return out
