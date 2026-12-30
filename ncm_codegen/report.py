"""Build markdown/CSV tables and figures from training/evaluation artifacts."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .config import get, paths  # noqa: E402
from .utils import ensure_dir, load_json, log  # noqa: E402

MODEL_LABELS = {
    "ncm": "NCM (ours)",
    "ar": "AR baseline",
    "diffusion": "Distilled masked diffusion (student)",
    "diffusion_teacher": "MDLM teacher (no distillation)",
    "teacher": "MDLM teacher (no distillation)",
}
TRAIN_FILES = {
    "codec": ("codec_train.json", "VQ-VAE codec"),
    "ncm": ("ncm_train.json", "NCM"),
    "ar": ("ar_train.json", "AR"),
    "diffusion": ("diffusion_train.json", "Distilled masked diffusion"),
}
BENCH_LABELS = {"mbpp": "MBPP", "humaneval": "HumanEval"}


def _fmt(x: Any, nd: int = 3) -> str:
    if x is None:
        return "-"
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if v != v:  # NaN
        return "-"
    if abs(v) >= 100:
        return f"{v:,.1f}"
    if abs(v) >= 10:
        return f"{v:,.2f}"
    return f"{v:.{nd}f}"


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for r in rows:
        lines.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(lines) + "\n"


def collect_inputs(cfg: dict[str, Any]) -> dict[str, Any]:
    P = paths(cfg)
    md = P["results"] / "metrics"
    art = P["artifacts"]
    tok_codec = load_json(md / "tokenizer_codec.json", {}) or {}
    training: dict[str, Any] = {}
    for key, (fname, _) in TRAIN_FILES.items():
        obj = load_json(md / fname, None)
        if obj:
            training[key] = obj.get("training", obj)
    teacher = load_json(md / "diffusion_teacher_train.json", None)
    if teacher:
        training["diffusion_teacher"] = teacher.get("training", teacher)
    histories: dict[str, Any] = {}
    for key in ("codec", "ncm", "ar", "diffusion"):
        h = load_json(art / "logs" / f"{key}_history.json", None)
        if h:
            histories[key] = h
    benchmarks = ["mbpp", "humaneval"]
    model_results: dict[str, dict[str, Any]] = {}
    for kind in ("ncm", "ar", "diffusion", "diffusion_teacher", "teacher"):
        for bench in benchmarks:
            obj = load_json(md / f"{kind}_{bench}.json", None)
            if obj:
                model_results[f"{kind}_{bench}"] = obj
    retries: dict[str, Any] = {}
    for key in list(model_results.keys()):
        kind = key.rsplit("_", 1)[0]
        bench = key.rsplit("_", 1)[1]
        obj = load_json(md / f"retry_{kind}_{bench}.json", None)
        if obj:
            retries[f"{kind}_{bench}"] = obj
    sweep: dict[str, dict[int, Any]] = {}
    for bench in benchmarks:
        for st in (1, 2, 3, 4, 6, 8, 12, 16, 32):
            obj = load_json(md / f"diffusion_steps{st}_{bench}.json", None)
            if obj:
                sweep.setdefault(bench, {})[st] = obj
    return {
        "tokenizer_codec": tok_codec,
        "training": training,
        "histories": histories,
        "model_results": model_results,
        "retries": retries,
        "sweep": sweep,
        "stats": load_json(P["processed"] / "stats.json", {}) or {},
        "leakage": load_json(P["processed"] / "leakage_report.json", {}) or {},
    }


def _mean_pass(model_results: dict[str, Any], kind: str, key: str = "pass@1") -> float | None:
    vals = [model_results[f"{kind}_{b}"][key] for b in ("mbpp", "humaneval") if f"{kind}_{b}" in model_results]
    if not vals:
        return None
    return sum(vals) / len(vals)


def build_tables(inp: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    md = inp["model_results"]
    training = inp["training"]
    rows = []
    for kind in ("ncm", "ar", "diffusion", "diffusion_teacher", "teacher"):
        if not any(k.startswith(kind + "_") for k in md):
            continue
        tr = training.get(kind if kind != "teacher" else "diffusion_teacher", {})
        mb = md.get(f"{kind}_mbpp", {})
        he = md.get(f"{kind}_humaneval", {})
        rows.append(
            {
                "model": kind,
                "label": MODEL_LABELS.get(kind, kind),
                "params": tr.get("params_trainable"),
                "optimizer_steps": tr.get("optimizer_steps"),
                "train_seconds": tr.get("train_seconds"),
                "seconds_per_step": tr.get("seconds_per_step"),
                "peak_cuda_mb": tr.get("peak_cuda_memory_mb"),
                "mbpp_pass@1": mb.get("pass@1"),
                "humaneval_pass@1": he.get("pass@1"),
                "mean_pass@1": _mean_pass(md, kind),
                "mbpp_parse_rate": mb.get("parse_rate"),
                "mbpp_syntax_valid": mb.get("syntax_valid_rate"),
                "humaneval_parse_rate": he.get("parse_rate"),
                "mbpp_junk_share": mb.get("junk_share"),
                "humaneval_junk_share": he.get("junk_share"),
                "humaneval_syntax_valid": he.get("syntax_valid_rate"),
                "mean_parse_rate": _mean_pass(md, kind, "parse_rate"),
                "mean_syntax_valid": _mean_pass(md, kind, "syntax_valid_rate"),
                "mean_junk_share": _mean_pass(md, kind, "junk_share"),
                "mean_steps_per_answer": _mean_pass(md, kind, "steps_per_answer"),
                "mean_seconds_per_answer": _mean_pass(md, kind, "seconds_per_answer"),
                "mean_latency_batch1_median": _mean_pass(md, kind, "latency_batch1_seconds_median"),
            }
        )
    models_df = pd.DataFrame(rows)

    ret_rows = []
    for key, r in inp["retries"].items():
        kind, bench = key.rsplit("_", 1)
        ret_rows.append(
            {
                "model": kind,
                "label": MODEL_LABELS.get(kind, kind),
                "benchmark": bench,
                "examples": r.get("examples"),
                "first_attempt_pass@1": r.get("first_attempt_pass@1"),
                "solved_rate": r.get("solved_rate"),
                "extra_solved": r.get("extra_solved"),
                "mean_attempts": r.get("mean_attempts"),
                "mean_attempts_solved": r.get("mean_attempts_solved"),
                "cumulative_steps_per_answer": r.get("cumulative_steps_per_answer"),
                "cumulative_seconds_per_answer": r.get("cumulative_seconds_per_answer"),
                "final_syntax_valid_rate": r.get("final_syntax_valid_rate"),
                "max_retries": r.get("max_retries"),
            }
        )
    retries_df = pd.DataFrame(ret_rows)

    sw_rows = []
    for bench, by_steps in inp["sweep"].items():
        for st, obj in sorted(by_steps.items()):
            sw_rows.append(
                {
                    "benchmark": bench,
                    "diffusion_steps": st,
                    "pass@1": obj.get("pass@1"),
                    "parse_rate": obj.get("parse_rate"),
                    "syntax_valid_rate": obj.get("syntax_valid_rate"),
                    "junk_share": obj.get("junk_share"),
                    "seconds_per_answer": obj.get("seconds_per_answer"),
                }
            )
    sweep_df = pd.DataFrame(sw_rows)

    tc = inp["tokenizer_codec"]
    tk = tc.get("tokenizer", {})
    codec = tc.get("codec", {})
    trows = [
        {"item": "tokenizer_vocab_size", "value": tk.get("vocab_size")},
        {"item": "tokenizer_val_exact_roundtrip", "value": tk.get("val_exact_roundtrip")},
        {"item": "tokenizer_chars_per_token_val", "value": tk.get("chars_per_token_val")},
        {"item": "codec_val_exact_match_full_level", "value": codec.get("val_exact_match_full_level")},
        {"item": "codec_val_token_accuracy_full_level", "value": codec.get("val_token_accuracy_full_level")},
    ]
    for lv in codec.get("levels", []):
        trows.append(
            {
                "item": f"codec_level{lv['level']}_res{lv['resolution']}_token_accuracy",
                "value": lv.get("token_accuracy"),
            }
        )
        trows.append(
            {
                "item": f"codec_level{lv['level']}_res{lv['resolution']}_codebook_utilization",
                "value": lv.get("utilization"),
            }
        )
    tc_df = pd.DataFrame(trows)
    return models_df, retries_df, sweep_df, tc_df


def make_plots(inp: dict[str, Any], out_dir: Path) -> list[str]:
    figs: list[str] = []
    plt.rcParams.update({"figure.dpi": 120, "axes.grid": True, "grid.alpha": 0.3})
    hist = inp["histories"]

    # 1) Training curves
    if hist:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for key, label in (("codec", "VQ-VAE codec"), ("ncm", "NCM"), ("ar", "AR"), ("diffusion", "Distilled diffusion")):
            h = hist.get(key)
            if not h:
                continue
            steps = [r.get("step", r.get("total_step", i + 1)) for i, r in enumerate(h)]
            losses = [r.get("loss") for r in h]
            axes[0].plot(steps, losses, label=label, linewidth=1.3)
            ax = axes[1]
            if key == "codec":
                pts = [(r["step"], r["val_loss"]) for r in h if "val_loss" in r]
                if pts:
                    ax.plot(*zip(*pts), marker="o", ms=3, label="codec val loss")
            elif key == "ncm":
                pts = [(r["step"], r["val_loss"]) for r in h if "val_loss" in r]
                if pts:
                    ax.plot(*zip(*pts), marker="o", ms=3, label="NCM val loss")
            elif key == "ar":
                pts = [(r["step"], r["val_loss"]) for r in h if "val_loss" in r]
                if pts:
                    ax.plot(*zip(*pts), marker="o", ms=3, label="AR val loss")
            elif key == "diffusion":
                pts = [(r["total_step"], r["val_mdlm_loss"]) for r in h if "val_mdlm_loss" in r]
                if pts:
                    ax.plot(*zip(*pts), marker="o", ms=3, label="Distilled val MDLM loss")
        axes[0].set_title("Training loss (per optimizer step)")
        axes[0].set_xlabel("optimizer step")
        axes[0].set_ylabel("loss")
        axes[0].legend(fontsize=8)
        axes[1].set_title("Validation loss")
        axes[1].set_xlabel("optimizer step")
        axes[1].set_ylabel("loss (note: objectives differ)")
        axes[1].legend(fontsize=8)
        fig.tight_layout()
        p = out_dir / "training_curves.png"
        fig.savefig(p)
        plt.close(fig)
        figs.append(str(p))

    # 2) Pass@1 bars
    md = inp["model_results"]
    kinds = [k for k in ("ncm", "ar", "diffusion", "diffusion_teacher") if f"{k}_mbpp" in md or f"{k}_humaneval" in md]
    if kinds:
        benches = ["mbpp", "humaneval"]
        fig, ax = plt.subplots(figsize=(9, 4))
        width = 0.8 / (len(benches) + 1)
        x = range(len(kinds))
        for j, bench in enumerate(benches):
            vals = [md.get(f"{k}_{bench}", {}).get("pass@1", 0.0) * 100 for k in kinds]
            ax.bar([i + j * width for i in x], vals, width=width, label=BENCH_LABELS[bench])
        mean_vals = [_mean_pass(md, k) or 0.0 for k in kinds]
        ax.bar([i + len(benches) * width for i in x], [v * 100 for v in mean_vals], width=width, label="Mean")
        ax.set_xticks([i + 1.5 * width for i in x])
        ax.set_xticklabels([MODEL_LABELS.get(k, k) for k in kinds], fontsize=8)
        ax.set_ylabel("pass@1 (%)")
        ax.set_title("Unit-test pass@1 (greedy, batch generation)")
        ax.legend(fontsize=8)
        for i in x:
            for j in range(len(benches) + 1):
                v = (md.get(f"{kinds[i]}_{benches[j]}", {}).get("pass@1", 0.0) if j < len(benches) else mean_vals[i]) * 100
                ax.text(i + j * width, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7)
        ax.margins(y=0.12)
        p = out_dir / "pass_at_1.png"
        fig.savefig(p, bbox_inches="tight")
        plt.close(fig)
        figs.append(str(p))

    # 3) Cost vs accuracy (mean over benchmarks where available)
    pts: list[dict[str, Any]] = []
    for kind in ("ncm", "ar", "diffusion", "diffusion_teacher"):
        mp = _mean_pass(md, kind)
        if mp is None:
            continue
        ms = _mean_pass(md, kind, "seconds_per_answer")
        mst = _mean_pass(md, kind, "steps_per_answer")
        pts.append({"label": MODEL_LABELS.get(kind, kind), "pass": mp, "steps": mst, "seconds": ms, "marker": "o"})
    for kind, r in inp["retries"].items():
        pass
    # Retry: mean across benchmarks
    ret_by_kind: dict[str, list[Any]] = {}
    for key, r in inp["retries"].items():
        ret_by_kind.setdefault(key.rsplit("_", 1)[0], []).append(r)
    for kind, rs in ret_by_kind.items():
        pts.append(
            {
                "label": MODEL_LABELS.get(kind, kind) + " + retry",
                "pass": sum(x["solved_rate"] for x in rs) / len(rs),
                "steps": sum(x["cumulative_steps_per_answer"] for x in rs) / len(rs),
                "seconds": sum(x["cumulative_seconds_per_answer"] for x in rs) / len(rs),
                "marker": "s",
            }
        )
    sw_mean: dict[int, dict[str, list[float]]] = {}
    for bench, by_st in inp["sweep"].items():
        for st, obj in by_st.items():
            d = sw_mean.setdefault(st, {"pass": [], "sec": []})
            d["pass"].append(obj.get("pass@1", 0.0))
            d["sec"].append(obj.get("seconds_per_answer", 0.0))
    if len(sw_mean) > 1:
        for st in sorted(sw_mean):
            d = sw_mean[st]
            pts.append(
                {
                    "label": f"diffusion {st}-step",
                    "pass": sum(d["pass"]) / len(d["pass"]),
                    "steps": float(st),
                    "seconds": sum(d["sec"]) / len(d["sec"]),
                    "marker": ".",
                }
            )
    if pts:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for pt in pts:
            if pt["steps"] is not None and pt["seconds"] is not None:
                axes[0].scatter(pt["steps"], pt["pass"] * 100, marker=pt["marker"], s=55)
                axes[0].annotate(pt["label"], (pt["steps"], pt["pass"] * 100), fontsize=6, xytext=(3, 3), textcoords="offset points")
                axes[1].scatter(pt["seconds"], pt["pass"] * 100, marker=pt["marker"], s=55)
                axes[1].annotate(pt["label"], (pt["seconds"], pt["pass"] * 100), fontsize=6, xytext=(3, 3), textcoords="offset points")
        axes[0].set_xlabel("network evaluations / answer")
        axes[0].set_ylabel("mean pass@1 (%)")
        axes[0].set_title("Accuracy vs steps per answer")
        axes[1].set_xlabel("seconds / answer (batched)")
        axes[1].set_ylabel("mean pass@1 (%)")
        axes[1].set_title("Accuracy vs wall-clock seconds per answer")
        # Annotations near the plot edges can defeat tight_layout; use tight bbox on save.
        p = out_dir / "cost_vs_accuracy.png"
        fig.savefig(p, bbox_inches="tight")
        plt.close(fig)
        figs.append(str(p))

    # 4) Codec hierarchy
    levels = inp["tokenizer_codec"].get("codec", {}).get("levels", [])
    if levels:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        res = [lv["resolution"] for lv in levels]
        axes[0].plot(res, [lv.get("token_accuracy", 0) for lv in levels], marker="o")
        axes[0].set_xlabel("level resolution (tokens)")
        axes[0].set_ylabel("greedy token accuracy")
        axes[0].set_title("Codec partial reconstruction by hierarchy level")
        axes[1].bar([str(r) for r in res], [lv.get("utilization", 0) for lv in levels])
        axes[1].set_xlabel("level resolution")
        axes[1].set_ylabel("codebook utilization")
        axes[1].set_title("Codebook utilization per level (val)")
        fig.tight_layout()
        p = out_dir / "codec_hierarchy.png"
        fig.savefig(p)
        plt.close(fig)
        figs.append(str(p))
    return figs


def generate_report(cfg: dict[str, Any]) -> dict[str, Any]:
    P = paths(cfg)
    out_dir = ensure_dir(P["results"] / "report")
    md_dir = ensure_dir(P["results"] / "metrics")
    inp = collect_inputs(cfg)
    models_df, retries_df, sweep_df, tc_df = build_tables(inp)
    for name, df in (("models", models_df), ("retries", retries_df), ("diffusion_sweep", sweep_df), ("tokenizer_codec", tc_df)):
        df.to_csv(md_dir / f"{name}.csv", index=False)
    figs = make_plots(inp, out_dir)

    lines: list[str] = []
    lines.append("# NCM for Python Code Generation - Results Summary\n")
    cfg_name = Path(cfg.get("_config_path", "config")).name
    lines.append(f"Config: `{cfg_name}`. All numbers below are generated automatically by `python -m ncm_codegen.cli report` from the JSON/CSV artifacts in `results/metrics/`.\n")
    lines.append(
        "> **PILOT RUN - NOT A RESEARCH RESULT.** The saved diffusion checkpoints were trained with a padding-inclusive MDLM loss, so their outputs are dominated by junk; older diffusion syntax-valid and step-sweep numbers were an evaluator artifact and have been withdrawn. `syntax-valid` below is strict: the program must compile and define the requested entry point with a real body. `junk share` is the fraction failing that check; `parse rate` is the fraction that merely compiles in execution context.\n"
    )

    lines.append("## 1. Data, tokenizer, and codec\n")
    st = inp.get("stats", {})
    lk = inp.get("leakage", {})
    if st:
        lines.append(
            f"- CodeParrot-clean files fetched: **{st.get('files_fetched')}**; extracted candidate functions: "
            f"**{lk.get('stats', {}).get('extracted')}**; kept after dedup + leakage filter: **{st.get('candidates_after_filters')}**; "
            f"train / val: **{st.get('train')} / {st.get('val')}**.\n"
        )
        lst = lk.get("stats", {})
        lines.append(
            f"- Leakage filter (`ngram={lk.get('ngram_size')}`, long-line, exact): removed **{lst.get('leaked', 0)}** functions "
            f"({lk.get('leak_reason_counts', {})}); duplicates removed: **{lst.get('duplicate', 0)}**.\n"
        )
        if "docstring_fraction_train" in st:
            lines.append(f"- Fraction of train targets with a real docstring: {st['docstring_fraction_train']:.2%} (others get a synthesized one-line docstring).\n")
    tc = inp["tokenizer_codec"]
    tk = tc.get("tokenizer", {})
    if tk:
        lines.append(
            f"- Byte-level BPE tokenizer: vocab **{tk.get('vocab_size')}**, validation exact round-trip **{tk.get('val_exact_roundtrip', 0):.2%}** "
            f"({tk.get('val_exact_roundtrip_count')}/{tk.get('val_examples')}), {tk.get('chars_per_token_val', 0):.2f} chars/token.\n"
        )
    if "codec" in tc and tc["codec"].get("levels"):
        c = tc["codec"]
        lines.append(
            f"- VQ-VAE codec ({len(c['levels'])}-level hierarchy): validation exact reconstruction at the full level "
            f"**{c.get('val_exact_match_full_level', 0):.2%}**, greedy token accuracy **{c.get('val_token_accuracy_full_level', 0):.2%}**.\n"
        )
        lines.append(_md_table(
            ["level", "resolution", "unique codes", "utilization", "greedy token accuracy"],
            [[lv["level"], lv["resolution"], lv["unique_codes"], _fmt(lv["utilization"]), _fmt(lv["token_accuracy"])] for lv in c["levels"]],
        ))
    else:
        lines.append("- Random codec levels:\n")
        lines.append(_md_table(["item", "value"], [[r["item"], _fmt(r["value"], 4)] for r in tc_df.to_dict("records")]))
    lines.append("")

    lines.append("## 2. Training cost (same optimizer-step budget per generator)\n")
    tr_rows = []
    for key, (_, label) in TRAIN_FILES.items():
        t = inp["training"].get(key)
        if not t:
            continue
        val = t.get("val_token_acc", t.get("val_level_acc_mean", t.get("val_mask_acc")))
        val_name = "val_token_acc" if "val_token_acc" in t else ("val_mean_level_acc" if "val_level_acc_mean" in t else "val_mask_acc")
        tr_rows.append(
            [
                label,
                f"{t.get('params_trainable', 0):,}",
                t.get("optimizer_steps"),
                _fmt(t.get("train_seconds"), 1),
                _fmt(t.get("seconds_per_step"), 4),
                _fmt(t.get("peak_cuda_memory_mb"), 0),
                f"{val_name}={_fmt(val)}" if val is not None else "-",
            ]
        )
    if "diffusion_teacher" in inp["training"] and "diffusion" in inp["training"]:
        t = inp["training"]["diffusion"]
        tr_rows.append(
            [
                "  of which MDLM teacher stage",
                f"{t.get('params_trainable', 0):,}",
                t.get("teacher_steps"),
                _fmt(t.get("teacher_train_seconds"), 1),
                "-",
                "-",
                f"val_mask_acc={_fmt(t.get('teacher_val_mask_acc'))}",
            ]
        )
        tr_rows.append(
            [
                "  of which distillation stage",
                f"{t.get('params_trainable', 0):,}",
                t.get("student_steps"),
                _fmt(t.get("student_train_seconds"), 1),
                "-",
                "-",
                f"val_mask_acc={_fmt(t.get('val_mask_acc'))}",
            ]
        )
    lines.append(_md_table(["model", "trainable params", "optimizer steps", "train seconds", "sec/step", "peak GPU MB", "final val metric"], tr_rows))
    lines.append("")
    if "diffusion" in inp["training"]:
        t = inp["training"]["diffusion"]
        lines.append(
            f"- Distilled masked-diffusion baseline: MDLM teacher for {t.get('teacher_steps')} steps ({t.get('teacher_fraction', 0):.0%} of budget), "
            f"then progressive-distillation student for {t.get('student_steps')} steps; distillation sampled steps from {t.get('distill_steps')}.\n"
        )
        lines.append(
            "- **Pilot note:** the saved diffusion checkpoints and training logs predate the padding-loss fix; "
            "their logged `val_mask_acc` included padded positions and is not a cleaned-objective metric.\n"
        )
    lines.append("")

    lines.append("## 3. Main comparison (greedy decoding, unit-test pass@1)\n")
    if len(models_df):
        rows = []
        for r in models_df.to_dict("records"):
            rows.append(
                [
                    r["label"],
                    r["params"] and f"{int(r['params']):,}",
                    _fmt(r["train_seconds"], 1),
                    _fmt(r["mbpp_pass@1"]),
                    _fmt(r["humaneval_pass@1"]),
                    _fmt(r["mean_pass@1"]),
                    _fmt(r["mean_parse_rate"]),
                    _fmt(r["mean_syntax_valid"]),
                    _fmt(r["mean_junk_share"]),
                    _fmt(r["mean_steps_per_answer"], 2),
                    _fmt(r["mean_seconds_per_answer"]),
                    _fmt(r["mean_latency_batch1_median"]),
                ]
            )
        lines.append(_md_table(
            ["model", "params", "train s", "MBPP pass@1", "HumanEval pass@1", "Mean pass@1", "Mean parse rate", "Mean syntax-valid (strict)", "Mean junk share", "Mean steps/answer", "Mean sec/answer (batched)", "Batch-1 median sec"],
            rows,
        ))
        lines.append("")
        lines.append("Per-benchmark details:\n")
        det = []
        for kind, label in MODEL_LABELS.items():
            for bench in ("mbpp", "humaneval"):
                r = inp["model_results"].get(f"{kind}_{bench}")
                if not r:
                    continue
                det.append(
                    [
                        label,
                        bench,
                        r.get("examples"),
                        _fmt(r.get("pass@1")),
                        _fmt(r.get("parse_rate")),
                        _fmt(r.get("syntax_valid_rate")),
                        _fmt(r.get("junk_share")),
                        _fmt(r.get("fallback_used_rate")),
                        _fmt(r.get("empty_output_rate")),
                        _fmt(r.get("steps_per_answer"), 2),
                        _fmt(r.get("seconds_per_answer")),
                        _fmt(r.get("latency_batch1_seconds_median")),
                        ", ".join(f"{k}:{v}" for k, v in list((r.get("failures_by_type") or {}).items())[:4]) or "-",
                    ]
                )
        lines.append(_md_table(["model", "benchmark", "n", "pass@1", "parse rate", "syntax-valid (strict)", "junk share", "fallback", "empty", "steps/ans", "sec/ans", "batch-1 median s", "top failure types"], det))
        lines.append("")
    else:
        lines.append("_No evaluation results yet._\n")

    if len(sweep_df):
        lines.append("### Diffusion step sweep (distilled student; pilot data, withdrawn from claims)\n")
        rows = [[r["benchmark"], int(r["diffusion_steps"]), _fmt(r["pass@1"]), _fmt(r.get("parse_rate")), _fmt(r["syntax_valid_rate"]), _fmt(r.get("junk_share")), _fmt(r["seconds_per_answer"])] for r in sweep_df.to_dict("records")]
        lines.append(_md_table(["benchmark", "steps", "pass@1", "parse rate", "syntax-valid (strict)", "junk share", "sec/answer"], rows))
        lines.append("")

    lines.append("## 4. Test-failure retry extension (oracle verifier)\n")
    if len(retries_df):
        lines.append(
            "Protocol: generate greedily; run unit tests; **only if the unit tests fail**, resample (temperature / top-k as configured) and test again, "
            "stopping at the first pass. The unit tests act as an oracle verifier, so this is an upper bound for a deployable retry loop that can execute tests.\n"
        )
        rows = []
        for r in retries_df.to_dict("records"):
            rows.append(
                [
                    r["label"],
                    r["benchmark"],
                    r["max_retries"],
                    _fmt(r["first_attempt_pass@1"]),
                    _fmt(r["solved_rate"]),
                    r["extra_solved"],
                    _fmt(r["mean_attempts"], 2),
                    _fmt(r["cumulative_steps_per_answer"], 2),
                    _fmt(r["cumulative_seconds_per_answer"]),
                    _fmt(r["final_syntax_valid_rate"]),
                ]
            )
        lines.append(_md_table(
            ["model", "benchmark", "max retries", "first-attempt pass@1", "solved rate (with retry)", "extra solved", "mean attempts", "cumulative steps/ans", "cumulative sec/ans", "final syntax-valid"],
            rows,
        ))
        lines.append("")
    else:
        lines.append("_No retry results yet._\n")

    lines.append("## 5. Figures\n")
    for f in figs:
        lines.append(f"![{Path(f).stem}](report/{Path(f).name})\n")

    lines.append("## 6. Artifacts\n")
    lines.append("- `artifacts/checkpoints/`: `codec.pt`, `ncm.pt`, `ar.pt`, `diffusion.pt`, `diffusion_teacher.pt`")
    lines.append("- `artifacts/logs/`: per-step training histories")
    lines.append("- `results/generations/`: raw model generations per benchmark")
    lines.append("- `results/generations_retry/`: per-example retry records")
    lines.append("- `results/metrics/`: JSON + CSV metrics (`models.csv`, `retries.csv`, `diffusion_sweep.csv`, `tokenizer_codec.csv`, `summary.json`)")
    lines.append("- `results/report/`: figures\n")

    summary_md = P["results"] / "summary.md"
    summary_md.write_text("\n".join(lines), encoding="utf-8")
    log(f"[report] wrote {summary_md}, CSVs -> {md_dir}, figures -> {out_dir}")
    return {"summary_md": str(summary_md), "figures": figs, "models": models_df.to_dict("records") if len(models_df) else []}
