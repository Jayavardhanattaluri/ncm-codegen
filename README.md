# NCM for Python Code Generation (minor project)

A small, reproducible implementation of the abstract **"Next-Concept Modeling for Fast Python Code Generation: A Coarse-to-Fine Parallel Transformer Compared with Autoregressive and Diffusion Models"** (BVRIT CSBS, Batch 11). It adapts Next-Concept Modeling (NCM) from [HazyResearch/ncm](https://github.com/HazyResearch/ncm) to Python code and compares three matched generators on **CodeParrot-clean**, evaluated with unit tests on **MBPP** and **HumanEval**:

1. **NCM (ours)** – a multiscale residual VQ-VAE codec turns a Python function into 8 coarse-to-fine code levels; an NCM transformer predicts all levels coarsely-to-finely in **K = 8 parallel network evaluations**, then the frozen codec decoder reconstructs tokens.
2. **AR baseline** – a causal decoder-only transformer trained on the same tokenized data, generating one token at a time.
3. **DUO-style diffusion baseline** – a masked diffusion LM (MDLM) teacher (60% of the step budget) followed by a progressive-distillation student (40%), sampled with a few denoising steps.

Everything runs on a laptop with a 6 GB GPU (RTX 2060 in this workspace); a tiny CPU-friendly `configs/smoke.yaml` is included for testing.

**Latest results** are written to [`results/summary.md`](results/summary.md) with CSV tables in `results/metrics/` and figures in `results/report/`. Headline numbers from the latest laptop run are summarized at the bottom of this file.

---

## 1. Quick start

Public repository: **https://github.com/Jayavardhanattaluri/ncm-codegen**

```powershell
# Clone the public repository (prepared data, checkpoints, and results are included)
git clone https://github.com/Jayavardhanattaluri/ncm-codegen.git
cd ncm-codegen

python -m venv .venv

# On the RTX 2060 laptop (CUDA 13.0):
.venv\Scripts\python.exe -m pip install "torch==2.12.0+cu130" --index-url https://download.pytorch.org/whl/cu130
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip install -e . --no-deps

# Full laptop pipeline (data -> tokenizer -> codec -> NCM/AR/DUO -> eval -> report)
.venv\Scripts\python.exe -m ncm_codegen.cli run-all --config configs/laptop.yaml --device cuda

# Tiny end-to-end smoke run (fetches 14 CodeParrot files; ~30 s on CUDA)
.venv\Scripts\python.exe -m ncm_codegen.cli run-all --config configs/smoke.yaml --device cuda

# Unit + integration tests
.venv\Scripts\python.exe -m pytest
```

> **Prepared assets are included in this repository.** The 5,000-row CodeParrot-clean sample (`data/raw/`), processed train/val and MBPP/HumanEval files (`data/processed/`), tokenizer, all five checkpoints (`artifacts/checkpoints/`), training logs, and the full laptop generations/metrics/figures are committed so others can inspect or reproduce the study without downloading or retraining. After installing the environment, a fast path from a fresh clone is:
>
> ```powershell
> .venv\Scripts\python.exe -m ncm_codegen.cli evaluate --config configs/laptop.yaml --device cuda --models ncm,ar,diffusion,diffusion_teacher --benchmarks mbpp,humaneval
> .venv\Scripts\python.exe -m ncm_codegen.cli report --config configs/laptop.yaml
> ```
>
> `third_party/ncm/` is a vendored snapshot of [HazyResearch/ncm](https://github.com/HazyResearch/ncm) at commit `d1acbf2` (MIT), kept for attribution/reference; the project does not import it.

> **Dependency note:** `tokenizers` is pinned to `>=0.20,<1.0`. The 1.x release removed the `trainers` / `ByteLevel` training APIs this project uses. `requests` is required for the datasets-server downloader.

Individual stages are also available as subcommands (all accept `--config` and `--device`):

| Command | What it does |
| --- | --- |
| `prepare-data` | Downloads MBPP/HumanEval + CodeParrot-clean rows, extracts functions, removes duplicates & benchmark leakage, writes train/val + `leakage_report.json` |
| `train-tokenizer` | Trains ByteLevel BPE and records exact round-trip trial metrics |
| `train-codec` | Trains the multiscale residual VQ-VAE |
| `train-ncm` | Encodes targets into codes with the frozen codec, trains NCM |
| `train-ar` | Trains the matched causal AR baseline |
| `train-diffusion` | Trains MDLM teacher then DUO-style progressive-distillation student |
| `evaluate` | Greedy generation, syntax + unit-test evaluation, latency/steps, diffusion step sweep, and test-failure retry extension |
| `metrics` | Recomputes tokenizer round-trip / codec hierarchy metrics only |
| `report` | Builds `results/summary.md`, CSV tables and figures |

Example of evaluating only some models or disabling retry/sweep:

```powershell
.venv\Scripts\python.exe -m ncm_codegen.cli evaluate --config configs/laptop.yaml --device cuda `
  --models ncm,ar,diffusion,diffusion_teacher --benchmarks mbpp,humaneval
```

---

## 2. Method and design decisions

### 2.1 Data (`ncm_codegen/data.py`)

- **Training data:** 5,000 files fetched from `codeparrot/codeparrot-clean` through the HuggingFace datasets-server rows API (no multi-GB download). Top-level, non-decorated `def` functions are extracted with `ast`: 8,758 candidate functions, 207 duplicates and 453 leakage-flagged functions removed, leaving 8,098 unique clean functions (4,000 train / 200 val sampled; 2,551 / 130 remain after the `target_len=192` filter).
- **Prompt → target format:** prompt = `def signature(...):` plus docstring (the docstring is synthesized when the source function has none); target = full function source (header + docstring + body) followed by EOS. This mirrors the signature+docstring format used for MBPP/HumanEval prompts and lets a generator emit a complete, runnable function.
- **Length filtering:** after BPE tokenization, targets longer than `target_len - 1` tokens (leaving room for EOS) are discarded; prompts are truncated to `prompt_len` and padded.
- **Leakage removal (unit-test correctness):** a training function is discarded if its normalized token stream shares *any* 8-gram, any normalized line of length ≥ 24, or its normalized code matches **any** MBPP/HumanEval canonical solution, test code, or HumanEval official prompt. The filter is conservative and removes benchmark-adjacent code; removal counts and examples are written to `data/processed/leakage_report.json`. `tests/test_data_leakage.py` re-checks the processed train/val split against the benchmark fingerprints when data exists.
- **Benchmarks:** MBPP (974 tasks) and HumanEval (164 tasks) from the official google-research / openai repositories.

### 2.2 Tokenizer (`ncm_codegen/tokenizer.py`)

Byte-level BPE with three special tokens (`EOS=0`, `PAD=1`, `MASK=2`), trained for up to 4,096 tokens on the training functions. Byte-level BPE is lossless for valid UTF-8, so the "tokenizer trial → near-exact reconstruction" phase is measured as validation encode→decode exact-match (`trial.json`). No reserved padding tokens are added when the corpus yields fewer merges than the requested cap; models use the actual vocabulary size.

### 2.3 Multiscale residual VQ-VAE codec (`ncm_codegen/vqvae.py`)

Adapted from the MIT-licensed upstream `models/vae.py` / `models/quant.py` (Hydra/OmegaConf removed). A token encoder maps `L=192` tokens to `z ∈ R^{192×128}`; residual vector quantization at resolutions `[6, 12, 24, 48, 72, 96, 144, 192]` produces 8 code levels (codebook 512, EMA codebook updates, straight-through estimator, small residual conv `phi_k`). Training combines token cross-entropy (padding ignored) with commitment/VQ losses and **nested dropout** (with probability 0.5, decode only a random coarse prefix of ≥ 2 levels). The evaluation hierarchy reports greedy token accuracy after each level and codebook utilization per level.

### 2.4 NCM transformer (`ncm_codegen/ncm.py`)

- **Frozen codec encoder** embeds the prompt (prefix-LM style, padded prompt positions masked out; token 0 kept visible to avoid all-masked softmax).
- **Level 0** is predicted from learned queries of length `l_1 = 6`.
- **Level k > 0** receives the cumulative codec reconstruction `ẑ` of levels `< k`, area-resized to `l_k`, and predicts all `l_k` codes of that level in parallel.
- **Block-diagonal attention** (prefix bidirectional + each level block attends to prefix and itself only) lets one training forward predict all levels without later blocks seeing other target blocks.
- **Training:** conditioning codes are corrupted by replacing codes with random same-level codes at a mean rate of 0.3, linearly decreasing across levels (last level never corrupted); clean target codes are predicted with cross-entropy. `loss_alpha=0` weights levels by length (per-code average); `loss_alpha=1` would average per-level losses.
- **Generation:** 8 sequential level calls (K NFE) then the frozen codec decoder produces token logits in one call.

### 2.5 Baselines (`ncm_codegen/baselines.py`)

- **AR:** decoder-only causal transformer with tied input/output embeddings, prompt+target context length `128+192=320`, next-token cross-entropy ignoring padding. Generation is greedy with a per-layer KV cache (prompt prefill then one token per step; NFE = tokens generated until EOS). The cache path is verified against a full-prefix forward in `tests/test_baselines.py`.
- **Diffusion / DUO-style:** masked diffusion LM (MDLM-style masked-token cross-entropy with `1/t` weighting, prefix visible, target fully bidirectional). **Teacher stage:** 660 steps (60% of 1100). **Student stage:** initialized from the teacher, 440 steps of progressive distillation — the teacher runs `k-1` deterministic confidence-unmasking steps (`k` sampled from `{2,4,8}`), then the student is trained to match the teacher's soft distribution on the still-masked positions. The student checkpoint (`diffusion.pt`) is the evaluated DUO-style baseline; the un-distilled teacher is also evaluated. Sampling uses confidence-based parallel unmasking in a fixed number of steps; the step sweep `{1,2,4,8,16}` gives a cost/accuracy curve.

### 2.6 Matched budget

| | NCM | AR | DUO diffusion |
| --- | --- | --- | --- |
| Parameters (trainable, laptop config) | see report (~2.6M) | see report (~2.6M) | see report (~2.6M) |
| Optimizer steps | 1100 | 1100 | 1100 (660 teacher + 440 student) |
| Batch size / optimizer / schedule | 32 / AdamW lr 1e-3 / warmup 5% + cosine | same | same |
| Training data | same tokenized split: 2,551 train / 130 val functions kept after the `target_len=192` filter (of 4,000 / 200) | same | same |
| Eval decoding | greedy, batch 8 | greedy, batch 8 | greedy, batch 8, 8 steps (sweep 1–16) |

Training time, parameter count, peak CUDA memory, optimizer steps, and validation metrics are logged per model to `results/metrics/*_train.json` and `artifacts/logs/*_history.json`.

### 2.7 Evaluation (`ncm_codegen/evaluate.py`, `ncm_codegen/generation.py`)

- **Unit-test execution:** each generated program is run in a fresh subprocess (`python -I -c program`) in a temporary directory with a per-test timeout (default 5 s). MBPP test imports are prepended; HumanEval official imports are prepended. If the generated code does not define the benchmark's entry point (e.g. only a body was emitted), the harness falls back to `official_prompt + generated` (or the MBPP prompt + generated) and records `fallback_used`.
- **Syntax validity:** `ast.parse` on the complete program in its execution context (standalone generated function, or prompt + completion when the fallback applies).
- **Metrics:** unit-test `pass@1` (primary correctness), syntax-valid rate, network evaluations (steps) per answer, batched wall-clock seconds per answer (total batch generation time / batch size, CUDA-synchronized), and batch-size-1 median latency on a subset of prompts. Generation excludes unit-test execution time.
- **Retry extension (slide 10–11):** greedy first attempt → run unit tests → **only if unit tests fail**, resample (temperature 0.8, top-k 50) and re-test, up to 4 retries, stopping at the first pass. The unit tests are used as an oracle verifier, so this measures an upper bound for a deployment that can execute tests. Reported: first-attempt pass@1, solved rate, extra solved, mean attempts, cumulative steps and seconds per answer.

---

## 3. Project layout

```
ncm-codegen/
├── configs/
│   ├── laptop.yaml          # RTX 2060 run (5000 files, 8-level VQ-VAE, 1100 generator steps)
│   └── smoke.yaml           # tiny CPU/CUDA-friendly end-to-end run
├── ncm_codegen/
│   ├── cli.py               # subcommands: prepare-data, train-*, evaluate, metrics, report, run-all
│   ├── config.py            # YAML loading + project-root path resolution
│   ├── data.py              # CodeParrot/MBPP/HumanEval download, AST extraction, leakage filter
│   ├── tokenizer.py         # ByteLevel BPE wrapper with special tokens
│   ├── vqvae.py             # multiscale residual VQ-VAE (EMA, nested dropout, STE, residual convs)
│   ├── ncm.py               # NCM transformer (prefix-LM, level queries, block-diagonal mask, corruption)
│   ├── baselines.py         # AR transformer + MDLM/DUO diffusion model and distillation
│   ├── training.py          # tokenization, shared optimizer/schedule, training loops, checkpoints
│   ├── generation.py        # batched generation + timing wrappers
│   ├── evaluate.py          # syntax/unit-test harness, metrics, sweep, retry extension
│   ├── report.py            # markdown/CSV summary + matplotlib figures
│   └── utils.py             # seeding, device, JSON/JSONL IO, logging
├── tests/                   # 46 unit + integration tests (pytest)
├── third_party/ncm/         # untouched shallow clone of HazyResearch/ncm (reference only)
├── data/                    # downloaded raw + processed data (git-ignored)
├── artifacts/               # checkpoints + training logs (git-ignored)
└── results/                 # summary.md, metrics/*.json+csv, generations, report/*.png
```

---

## 4. Tests

```powershell
.venv\Scripts\python.exe -m pytest -q
```

Coverage includes:

- tokenizer special IDs, exact UTF-8 round-trip, fixed-length padding/truncation, save/load;
- VQ-VAE shapes, STE/encoder/decoder/phi gradients, EMA updates, nested-dropout truncation, code helpers, checkpoint round-trip;
- NCM block isolation (changing one level's input leaves other levels' logits unchanged), prefix-padding masking, corruption schedule, level-weighted loss, greedy determinism/K-step generation, checkpoint round-trip;
- AR causality, tied embeddings, padding-ignored loss, KV-cache/full-forward equivalence, generation; diffusion prefix padding mask, MDLM loss, parallel unmasking, intermediate states, distillation without teacher gradients and student updates, independent student clone, checkpoint round-trip;
- function extraction, leakage filter (exact / 8-gram / long-line / clean), tokenizer length-filtering, benchmark format sanity, real processed data leakage audit (skipped if data not prepared);
- unit-test executor pass/fail/syntax/fallback/timeout/aggregation/retry control flow;
- a full CPU end-to-end smoke pipeline test using synthetic data through the real CLI, checkpoints, evaluation and report.

---

## 5. Honest scope and limitations

- This is a **minor-project-scale** study: ~2.6M-parameter generators, 2,551 training functions after length filtering, ~1.1k optimizer steps each, trained from scratch on a single 6 GB laptop GPU. Absolute pass@1 on MBPP/HumanEval is **0.000 for all models** in this run, far below the paper's large-scale code models; the comparison is about matched-budget behavior of coarse-to-fine parallel NCM versus AR and few-step diffusion (steps, wall-clock, syntax validity, retry curve).
- The NCM loop is especially data/codec-hungry: at 68.18% codec token accuracy and 60.0% mean level accuracy, NCM's reconstructed programs were all syntactically invalid. The pipeline is correct end-to-end, but the “NCM writer outputs valid Python” phase is **not achieved** with this 900-step codec / 1,100-step NCM budget; scaling the codec and training data is the first thing to change in a follow-up.
- NCM generation always uses K = 8 network calls (plus one frozen codec decoder call); AR's steps depend on the generated length (up to 192); diffusion's steps are set by the sampler (primary result at 8 steps; 1–16 in the sweep).
- "DUO-style" is a compact MDLM-teacher + progressive-distillation-student approximation, not the full DUO codebase.
- The retry extension uses benchmark unit tests as an oracle verifier, which is stronger feedback than a typical user can provide; it is reported separately from pass@1.
- Generated code is executed in isolated subprocesses with a timeout, but not in an OS-level security sandbox. Only run trusted benchmarks/code.
- The prepared dataset, checkpoints, and laptop outputs are tracked in Git for convenience/reproducibility; only the local `.venv`, caches, and tiny smoke-run outputs are ignored. Rerunning `run-all` reproduces the prepared assets deterministically given the same seeds and remote dataset rows.

## 6. Latest laptop results

Full output from the RTX 2060 laptop run (`configs/laptop.yaml`; 5,000 CodeParrot-clean files, 2,551 train / 130 val functions after the 192-token filter, 8-level codec, 1,100 generator optimizer steps each). Every generator has ~2.6M trainable parameters and was trained on the same split:

| model | MBPP syntax-valid | HumanEval syntax-valid | Mean steps/answer | Mean sec/answer (batch 8) | Batch-1 median | Train time |
| --- | --- | --- | --- | --- | --- | --- |
| NCM (ours) | 0.0% | 0.0% | 8.0 | 0.009 s | 0.059 s | 1,283 s |
| AR baseline | 33.1% | 17.7% | 141.0 | 0.128 s | 0.926 s | 92.5 s |
| DUO diffusion (student) | 56.8% | 10.4% | 8.0 | 0.016 s | 0.052 s | 151.4 s |
| MDLM teacher | 54.3% | 11.0% | 8.0 | 0.016 s | 0.053 s | 52.0 s |

- **Unit-test pass@1 is 0.000 for every model on both benchmarks**, including the NCM retry extension (4 retries, 0 extra solves, 5.00 mean attempts, 40.0 cumulative steps/answer). At this minor-project scale and budget the models are not strong enough to solve MBPP/HumanEval tasks; the table therefore compares decoding steps, latency, syntax validity, and training cost rather than claiming task accuracy.
- **NCM did not reach the “valid Python” milestone in this run:** the tokenizer round-trips 100% of validation code, but the 900-step codec reconstructs validation targets at only **68.18% greedy token accuracy / 0% exact match**, and NCM's mean validation level accuracy is **60.0%**. Compounding errors across 8 predicted levels and the frozen decoder produced malformed text on every benchmark example (syntax-valid 0%, 974/974 and 164/164 syntax errors). A larger codec/NCM budget or exact-reconstruction codec is required for NCM to emit runnable functions; this is the main negative result of the run.
- AR needs ~123–160 tokens/answer; with a KV cache it is still ~8–14× slower per answer than the 8-step parallel methods. Diffusion syntax validity is non-monotonic in sampling steps (MBPP best at 4 steps, 75.4%; 8-step student 56.8%; 16 steps 43.9% is out-of-distribution for the `{2,4,8}` distillation schedule; HumanEval stays low throughout: 10.4% at 8 steps, 13.4% at 16 steps).
- **HumanEval prompt fix:** these HumanEval numbers were regenerated after fixing a signature-extraction bug that had truncated annotated parameters (details in §7). AR HumanEval syntax validity moved from 15.2% to 17.7%; pass@1 remained 0.000 for all models.

See [`results/summary.md`](results/summary.md) for the full tables, sweep, figures, and failure-type breakdowns. That file is regenerated from artifacts by `python -m ncm_codegen.cli report` — the summary file is the source of truth. All **46 tests pass** (`pytest` 33.9 s).

## 7. Manual inspection and result verification

You can inspect the trained NCM checkpoint and independently verify the reported predictions without trusting the saved metrics:

```powershell
# Inspect MBPP task 0 (id mbpp/1): re-score the saved generation and regenerate fresh from ncm.pt
.venv\Scripts\python.exe scripts\inspect_ncm.py --benchmark mbpp --index 0

# Inspect HumanEval task 0 (id humaneval/HumanEval/0)
.venv\Scripts\python.exe scripts\inspect_ncm.py --benchmark humaneval --index 0

# Only re-score the saved JSONL generation (no checkpoint loading / GPU needed)
.venv\Scripts\python.exe scripts\inspect_ncm.py --benchmark mbpp --index 0 --no-generate

# Pick a task by id
.venv\Scripts\python.exe scripts\inspect_ncm.py --benchmark humaneval --task-id humaneval/HumanEval/0
```

The script prints the benchmark prompt, the saved NCM generation from `results/generations/ncm_<benchmark>.jsonl` re-scored live with the unit-test harness, and a fresh greedy generation from `artifacts/checkpoints/ncm.pt` (with NFE, syntax validity, pass/fail, and whether the fresh greedy output is byte-identical to the saved one). Since NCM uses deterministic greedy decoding, the fresh generation should match the saved record exactly.

Other checks you can run directly:

```powershell
# Check checkpoint contents and training metadata
@'
import torch
p = torch.load("artifacts/checkpoints/ncm.pt", map_location="cpu", weights_only=False)
print(sorted(p.keys()), len(p["state_dict"]), "tensors")
print(p["config"])
print(p["extra"]["training"]["val_level_acc_mean"])
'@ | .venv\Scripts\python.exe -

# Recompute every metric/figure from saved generations (and confirm consistency)
.venv\Scripts\python.exe -m ncm_codegen.cli report --config configs/laptop.yaml

# Confirm HumanEval prompts have full annotated signatures
@'
import json, ast
rows = [json.loads(l) for l in open("data/processed/benchmarks/humaneval.jsonl", encoding="utf-8")]
print(rows[0]["signature"])
for r in rows: ast.parse(r["prompt"] + "    pass\n")
print(len(rows), "prompts parse")
'@ | .venv\Scripts\python.exe -
```

> **Benchmark bug fixed during manual inspection:** an earlier version extracted the HumanEval signature with `split(":", 1)`, which truncated annotated parameters (e.g. `def has_close_elements(numbers: List[float], threshold: float) -> bool:` became `def has_close_elements(numbers:`). The loader now extracts the full signature via AST, `tests/test_data_leakage.py` has a regression check, and all HumanEval results in this repository were regenerated with the corrected prompts. MBPP prompts and all training artifacts were unaffected.
