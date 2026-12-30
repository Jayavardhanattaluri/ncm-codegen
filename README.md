# NCM for Python Code Generation (minor project)

A small, reproducible implementation of the abstract **"Next-Concept Modeling for Fast Python Code Generation: A Coarse-to-Fine Parallel Transformer Compared with Autoregressive and Diffusion Models"** (BVRIT CSBS, Batch 11). It adapts Next-Concept Modeling (NCM) from [HazyResearch/ncm](https://github.com/HazyResearch/ncm) to Python code and compares three matched generators on **CodeParrot-clean**, evaluated with unit tests on **MBPP** and **HumanEval**:

1. **NCM (ours)** – a multiscale residual VQ-VAE codec turns a Python function into 8 coarse-to-fine code levels; an NCM transformer predicts all levels coarsely-to-finely in **K = 8 parallel network evaluations**, then the frozen codec decoder reconstructs tokens.
2. **AR baseline** – a causal decoder-only transformer trained on the same tokenized data, generating one token at a time.
3. **Distilled masked-diffusion baseline** – a masked diffusion LM (MDLM) teacher (60% of the step budget) followed by a progressive-distillation student (40%), sampled with a few denoising steps.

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

# Full laptop pipeline (data -> tokenizer -> codec -> NCM/AR/distilled diffusion -> eval -> report)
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
| `train-diffusion` | Trains MDLM teacher then progressive-distillation student (distilled masked diffusion) |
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

- **Training data:** 5,000 files fetched from `codeparrot/codeparrot-clean` through the HuggingFace datasets-server rows API (no multi-GB download). Top-level, non-decorated `def` functions are extracted with `ast`: 8,758 candidate functions, 207 duplicates and 454 leakage-flagged functions removed, leaving 8,097 unique clean functions (4,000 train / 200 val sampled; 2,593 / 124 remain after the `target_len=192` filter).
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
- **Distilled masked diffusion:** masked diffusion LM (MDLM-style masked-token cross-entropy with `1/t` weighting, prefix visible, target fully bidirectional). **Teacher stage:** 660 steps (60% of 1100). **Student stage:** initialized from the teacher, 440 steps of progressive distillation — the teacher runs `k-1` deterministic confidence-unmasking steps (`k` sampled from `{2,4,8}`), then the student is trained to match the teacher's soft distribution on the still-masked positions. The student checkpoint (`diffusion.pt`) is the evaluated distilled masked-diffusion baseline; the un-distilled teacher is also evaluated. Sampling uses confidence-based parallel unmasking in a fixed number of steps.
  - **Stage 1 padding fix (code only; saved checkpoints predate it):** target padding keys are now masked in attention alongside padded prompt keys; `mdlm_loss` and `distill_loss` ignore padded target positions in the cross-entropy/KL, `mask_acc`, and mean-mask statistics, while EOS remains a real target and decoding cuts at the first EOS. The saved pilot checkpoints and training logs were produced before this fix (`diffusion_train.json` still records its padding-inclusive `val_mask_acc`). The step sweep `{1,2,4,8,16}` is therefore a pilot artifact and is **not** used for any claim until the diffusion baseline is retrained with the fixed objective.

### 2.6 Matched budget

| | NCM | AR | Distilled masked diffusion |
| --- | --- | --- | --- |
| Parameters (trainable, laptop config) | see report (~2.6M) | see report (~2.6M) | see report (~2.6M) |
| Optimizer steps | 1100 | 1100 | 1100 (660 teacher + 440 student) |
| Batch size / optimizer / schedule | 32 / AdamW lr 1e-3 / warmup 5% + cosine | same | same |
| Training data | same tokenized split: 2,593 train / 124 val functions kept after the `target_len=192` filter (of 4,000 / 200) | same | same |
| Eval decoding | greedy, batch 8 | greedy, batch 8 | greedy, batch 8, 8 steps (sweep 1–16) |

Training time, parameter count, peak CUDA memory, optimizer steps, and validation metrics are logged per model to `results/metrics/*_train.json` and `artifacts/logs/*_history.json`.

### 2.7 Evaluation (`ncm_codegen/evaluate.py`, `ncm_codegen/generation.py`)

- **Unit-test execution:** each generated program is run in a fresh subprocess (`python -I -c program`) in a temporary directory with a per-test timeout (default 5 s). MBPP test imports are prepended; HumanEval official imports are prepended. If the generated code does not define the benchmark's entry point (e.g. only a body was emitted), the harness falls back to `official_prompt + generated` (or the MBPP prompt + generated) and records `fallback_used`.
- **Syntax validity (strict):** the complete program must compile in its execution context (full Python `compile`, so e.g. duplicate parameter names are rejected, not just `ast.parse`) **and** define the requested entry point with a real body (not only a docstring, `pass`, or `...`). This blocks the evaluator artifact where prompt fallback made junk continuations such as `def____` count as syntax-valid. Three rates are reported separately: `parse rate` (program merely compiles in execution context), strict `syntax-valid` rate, and `junk share` (fails the strict check). Body-only continuations that complete the prompt's function with a real body still count as valid.
- **Metrics:** unit-test `pass@1` (primary correctness), parse rate, strict syntax-valid rate, junk share, network evaluations (steps) per answer, batched wall-clock seconds per answer (total batch generation time / batch size, CUDA-synchronized), and batch-size-1 median latency on a subset of prompts. Generation excludes unit-test execution time.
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
│   ├── baselines.py         # AR transformer + MDLM distillation diffusion model
│   ├── training.py          # tokenization, shared optimizer/schedule, training loops, checkpoints
│   ├── generation.py        # batched generation + timing wrappers
│   ├── evaluate.py          # syntax/unit-test harness, metrics, sweep, retry extension
│   ├── report.py            # markdown/CSV summary + matplotlib figures
│   └── utils.py             # seeding, device, JSON/JSONL IO, logging
├── tests/                   # 51 unit + integration tests (pytest)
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
- AR causality, tied embeddings, padding-ignored loss, KV-cache/full-forward equivalence, generation; diffusion prompt **and target** padding masks, padding-invariant MDLM loss (including EOS as a real target), EOS cut in decoding, parallel unmasking, intermediate states, distillation without teacher gradients and student updates, independent student clone, checkpoint round-trip;
- function extraction, leakage filter (exact / 8-gram / long-line / clean), tokenizer length-filtering, benchmark format sanity, real processed data leakage audit, HumanEval stored reference indentation, and reference-solution harness checks (all 164 HumanEval + 25 MBPP references pass);
- unit-test executor pass/fail/syntax/fallback/timeout/aggregation/retry control flow, strict syntax validity vs parse-only junk (docstring/`pass`/`...`/malformed continuations), parse-rate and junk-share aggregation;
- a full CPU end-to-end smoke pipeline test using synthetic data through the real CLI, checkpoints, evaluation and report.

---

## 5. Honest scope and limitations

- **This is a pilot run, not a research result.** After the January review/rebuild plan, Stage 1 fixed the evaluator, HumanEval reference indentation, and the diffusion padding loss and rescored the saved checkpoints **without retraining**. The diffusion checkpoints/logs predate the padding fix, so all diffusion numbers below remain pilot artifacts; the old diffusion syntax-valid figures (56.8% MBPP / 10.4% HumanEval) and step-sweep claims have been **withdrawn** and will be replaced only after retraining with the fixed objective. Stages 2+ (overfit check, codec repair, NCM training, multi-seed comparison, scaling data) are not yet done.
- This is a **minor-project-scale** study: ~2.6M-parameter generators, 2,593 training functions after length filtering, ~1.1k optimizer steps each, trained from scratch on a single 6 GB laptop GPU. Absolute pass@1 on MBPP/HumanEval is **0.000 for all models** in this run, far below the paper's large-scale code models; the comparison is about matched-budget behavior of coarse-to-fine parallel NCM versus AR and few-step diffusion (steps, wall-clock, syntax validity, retry curve).
- The NCM loop is especially data/codec-hungry: at 68.04% codec token accuracy (rescored on the refreshed validation split) and 60.0% mean level accuracy, NCM's reconstructed programs are junk under the strict metric (parse rate and strict syntax-valid rate are reported separately in the results). The pipeline is correct end-to-end, but the “NCM writer outputs valid Python” phase is **not achieved** with this 900-step codec / 1,100-step NCM budget; scaling the codec and training data is the first thing to change in a follow-up.
- NCM generation always uses K = 8 network calls (plus one frozen codec decoder call); AR's steps depend on the generated length (up to 192); diffusion's steps are set by the sampler (primary result at 8 steps; 1–16 in the sweep).
- The "distilled masked diffusion" baseline is a compact MDLM-teacher + progressive-distillation-student implementation, not the full DUO codebase.
- The retry extension uses benchmark unit tests as an oracle verifier, which is stronger feedback than a typical user can provide; it is reported separately from pass@1.
- Generated code is executed in isolated subprocesses with a timeout, but not in an OS-level security sandbox. Only run trusted benchmarks/code.
- The prepared dataset, checkpoints, and laptop outputs are tracked in Git for convenience/reproducibility; only the local `.venv`, caches, and tiny smoke-run outputs are ignored. Rerunning `run-all` reproduces the prepared assets deterministically given the same seeds and remote dataset rows.

## 6. Latest laptop results — Stage 1 pilot rescoring (no retraining)

**Pilot only.** These numbers rescore the saved checkpoints with the corrected strict evaluator and fixed diffusion code. They are **not** a final research result: the diffusion checkpoints predate the padding-loss fix, the generator checkpoints predate the refreshed leakage split, and no model has been retrained yet. The old diffusion syntax-valid figures and step-sweep claims are withdrawn.

Run config: `configs/laptop.yaml`; 5,000 CodeParrot-clean files; processed split 4,000 train / 200 val (2,593 / 124 after the 192-token filter); 8-level codec; 1,100 generator optimizer steps each; every generator has ~2.6M trainable parameters.

| model | MBPP parse | MBPP strict syntax-valid | MBPP junk | HumanEval parse | HumanEval strict syntax-valid | HumanEval junk | Mean steps/answer | Mean sec/answer (batch 8) | Batch-1 median | Train time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NCM (ours) | 0.0% | 0.0% | 100.0% | 0.0% | 0.0% | 100.0% | 8.0 | 0.005 s | 0.037 s | 1,283 s |
| AR baseline | 32.9% | 23.9% | 76.1% | 17.7% | 12.2% | 87.8% | 141.0 | 0.080 s | 0.585 s | 92.5 s |
| Distilled masked diffusion (student) | 2.6% | 0.0% | 100.0% | 0.0% | 0.0% | 100.0% | 8.0 | 0.008 s | 0.034 s | 151.4 s |
| MDLM teacher | 0.0% | 0.0% | 100.0% | 0.6% | 0.0% | 100.0% | 8.0 | 0.008 s | 0.043 s | 52.0 s |

- **Unit-test pass@1 is 0.000 for every model on both benchmarks**, including the NCM retry extension (4 retries, 0 extra solves, 5.00 mean attempts, 40.0 cumulative steps/answer). At this minor-project scale and budget the models are not strong enough to solve MBPP/HumanEval tasks; the table therefore compares decoding steps, latency, strict syntax validity/junk, and training cost rather than claiming task accuracy.
- **AR is the only model with non-junk Python output:** strict syntax validity is 23.9% MBPP / 12.2% HumanEval, but 87 junk-detected MBPP and 9 junk-detected HumanEval outputs still fail the strict check, and the remaining compilable outputs almost all fail unit tests with `NameError` (203 MBPP / 10 HumanEval) or `AssertionError` (15 / 10). Its `parse rate` (32.9% / 17.7%) is higher than strict validity because prompt fallback lets some placeholder/malformed continuations parse.
- **Diffusion outputs are almost entirely junk under the strict metric:** the saved student checkpoint (trained with the old padding-inclusive loss) has 0.0% strict syntax validity on both benchmarks and 97–100% of outputs are syntax errors; parse rate is 2.6% MBPP / 0.0% HumanEval (25 MBPP + 0 HumanEval outputs parse, all junk). The teacher is 0.0% strict on both (0.0% / 0.6% parse). The retrained diffusion baseline is required before any syntax or step-sweep claim — the current sweep (`{1,2,4,8,16}`) is 0.0% strict everywhere and 100% junk, so no cost/accuracy curve is claimed.
- **NCM did not reach the “valid Python” milestone in this pilot:** the tokenizer round-trips 100% of validation code, but the 900-step codec (rescored on the refreshed validation split) reconstructs targets at **68.04% greedy token accuracy / 0% exact match**, and NCM's mean validation level accuracy is **60.0%**. Compounding errors across 8 predicted levels and the frozen decoder produce outputs that fail even parsing in execution context (parse rate 0.0%, strict syntax-valid 0.0%, junk 100%; 974/974 and 164/164 syntax errors). A larger codec/NCM budget or exact-reconstruction codec is required for NCM to emit runnable functions; this is the main negative result of the pilot and the motivation for Stages 2+ of the rebuild plan.
- AR needs ~123–160 tokens/answer; with a KV cache it is still roughly an order of magnitude slower per answer than the 8-step parallel methods. Diffusion's wall-clock is not a meaningful advantage while its outputs are junk.
- These benchmark numbers were regenerated with the strict evaluator after the HumanEval reference-indentation, leakage-refresh, and diffusion-padding fixes documented in §7. The old diffusion syntax-valid figures (56.8% MBPP / 10.4% HumanEval) and the old step-sweep claims are withdrawn pilot artifacts.

See [`results/summary.md`](results/summary.md) for the full tables, sweep, figures, and failure-type breakdowns. That file is regenerated from artifacts by `python -m ncm_codegen.cli report` — the summary file is the source of truth. All **51 tests pass** (`pytest`).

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

> **Stage 1 rebuild (pilot rescoring only, no retraining):**
> 1. **HumanEval reference indentation:** the stored `canonical_code` was built with `canonical_solution.strip()`, which stripped the first body line's 4-space indent and made reference solutions fail the harness. It now uses newline normalization + `rstrip()`; a test asserts the stored reference starts with 4 spaces and passes, and all 164 HumanEval references (plus 25 MBPP references) pass the harness in `tests/test_data_leakage.py`.
> 2. **Strict evaluator:** `syntax_valid` now requires compiling the program **and** defining the requested entry point with a non-placeholder body; `parse_valid`/`parse_rate` and `junk`/`junk_share` are reported separately. A test covers junk continuations (`def____`, empty, docstring-only, `pass`, `...`) that previously parsed via prompt fallback, and duplicate-argument functions that pass `ast.parse` but fail `compile`.
> 3. **Diffusion padding fix:** target padding keys are masked in attention and padding is excluded from `mdlm_loss`/`distill_loss` (EOS kept); `cut_at_eos` is tested. Saved diffusion checkpoints/logs predate this fix, so old diffusion syntax and step-sweep numbers are withdrawn pilot artifacts.
> 4. **Naming:** "DUO-style" is renamed "distilled masked diffusion" throughout; the student stage key is now `distill_student`.
> 5. **Leakage refresh:** regenerating the processed split with the corrected HumanEval reference exposed one additional leaking training row (`train/165`, shared 8-gram); `prepare-data` and the tokenized cache were rebuilt (454 leaked, 8,097 kept, 2,593 train / 124 val after the 192-token filter).
