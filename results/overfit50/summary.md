# Stage 2 overfit gate (50 functions)

**Gate status: PASS** (AR: PASS, diffusion: PASS)

This is a **memorization check**, not a benchmark result: the same 50 processed training functions are used for training and evaluation. A model passes when it reproduces at least 90.0% of them exactly, both as decoded code and as the exact token sequence through EOS.

Diffusion sampling is padding-aware: the prompt-only length head (`diffusion.length_head: true`) predicts each active target length including EOS from the prompt, so MASK is used only before the predicted EOS and later positions stay PAD; no target length is used at generation time. Distillation includes the fully masked state (`k=1`) and rolls the teacher out on each example's true active length with PAD after EOS.

- Config: `configs/overfit50.yaml`
- Selected rows: 50 (first usable processed-train rows; skipped 19 target-too-long, 0 prompt-too-long)
- Selected ids: train/3650, train/2275, train/7208, train/1724, train/7519, train/714, train/3356, train/3823, train/5722, train/6726, train/6890, train/167, train/5821, train/4650, train/3231, train/3189, train/6482, train/6473, train/6324, train/3454, train/4549, train/113, train/7138, train/6858, train/1921, train/2440, train/855, train/821, train/3316, train/2177, train/5475, train/7372, train/1183, train/156, train/5491, train/8067, train/6562, train/2738, train/6963, train/2315, train/7276, train/7718, train/6483, train/7725, train/5519, train/1138, train/1564, train/4212, train/758, train/7767

| model | sampling steps | optimizer steps | train seconds | exact code | exact tokens (incl EOS) | strict syntax | gate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| AR baseline | until_eos_or_target_len | 1000 | 77.5 | 50/50 (100.0%) | 50/50 (100.0%) | 100.0% | PASS |
| Distilled masked diffusion (student) | 8 | 5000 | 576.8 | 48/50 (96.0%) | 48/50 (96.0%) | 96.0% | PASS |
| MDLM teacher | 8 | 3500 | 285.2 | 50/50 (100.0%) | 50/50 (100.0%) | 100.0% | (reference) |

## Diffusion sampling-step sweep on the overfit set (pilot diagnostic)

| model | steps | exact code | exact tokens (incl EOS) | strict syntax |
| --- | --- | --- | --- | --- |
| diffusion | 1 | 50/50 (100.0%) | 50/50 (100.0%) | 100.0% |
| diffusion | 2 | 50/50 (100.0%) | 50/50 (100.0%) | 100.0% |
| diffusion | 4 | 50/50 (100.0%) | 50/50 (100.0%) | 100.0% |
| diffusion | 8 | 48/50 (96.0%) | 48/50 (96.0%) | 96.0% |
| diffusion | 16 | 48/50 (96.0%) | 48/50 (96.0%) | 96.0% |
| diffusion_teacher | 1 | 50/50 (100.0%) | 50/50 (100.0%) | 100.0% |
| diffusion_teacher | 2 | 50/50 (100.0%) | 50/50 (100.0%) | 100.0% |
| diffusion_teacher | 4 | 50/50 (100.0%) | 50/50 (100.0%) | 100.0% |
| diffusion_teacher | 8 | 50/50 (100.0%) | 50/50 (100.0%) | 100.0% |
| diffusion_teacher | 16 | 50/50 (100.0%) | 50/50 (100.0%) | 100.0% |
