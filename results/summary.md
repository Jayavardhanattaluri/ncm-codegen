# NCM for Python Code Generation - Results Summary

Config: `laptop.yaml`. All numbers below are generated automatically by `python -m ncm_codegen.cli report` from the JSON/CSV artifacts in `results/metrics/`.

## 1. Data, tokenizer, and codec

- CodeParrot-clean files fetched: **5000**; extracted candidate functions: **8758**; kept after dedup + leakage filter: **8098**; train / val: **4000 / 200**.

- Leakage filter (`ngram=8`, long-line, exact): removed **453** functions ({'token_8gram': 446, 'long_line': 15}); duplicates removed: **207**.

- Fraction of train targets with a real docstring: 42.65% (others get a synthesized one-line docstring).

- Byte-level BPE tokenizer: vocab **4096**, validation exact round-trip **100.00%** (200/200), 3.11 chars/token.

- VQ-VAE codec (8-level hierarchy): validation exact reconstruction at the full level **0.00%**, greedy token accuracy **68.18%**.

| level | resolution | unique codes | utilization | greedy token accuracy |
| --- | --- | --- | --- | --- |
| 0 | 6 | 87 | 0.170 | 0.048 |
| 1 | 12 | 128 | 0.250 | 0.083 |
| 2 | 24 | 190 | 0.371 | 0.124 |
| 3 | 48 | 229 | 0.447 | 0.197 |
| 4 | 72 | 275 | 0.537 | 0.271 |
| 5 | 96 | 297 | 0.580 | 0.380 |
| 6 | 144 | 437 | 0.854 | 0.468 |
| 7 | 192 | 420 | 0.820 | 0.682 |


## 2. Training cost (same optimizer-step budget per generator)

| model | trainable params | optimizer steps | train seconds | sec/step | peak GPU MB | final val metric |
| --- | --- | --- | --- | --- | --- | --- |
| VQ-VAE codec | 1,665,920 | 900 | 188.9 | 0.2099 | 542.2 | val_token_acc=0.682 |
| NCM | 2,659,072 | 1100 | 1,283.2 | 1.1665 | 1,643.2 | val_mean_level_acc=0.600 |
| AR | 2,627,712 | 1100 | 92.49 | 0.0841 | 929.1 | val_token_acc=0.416 |
| DUO-style diffusion | 2,627,712 | 1100 | 151.4 | 0.1377 | 1,193.2 | val_mask_acc=0.555 |
|   of which MDLM teacher stage | 2,627,712 | 660 | 51.96 | - | - | val_mask_acc=0.566 |
|   of which distillation stage | 2,627,712 | 440 | 99.48 | - | - | val_mask_acc=0.555 |


- DUO-style baseline: MDLM teacher for 660 steps (60% of budget), then progressive-distillation student for 440 steps; distillation sampled steps from [2, 4, 8].


## 3. Main comparison (greedy decoding, unit-test pass@1)

| model | params | train s | MBPP pass@1 | HumanEval pass@1 | Mean pass@1 | Mean syntax-valid | Mean steps/answer | Mean sec/answer (batched) | Batch-1 median sec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NCM (ours) | 2,659,072 | 1,283.2 | 0.000 | 0.000 | 0.000 | 0.000 | 8.00 | 0.009 | 0.059 |
| AR baseline | 2,627,712 | 92.49 | 0.000 | 0.000 | 0.000 | 0.254 | 141.0 | 0.128 | 0.926 |
| DUO-style diffusion (student) | 2,627,712 | 151.4 | 0.000 | 0.000 | 0.000 | 0.336 | 8.00 | 0.016 | 0.052 |
| MDLM teacher (no distillation) | 2,627,712 | 51.96 | 0.000 | 0.000 | 0.000 | 0.326 | 8.00 | 0.016 | 0.053 |


Per-benchmark details:

| model | benchmark | n | pass@1 | syntax-valid | fallback | empty | steps/ans | sec/ans | batch-1 median s | top failure types |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NCM (ours) | mbpp | 974 | 0.000 | 0.000 | 1.000 | 0.000 | 8.00 | 0.009 | 0.060 | syntax_error:974 |
| NCM (ours) | humaneval | 164 | 0.000 | 0.000 | 1.000 | 0.000 | 8.00 | 0.008 | 0.058 | syntax_error:164 |
| AR baseline | mbpp | 974 | 0.000 | 0.331 | 0.758 | 0.000 | 122.5 | 0.128 | 0.939 | syntax_error:652, NameError:208, AssertionError:97, TypeError:12 |
| AR baseline | humaneval | 164 | 0.000 | 0.177 | 0.848 | 0.000 | 159.5 | 0.127 | 0.912 | syntax_error:135, AssertionError:19, NameError:10 |
| DUO-style diffusion (student) | mbpp | 974 | 0.000 | 0.568 | 1.000 | 0.000 | 8.00 | 0.015 | 0.053 | NameError:553, syntax_error:421 |
| DUO-style diffusion (student) | humaneval | 164 | 0.000 | 0.104 | 1.000 | 0.000 | 8.00 | 0.017 | 0.050 | syntax_error:147, NameError:17 |
| MDLM teacher (no distillation) | mbpp | 974 | 0.000 | 0.543 | 1.000 | 0.000 | 8.00 | 0.016 | 0.057 | NameError:529, syntax_error:445 |
| MDLM teacher (no distillation) | humaneval | 164 | 0.000 | 0.110 | 1.000 | 0.000 | 8.00 | 0.016 | 0.048 | syntax_error:146, NameError:18 |


### Diffusion step sweep (DUO student)

| benchmark | steps | pass@1 | syntax-valid | sec/answer |
| --- | --- | --- | --- | --- |
| mbpp | 1 | 0.000 | 0.000 | 0.002 |
| mbpp | 2 | 0.000 | 0.619 | 0.004 |
| mbpp | 4 | 0.000 | 0.754 | 0.012 |
| mbpp | 8 | 0.000 | 0.568 | 0.015 |
| mbpp | 16 | 0.000 | 0.439 | 0.035 |
| humaneval | 1 | 0.000 | 0.024 | 0.005 |
| humaneval | 2 | 0.000 | 0.098 | 0.012 |
| humaneval | 4 | 0.000 | 0.104 | 0.015 |
| humaneval | 8 | 0.000 | 0.104 | 0.017 |
| humaneval | 16 | 0.000 | 0.134 | 0.032 |


## 4. Test-failure retry extension (oracle verifier)

Protocol: generate greedily; run unit tests; **only if the unit tests fail**, resample (temperature / top-k as configured) and test again, stopping at the first pass. The unit tests act as an oracle verifier, so this is an upper bound for a deployable retry loop that can execute tests.

| model | benchmark | max retries | first-attempt pass@1 | solved rate (with retry) | extra solved | mean attempts | cumulative steps/ans | cumulative sec/ans | final syntax-valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NCM (ours) | mbpp | 4 | 0.000 | 0.000 | 0 | 5.00 | 40.00 | 0.044 | 0.000 |
| NCM (ours) | humaneval | 4 | 0.000 | 0.000 | 0 | 5.00 | 40.00 | 0.052 | 0.000 |


## 5. Figures

![training_curves](report/training_curves.png)

![pass_at_1](report/pass_at_1.png)

![cost_vs_accuracy](report/cost_vs_accuracy.png)

![codec_hierarchy](report/codec_hierarchy.png)

## 6. Artifacts

- `artifacts/checkpoints/`: `codec.pt`, `ncm.pt`, `ar.pt`, `diffusion.pt`, `diffusion_teacher.pt`
- `artifacts/logs/`: per-step training histories
- `results/generations/`: raw model generations per benchmark
- `results/generations_retry/`: per-example retry records
- `results/metrics/`: JSON + CSV metrics (`models.csv`, `retries.csv`, `diffusion_sweep.csv`, `tokenizer_codec.csv`, `summary.json`)
- `results/report/`: figures
