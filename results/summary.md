# NCM for Python Code Generation - Results Summary

Config: `laptop.yaml`. All numbers below are generated automatically by `python -m ncm_codegen.cli report` from the JSON/CSV artifacts in `results/metrics/`.

> **PILOT RUN - NOT A RESEARCH RESULT.** The saved diffusion checkpoints were trained with a padding-inclusive MDLM loss, so their outputs are dominated by junk; older diffusion syntax-valid and step-sweep numbers were an evaluator artifact and have been withdrawn. `syntax-valid` below is strict: the program must compile and define the requested entry point with a real body. `junk share` is the fraction failing that check; `parse rate` is the fraction that merely compiles in execution context.

## 1. Data, tokenizer, and codec

- CodeParrot-clean files fetched: **5000**; extracted candidate functions: **8758**; kept after dedup + leakage filter: **8097**; train / val: **4000 / 200**.

- Leakage filter (`ngram=8`, long-line, exact): removed **454** functions ({'token_8gram': 447, 'long_line': 15}); duplicates removed: **207**.

- Fraction of train targets with a real docstring: 44.00% (others get a synthesized one-line docstring).

- Byte-level BPE tokenizer: vocab **4096**, validation exact round-trip **100.00%** (200/200), 3.14 chars/token.

- VQ-VAE codec (8-level hierarchy): validation exact reconstruction at the full level **0.00%**, greedy token accuracy **68.04%**.

| level | resolution | unique codes | utilization | greedy token accuracy |
| --- | --- | --- | --- | --- |
| 0 | 6 | 85 | 0.166 | 0.050 |
| 1 | 12 | 133 | 0.260 | 0.087 |
| 2 | 24 | 194 | 0.379 | 0.125 |
| 3 | 48 | 231 | 0.451 | 0.192 |
| 4 | 72 | 281 | 0.549 | 0.267 |
| 5 | 96 | 300 | 0.586 | 0.381 |
| 6 | 144 | 439 | 0.857 | 0.472 |
| 7 | 192 | 422 | 0.824 | 0.680 |


## 2. Training cost (same optimizer-step budget per generator)

| model | trainable params | optimizer steps | train seconds | sec/step | peak GPU MB | final val metric |
| --- | --- | --- | --- | --- | --- | --- |
| VQ-VAE codec | 1,665,920 | 900 | 188.9 | 0.2099 | 542.2 | val_token_acc=0.682 |
| NCM | 2,659,072 | 1100 | 1,283.2 | 1.1665 | 1,643.2 | val_mean_level_acc=0.600 |
| AR | 2,627,712 | 1100 | 92.49 | 0.0841 | 929.1 | val_token_acc=0.416 |
| Distilled masked diffusion | 2,627,712 | 1100 | 151.4 | 0.1377 | 1,193.2 | val_mask_acc=0.555 |
|   of which MDLM teacher stage | 2,627,712 | 660 | 51.96 | - | - | val_mask_acc=0.566 |
|   of which distillation stage | 2,627,712 | 440 | 99.48 | - | - | val_mask_acc=0.555 |


- Distilled masked-diffusion baseline: MDLM teacher for 660 steps (60% of budget), then progressive-distillation student for 440 steps; distillation sampled steps from [2, 4, 8].

- **Pilot note:** the saved diffusion checkpoints and training logs predate the padding-loss fix; their logged `val_mask_acc` included padded positions and is not a cleaned-objective metric.


## 3. Main comparison (greedy decoding, unit-test pass@1)

| model | params | train s | MBPP pass@1 | HumanEval pass@1 | Mean pass@1 | Mean parse rate | Mean syntax-valid (strict) | Mean junk share | Mean steps/answer | Mean sec/answer (batched) | Batch-1 median sec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NCM (ours) | 2,659,072 | 1,283.2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 8.00 | 0.005 | 0.037 |
| AR baseline | 2,627,712 | 92.49 | 0.000 | 0.000 | 0.000 | 0.253 | 0.181 | 0.819 | 141.0 | 0.080 | 0.585 |
| Distilled masked diffusion (student) | 2,627,712 | 151.4 | 0.000 | 0.000 | 0.000 | 0.013 | 0.000 | 1.000 | 8.00 | 0.008 | 0.034 |
| MDLM teacher (no distillation) | 2,627,712 | 51.96 | 0.000 | 0.000 | 0.000 | 0.003 | 0.000 | 1.000 | 8.00 | 0.008 | 0.043 |


Per-benchmark details:

| model | benchmark | n | pass@1 | parse rate | syntax-valid (strict) | junk share | fallback | empty | steps/ans | sec/ans | batch-1 median s | top failure types |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NCM (ours) | mbpp | 974 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 8.00 | 0.005 | 0.036 | syntax_error:974 |
| NCM (ours) | humaneval | 164 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 8.00 | 0.005 | 0.038 | syntax_error:164 |
| AR baseline | mbpp | 974 | 0.000 | 0.329 | 0.239 | 0.761 | 0.758 | 0.000 | 122.5 | 0.082 | 0.626 | syntax_error:654, NameError:203, junk:87, AssertionError:15 |
| AR baseline | humaneval | 164 | 0.000 | 0.177 | 0.122 | 0.878 | 0.848 | 0.000 | 159.5 | 0.078 | 0.544 | syntax_error:135, NameError:10, AssertionError:10, junk:9 |
| Distilled masked diffusion (student) | mbpp | 974 | 0.000 | 0.026 | 0.000 | 1.000 | 1.000 | 0.000 | 8.00 | 0.007 | 0.034 | syntax_error:949, junk:25 |
| Distilled masked diffusion (student) | humaneval | 164 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 8.00 | 0.008 | 0.034 | syntax_error:164 |
| MDLM teacher (no distillation) | mbpp | 974 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 8.00 | 0.008 | 0.046 | syntax_error:974 |
| MDLM teacher (no distillation) | humaneval | 164 | 0.000 | 0.006 | 0.000 | 1.000 | 1.000 | 0.000 | 8.00 | 0.008 | 0.040 | syntax_error:163, junk:1 |


### Diffusion step sweep (distilled student; pilot data, withdrawn from claims)

| benchmark | steps | pass@1 | parse rate | syntax-valid (strict) | junk share | sec/answer |
| --- | --- | --- | --- | --- | --- | --- |
| mbpp | 1 | 0.000 | 0.000 | 0.000 | 1.000 | 0.001 |
| mbpp | 2 | 0.000 | 0.006 | 0.000 | 1.000 | 0.002 |
| mbpp | 4 | 0.000 | 0.363 | 0.000 | 1.000 | 0.004 |
| mbpp | 8 | 0.000 | 0.026 | 0.000 | 1.000 | 0.007 |
| mbpp | 16 | 0.000 | 0.008 | 0.000 | 1.000 | 0.015 |
| humaneval | 1 | 0.000 | 0.024 | 0.000 | 1.000 | 0.001 |
| humaneval | 2 | 0.000 | 0.030 | 0.000 | 1.000 | 0.002 |
| humaneval | 4 | 0.000 | 0.024 | 0.000 | 1.000 | 0.004 |
| humaneval | 8 | 0.000 | 0.000 | 0.000 | 1.000 | 0.008 |
| humaneval | 16 | 0.000 | 0.000 | 0.000 | 1.000 | 0.015 |


## 4. Test-failure retry extension (oracle verifier)

Protocol: generate greedily; run unit tests; **only if the unit tests fail**, resample (temperature / top-k as configured) and test again, stopping at the first pass. The unit tests act as an oracle verifier, so this is an upper bound for a deployable retry loop that can execute tests.

| model | benchmark | max retries | first-attempt pass@1 | solved rate (with retry) | extra solved | mean attempts | cumulative steps/ans | cumulative sec/ans | final syntax-valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NCM (ours) | mbpp | 4 | 0.000 | 0.000 | 0 | 5.00 | 40.00 | 0.028 | 0.000 |
| NCM (ours) | humaneval | 4 | 0.000 | 0.000 | 0 | 5.00 | 40.00 | 0.029 | 0.000 |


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
