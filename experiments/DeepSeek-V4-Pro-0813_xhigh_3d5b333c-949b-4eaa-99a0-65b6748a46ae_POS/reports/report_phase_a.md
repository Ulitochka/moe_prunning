# Phase A report

- agent_model: DeepSeek-V4-Pro-0813
- reasoning_effort: xhigh
- run_uuid: 3d5b333c-949b-4eaa-99a0-65b6748a46ae
- phase: A (baseline reproduction + single-layer scan)
- task: POS (word_upos), Random Forest, fixed hyperparameters

## Baseline (A0)

- accuracy = 0.7502
- macro-F1 = 0.7023
- weighted-F1 = 0.7364
- feature_dim = 480 (96 route dims x 5 context blocks)

Matches the reference report exactly (accuracy 0.7502).

## Single-layer scan (A1)

| layer | accuracy | macro_f1 | weighted_f1 |
|---|---|---|---|
| 1 | 0.7501 | 0.6373 | 0.7383 |
| 2 | 0.6593 | 0.5630 | 0.6416 |
| 3 | 0.6152 | 0.5313 | 0.5929 |
| 4 | 0.6054 | 0.4997 | 0.5805 |
| 5 | 0.6172 | 0.5257 | 0.5952 |
| 6 | 0.5898 | 0.4810 | 0.5613 |
| 7 | 0.5920 | 0.4907 | 0.5701 |
| 8 | 0.5959 | 0.4717 | 0.5733 |
| 9 | 0.5908 | 0.4698 | 0.5633 |
| 10 | 0.5937 | 0.4701 | 0.5629 |
| 11 | 0.5706 | 0.4173 | 0.5378 |
| 12 | 0.6099 | 0.4800 | 0.5909 |
| 13 | 0.6094 | 0.4899 | 0.5816 |
| 14 | 0.6312 | 0.5052 | 0.6101 |
| 15 | 0.6289 | 0.4957 | 0.6040 |
| 16 | 0.6403 | 0.5335 | 0.6182 |
| 17 | 0.6279 | 0.5193 | 0.6028 |
| 18 | 0.6321 | 0.5190 | 0.6063 |
| 19 | 0.6417 | 0.5543 | 0.6187 |
| 20 | 0.6214 | 0.5271 | 0.5970 |
| 21 | 0.6161 | 0.5164 | 0.5869 |
| 22 | 0.6012 | 0.4880 | 0.5768 |
| 23 | 0.6048 | 0.4977 | 0.5817 |
| 24 | 0.5912 | 0.4570 | 0.5647 |

## Observations

- Layer 1 alone reproduces baseline accuracy (0.7501 vs 0.7502), but macro-F1 drops to 0.6373.
- Layer 2 alone drops sharply to 0.6593, confirming early-layer routing carries the bulk of POS signal.
- Mid-late layers 14-19 form a local peak around 0.63-0.64 accuracy, then decline to 0.5912 at layer 24.
- weighted-F1 follows accuracy; macro-F1 is highest at layer 1 (0.6373) and layer 19 (0.5543).
