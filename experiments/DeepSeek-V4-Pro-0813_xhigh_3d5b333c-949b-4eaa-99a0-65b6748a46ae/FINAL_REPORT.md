# Final report: minimal routing features for POS (RF, fixed hyperparameters)

- agent_model: DeepSeek-V4-Pro-0813
- reasoning_effort: xhigh
- run_uuid: 3d5b333c-949b-4eaa-99a0-65b6748a46ae
- baseline (reference): accuracy 0.7502, macro-F1 0.7023, weighted-F1 0.7364, feature_dim 480

## Phases

- A: baseline reproduced; early layers carry the signal.
- B: top-1 expert per layer is best (0.7840 vs 0.7502) and 4x smaller.
- C: layer selection on top-1; 4 layers already beat baseline.
- D: window=1 beats window=2 (0.8044 vs 0.7840).
- G: joint winner w1_top04 = 12 features beats baseline on all metrics.
- E/F: RF importance selection beats that with 8 features; PCA/RP are not competitive.

## Champion

- representation: top-8 raw route features by RF importance (full 480-dim context, window=2)
- feature_dim = 8 (60x smaller than 480)
- accuracy = 0.7725 (baseline 0.7502)
- macro-F1 = 0.7052 (baseline 0.7023)
- weighted-F1 = 0.7716 (baseline 0.7364)

## Runner-up

- top-7 features: acc 0.7705, macro-F1 0.7021 (basically tied), weighted-F1 0.7704.
- structured champion w1_top04 (top-1 x layers [1,2,5,17] x window=1): 12 features, acc 0.7795, macro-F1 0.7104, weighted-F1 0.7750.

## Reference paths

- `report_phase_a.md`, `report_phase_b.md`, `report_phase_c.md`, `report_phase_d.md`, `report_phase_g.md`, `report_phase_ef.md`
- `phase_ef/f_top08/classification_report.json` — champion metrics
- `f_importance_order.npy` — importance ranking over the 480 features
