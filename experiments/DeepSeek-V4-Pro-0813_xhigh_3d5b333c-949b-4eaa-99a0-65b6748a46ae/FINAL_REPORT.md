# Final report: minimal routing features for POS (RF, fixed hyperparameters)

- agent_model: DeepSeek-V4-Pro-0813
- reasoning_effort: xhigh
- run_uuid: 3d5b333c-949b-4eaa-99a0-65b6748a46ae
- baseline (reference): accuracy 0.7502, macro-F1 0.7023, weighted-F1 0.7364, feature_dim 480

## Phases

- A: baseline reproduced; single-layer scan showed early layers carry the signal.
- B: top-1 expert per layer is best (0.7840 vs 0.7502) and 4x smaller.
- C: layer selection on top-1; 4 layers already beat baseline.
- D: window=1 beats window=2 (0.8044 vs 0.7840).
- G: combined winners; found the minimal representation.

## Champion

- representation: top-1 expert x layers [1,2,5,17] x window=1 (left1,right1)
- feature_dim = 12 (40x smaller than 480)
- accuracy = 0.7795 (baseline 0.7502)
- macro-F1 = 0.7104 (baseline 0.7023)
- weighted-F1 = 0.7750 (baseline 0.7364)

## Reference paths

- `report_phase_a.md`, `report_phase_b.md`, `report_phase_c.md`, `report_phase_d.md`, `report_phase_g.md`
- `phase_g/w1_top04/classification_report.json` — champion metrics
- `phase_g_summary.csv` — accuracy vs feature_dim across layer sets
