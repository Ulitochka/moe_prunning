# Phase B report

- phase: B (top-k expert reduction per layer)
- agent_model: DeepSeek-V4-Pro-0813
- reasoning_effort: xhigh
- run_uuid: 3d5b333c-949b-4eaa-99a0-65b6748a46ae

## Results

| variant | top_k | feature_dim | accuracy | macro_f1 | weighted_f1 |
|---|---|---|---|---|---|
| baseline_top4 | 4 | 480 | 0.7502 | 0.7023 | 0.7364 |
| top1_all | 1 | 120 | 0.7840 | 0.7410 | 0.7756 |
| top2_all | 2 | 240 | 0.7741 | 0.7354 | 0.7640 |
| top3_all | 3 | 360 | 0.7627 | 0.7199 | 0.7512 |

## Observations

- top-1 (only the single best expert per layer) gives the best result: accuracy 0.7840 vs baseline 0.7502, with 120 features instead of 480.
- Quality improves monotonically as k decreases: top-3 < top-2 < top-1.
- Conclusion: lower-ranked experts in the top-4 add noise for the POS classifier; dropping them both shrinks and improves the model.
