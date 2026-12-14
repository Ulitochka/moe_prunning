# Phase E/F report

- phase: E (encodings: PCA / random projection) + F (feature selection by RF importance)
- agent_model: DeepSeek-V4-Pro-0813 / reasoning_effort: xhigh / run_uuid: 3d5b333c-949b-4eaa-99a0-65b6748a46ae

## F: top-N features by RF importance (full 480-dim context)

| variant | feature_dim | accuracy | macro_f1 | weighted_f1 |
|---|---|---|---|---|
| f_top05 | 5 | 0.6010 | 0.5263 | 0.6057 |
| f_top06 | 6 | 0.7597 | 0.6825 | 0.7619 |
| f_top07 | 7 | 0.7705 | 0.7021 | 0.7704 |
| f_top08 | 8 | 0.7725 | 0.7052 | 0.7716 |
| f_top10 | 10 | 0.7851 | 0.7230 | 0.7823 |
| f_top12 | 12 | 0.7897 | 0.7312 | 0.7855 |
| f_top16 | 16 | 0.7922 | 0.7337 | 0.7869 |

## E: PCA / random projection on the 96-dim route (window=1)

| variant | feature_dim | accuracy | macro_f1 | weighted_f1 |
|---|---|---|---|---|
| pca3_w1 | 9 | 0.4709 | 0.2725 | 0.4272 |
| pca4_w1 | 12 | 0.5026 | 0.3203 | 0.4622 |
| rp3_w1 | 9 | 0.3416 | 0.1809 | 0.2793 |
| rp4_w1 | 12 | 0.3509 | 0.1843 | 0.2858 |

## Observations

- RF importance selection is far better than PCA/random projection for this data.
- 8 features beat the baseline on all metrics (acc 0.7725, macroF1 0.7052, weightedF1 0.7716).
- 7 features are essentially tied with baseline macro-F1 (0.7021 vs 0.7023) while strongly beating accuracy and weighted-F1.
- The 8 selected features are mostly the center word top-1 expert of specific layers, plus right-context top-1 features.
