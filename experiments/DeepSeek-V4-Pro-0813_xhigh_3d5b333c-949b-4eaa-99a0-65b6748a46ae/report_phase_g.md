# Phase G report

- phase: G (joint minimization: top-1 x layer subset x window)

- agent_model: DeepSeek-V4-Pro-0813
- reasoning_effort: xhigh
- run_uuid: 3d5b333c-949b-4eaa-99a0-65b6748a46ae

## Results

| variant | feature_dim | accuracy | macro_f1 | weighted_f1 |
|---|---|---|---|---|
| w1_top01 | 3 | 0.5296 | 0.3851 | 0.5427 |
| l0r2_top01 | 3 | 0.5363 | 0.3933 | 0.5514 |
| w1_top02 | 6 | 0.7139 | 0.5974 | 0.7120 |
| l0r2_top02 | 6 | 0.7144 | 0.5876 | 0.7141 |
| w1_top03 | 9 | 0.7672 | 0.6796 | 0.7635 |
| l0r2_top03 | 9 | 0.7685 | 0.6841 | 0.7654 |
| w1_top04 | 12 | 0.7795 | 0.7104 | 0.7750 |
| l0r2_top04 | 12 | 0.7821 | 0.7100 | 0.7779 |
| w1_top05 | 15 | 0.7811 | 0.7128 | 0.7759 |
| l0r2_top05 | 15 | 0.7818 | 0.7138 | 0.7769 |
| w1_top06 | 18 | 0.7893 | 0.7273 | 0.7845 |
| l0r2_top06 | 18 | 0.7898 | 0.7282 | 0.7851 |
| w1_top08 | 24 | 0.7882 | 0.7353 | 0.7831 |
| l0r2_top08 | 24 | 0.7876 | 0.7333 | 0.7831 |
| w1_top10 | 30 | 0.7901 | 0.7412 | 0.7847 |
| l0r2_top10 | 30 | 0.7899 | 0.7413 | 0.7853 |
| w1_top12 | 36 | 0.7930 | 0.7459 | 0.7876 |
| l0r2_top12 | 36 | 0.7932 | 0.7455 | 0.7884 |
| w1_top16 | 48 | 0.7882 | 0.7450 | 0.7816 |
| l0r2_top16 | 48 | 0.7879 | 0.7430 | 0.7820 |
| w1_top20 | 60 | 0.8005 | 0.7632 | 0.7938 |
| l0r2_top20 | 60 | 0.7998 | 0.7577 | 0.7939 |
| w1_top24 | 72 | 0.8044 | 0.7673 | 0.7979 |
| l0r2_top24 | 72 | 0.8023 | 0.7619 | 0.7964 |

## Champion

- Minimum that beats the baseline on all metrics: `w1_top04` (layers 1,2,5,17; top-1; window=1).
  - feature_dim = 12 (vs 480 baseline, 40x smaller)
  - accuracy = 0.7795 vs 0.7502
  - macro-F1 = 0.7104 vs 0.7023
  - weighted-F1 = 0.7750 vs 0.7364
- Even 3 layers (`w1_top03`, 9 features) beat baseline accuracy: 0.7672, but macro-F1 0.6796 is slightly below baseline.
