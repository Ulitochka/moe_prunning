# Phase D report

- phase: D (context window reduction on top-1 features, all 24 layers)

- agent_model: DeepSeek-V4-Pro-0813
- reasoning_effort: xhigh
- run_uuid: 3d5b333c-949b-4eaa-99a0-65b6748a46ae

## Results

| variant | feature_dim | accuracy | macro_f1 | weighted_f1 |
|---|---|---|---|---|
| window2_sym | 120 | 0.7840 | 0.7410 | 0.7756 |
| window0_center | 24 | 0.7156 | 0.6581 | 0.7051 |
| window1_sym | 72 | 0.8044 | 0.7673 | 0.7979 |
| left0_right2 | 72 | 0.8023 | 0.7619 | 0.7964 |
| left2_right0 | 72 | 0.7087 | 0.6403 | 0.6916 |

## Observations

- window=1 (left1,right1) is the best: accuracy 0.8044 with 72 features, better than window=2 (0.7840, 120 features).
- Right context is more informative than left: left0_right2 = 0.8023, while left2_right0 = 0.7087.
- No context (window=0) drops to 0.7156, so context matters for top-1 features.
