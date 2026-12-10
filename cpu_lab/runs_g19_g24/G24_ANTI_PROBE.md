# G24 anti-training probe: the shape of a trained model's wrongness

## numbers_s0  (transfer = student accuracy, higher better)

| prompts | entropy | conf | eff_dim | top4 | top16 | coverage | transfer |
|---|---|---|---|---|---|---|---|
| real | 0.01 | 0.999 | 7.88 | 0.62 | 0.943 | 0.503 | 0.2237 |
| ood | 1.906 | 0.609 | 9.7 | 0.554 | 0.944 | 0.501 | 0.031 |
| format | 2.286 | 0.543 | 9.41 | 0.565 | 0.95 | 1.0 | 0.935 |
| swap | 4.095 | 0.308 | 5.42 | 0.761 | 0.983 | 0.503 | 0.0153 |
| noise | 2.251 | 0.546 | 9.26 | 0.57 | 0.951 | 0.996 | 0.084 |
| junk | 2.658 | 0.497 | 9.97 | 0.551 | 0.941 | 1.0 | 0.9187 |

Spearman rank correlation with transfer quality, junk kinds only (n=5): eff_dim 0.5, top4 -0.5, entropy -0.1, coverage 0.8
Hypothesis (small plane of wrongness) predicts eff_dim < 0 and top4 > 0; the coverage rival predicts coverage > 0.

## numbers_s1  (transfer = student accuracy, higher better)

| prompts | entropy | conf | eff_dim | top4 | top16 | coverage | transfer |
|---|---|---|---|---|---|---|---|
| real | 0.009 | 0.999 | 8.49 | 0.596 | 0.949 | 0.503 | 0.2237 |
| ood | 2.025 | 0.587 | 8.38 | 0.604 | 0.959 | 0.501 | 0.031 |
| format | 2.529 | 0.507 | 9.55 | 0.559 | 0.95 | 1.0 | 0.935 |
| swap | 0.837 | 0.824 | 7.47 | 0.649 | 0.961 | 0.503 | 0.0153 |
| noise | 2.534 | 0.508 | 9.52 | 0.563 | 0.95 | 0.996 | 0.084 |
| junk | 1.966 | 0.61 | 9.9 | 0.546 | 0.947 | 1.0 | 0.9187 |

Spearman rank correlation with transfer quality, junk kinds only (n=5): eff_dim 0.9, top4 -0.9, entropy 0.5, coverage 0.8
Hypothesis (small plane of wrongness) predicts eff_dim < 0 and top4 > 0; the coverage rival predicts coverage > 0.

## text_d128_s0  (transfer = student bits/byte on real text, lower better)

| prompts | entropy | conf | eff_dim | top4 | top16 | coverage | transfer |
|---|---|---|---|---|---|---|---|
| real | 1.635 | 0.668 | 3.34 | 0.731 | 0.879 | 0.301 | 1.5868 |
| bytes | 3.157 | 0.412 | 3.34 | 0.694 | 0.855 | 1.0 | 2.168 |
| letters | 2.314 | 0.509 | 3.55 | 0.724 | 0.875 | 0.109 | 3.7661 |
| salad | 1.81 | 0.62 | 3.56 | 0.715 | 0.873 | 0.289 | 2.4934 |
| shuffle | 2.087 | 0.56 | 3.05 | 0.738 | 0.886 | 0.285 | 2.212 |
| conlang | 2.181 | 0.534 | 3.46 | 0.717 | 0.881 | 0.133 | 5.1395 |
| junk | 2.346 | 0.525 | 2.93 | 0.743 | 0.88 | 0.992 | 1.8107 |

Spearman rank correlation with transfer quality, junk kinds only (n=6): eff_dim -0.714, top4 0.257, entropy 0.486, coverage 0.829
Hypothesis (small plane of wrongness) predicts eff_dim < 0 and top4 > 0; the coverage rival predicts coverage > 0.

