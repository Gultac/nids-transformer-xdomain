# Table 6. Statistical tests (summary)

| Family | Metric | Test | Comparison (B vs T1) | Setting | Cells | Mean diff (B − T1) | Cells B better | p | p Holm | Holm-significant cells: B better / T1 better |
|---|---|---|---|---|---|---|---|---|---|---|
| §8.1 | macro_f1 | Wilcoxon | T2 | in-domain | 7 | -0.0462 | 1/7 | 0.1094 | 0.8438 | 0 / 3 of 7 |
| §8.1 | macro_f1 | Wilcoxon | T2 | cross-domain | 10 | -0.0144 | 4/10 | 0.4922 | 1.0000 | 0 / 0 of 10 |
| §8.1 | macro_f1 | Wilcoxon | B1c | in-domain | 7 | -0.0063 | 2/7 | 0.2969 | 1.0000 | 0 / 0 of 7 |
| §8.1 | macro_f1 | Wilcoxon | B1c | cross-domain | 10 | -0.0637 | 2/10 | 0.1055 | 0.8438 | 0 / 0 of 10 |
| §8.1 | macro_f1 | Wilcoxon | B2c | in-domain | 7 | -0.0072 | 3/7 | 0.2969 | 1.0000 | 0 / 0 of 7 |
| §8.1 | macro_f1 | Wilcoxon | B2c | cross-domain | 10 | -0.0549 | 2/10 | 0.0840 | 0.8398 | 0 / 0 of 10 |
| §8.1 | macro_f1 | Wilcoxon | T3 | in-domain | 10 | -0.0003 | 5/10 | 1.0000 | 1.0000 | 0 / 0 of 10 |
| §8.1 | macro_f1 | Wilcoxon | T3 | cross-domain | 10 | -0.0660 | 3/10 | 0.0840 | 0.8398 | 0 / 2 of 10 |
| §8.1 | macro_f1 | Wilcoxon | T4 | in-domain | 10 | -0.0018 | 5/10 | 0.9219 | 1.0000 | 0 / 0 of 10 |
| §8.1 | macro_f1 | Wilcoxon | T4 | cross-domain | 10 | -0.0638 | 4/10 | 0.1602 | 0.9609 | 0 / 1 of 10 |
| §8.1 | macro_f1 | Friedman | T1/T2/T3/T4 | cross-domain | 10 | ranks T1 2.10, T2 2.10, T3 2.70, T4 3.10 | – | 0.2289 | 0.4578 | – |
| §8.1 | macro_f1 | Friedman | T1/B1c/B2c | in-domain | 7 | ranks T1 1.71, B1c 2.00, B2c 2.29 | – | 0.5647 | 0.5647 | – |
| §8.1 | macro_f1 | Friedman | T1/B1c/B2c | cross-domain | 10 | ranks T1 1.40, B1c 2.30, B2c 2.30 | – | 0.0672 | 0.2016 | – |
| §8.1 | pr_auc | Wilcoxon | T2 | in-domain | 3 | +0.0001 | 2/3 | 0.5000 | 1.0000 | 0 / 0 of 3 |
| §8.1 | pr_auc | Wilcoxon | T2 | cross-domain | 6 | -0.0114 | 2/6 | 0.4375 | 1.0000 | 0 / 0 of 6 |
| §8.1 | pr_auc | Wilcoxon | B1c | in-domain | 3 | +0.0001 | 2/3 | 0.7500 | 1.0000 | 0 / 0 of 3 |
| §8.1 | pr_auc | Wilcoxon | B1c | cross-domain | 6 | -0.0829 | 1/6 | 0.0625 | 0.5000 | 0 / 0 of 6 |
| §8.1 | pr_auc | Wilcoxon | B2c | in-domain | 3 | +0.0002 | 3/3 | 0.2500 | 1.0000 | 0 / 0 of 3 |
| §8.1 | pr_auc | Wilcoxon | B2c | cross-domain | 6 | -0.0388 | 1/6 | 0.0625 | 0.5000 | 0 / 1 of 6 |
| §8.1 | pr_auc | Wilcoxon | T3 | in-domain | 6 | -0.0002 | 2/6 | 0.3125 | 1.0000 | 0 / 0 of 6 |
| §8.1 | pr_auc | Wilcoxon | T3 | cross-domain | 6 | -0.0761 | 0/6 | 0.0312 | 0.3125 | 0 / 0 of 6 |
| §8.1 | pr_auc | Wilcoxon | T4 | in-domain | 6 | -0.0001 | 2/6 | 0.5625 | 1.0000 | 0 / 0 of 6 |
| §8.1 | pr_auc | Wilcoxon | T4 | cross-domain | 6 | -0.0689 | 0/6 | 0.0312 | 0.3125 | 0 / 0 of 6 |
| §8.1 | pr_auc | Friedman | T1/T2/T3/T4 | cross-domain | 6 | ranks T1 1.33, T2 1.67, T3 3.33, T4 3.67 | – | 0.0020 | **0.0060** | – |
| §8.1 | pr_auc | Friedman | T1/B1c/B2c | in-domain | 3 | ranks T1 2.67, B1c 1.67, B2c 1.67 | – | 0.3679 | 0.3679 | – |
| §8.1 | pr_auc | Friedman | T1/B1c/B2c | cross-domain | 6 | ranks T1 1.33, B1c 2.50, B2c 2.17 | – | 0.1146 | 0.2291 | – |
| §10.5 target-std vs source-std | macro_f1 | Wilcoxon | B1c | cross-domain | 10 | -0.0155 | 4/10 | 0.6953 | 0.6953 | 0 / 2 of 10 |
| §10.5 target-std vs source-std | macro_f1 | Wilcoxon | B2c | cross-domain | 10 | -0.0372 | 3/10 | 0.2754 | 0.5508 | 1 / 2 of 10 |
| §10.5 target-std vs source-std | macro_f1 | Wilcoxon | T1 | cross-domain | 10 | -0.1230 | 2/10 | 0.0840 | 0.2520 | 0 / 1 of 10 |
| §10.5 target-std vs source-std | pr_auc | Wilcoxon | B1c | cross-domain | 6 | -0.0146 | 2/6 | 0.6875 | 0.6875 | 0 / 2 of 6 |
| §10.5 target-std vs source-std | pr_auc | Wilcoxon | B2c | cross-domain | 6 | -0.0644 | 1/6 | 0.0625 | 0.1875 | 0 / 2 of 6 |
| §10.5 target-std vs source-std | pr_auc | Wilcoxon | T1 | cross-domain | 6 | -0.0937 | 1/6 | 0.1562 | 0.3125 | 0 / 1 of 6 |
| §8.2 trees | macro_f1 | Wilcoxon | B3 | in-domain | 7 | -0.0077 | 4/7 | 0.8125 | 1.0000 | 3 / 3 of 7 |
| §8.2 trees | macro_f1 | Wilcoxon | B3 | cross-domain | 10 | -0.1058 | 1/10 | 0.0488 | 0.1953 | 0 / 2 of 10 |
| §8.2 trees | macro_f1 | Wilcoxon | B4 | in-domain | 7 | -0.0009 | 5/7 | 0.8125 | 1.0000 | 4 / 0 of 7 |
| §8.2 trees | macro_f1 | Wilcoxon | B4 | cross-domain | 10 | -0.0777 | 2/10 | 0.1055 | 0.3164 | 0 / 2 of 10 |
| §8.2 trees | macro_f1 | Friedman | T1/B3/B4 | in-domain | 7 | ranks T1 2.29, B3 2.14, B4 1.57 | – | 0.3679 | 0.3679 | – |
| §8.2 trees | macro_f1 | Friedman | T1/B3/B4 | cross-domain | 10 | ranks T1 1.30, B3 2.50, B4 2.20 | – | 0.0202 | **0.0405** | – |
| §8.2 trees | pr_auc | Wilcoxon | B3 | in-domain | 3 | +0.0007 | 2/3 | 0.5000 | 0.5000 | 1 / 0 of 3 |
| §8.2 trees | pr_auc | Wilcoxon | B3 | cross-domain | 6 | -0.0473 | 1/6 | 0.0938 | 0.2812 | 0 / 0 of 6 |
| §8.2 trees | pr_auc | Wilcoxon | B4 | in-domain | 3 | +0.0017 | 3/3 | 0.2500 | 0.5000 | 2 / 0 of 3 |
| §8.2 trees | pr_auc | Wilcoxon | B4 | cross-domain | 6 | -0.1005 | 0/6 | 0.0312 | 0.1250 | 0 / 1 of 6 |
| §8.2 trees | pr_auc | Friedman | T1/B3/B4 | in-domain | 3 | ranks T1 2.67, B3 2.33, B4 1.00 | – | 0.0970 | 0.0970 | – |
| §8.2 trees | pr_auc | Friedman | T1/B3/B4 | cross-domain | 6 | ranks T1 1.17, B3 2.00, B4 2.83 | – | 0.0155 | **0.0310** | – |
| §10.8 DANN | macro_f1 | Wilcoxon | T5 | in-domain | 10 | -0.0121 | 3/10 | 0.1309 | 0.2617 | 0 / 1 of 10 |
| §10.8 DANN | macro_f1 | Wilcoxon | T5 | cross-domain | 10 | -0.0526 | 3/10 | 0.1934 | 0.2617 | 0 / 0 of 10 |
| §10.8 DANN | pr_auc | Wilcoxon | T5 | in-domain | 6 | -0.0026 | 0/6 | 0.0312 | 0.0625 | 0 / 3 of 6 |
| §10.8 DANN | pr_auc | Wilcoxon | T5 | cross-domain | 6 | +0.0020 | 2/6 | 1.0000 | 1.0000 | 0 / 0 of 6 |
| §8.1 supplementary | pr_auc | Friedman | T1/T3/T4 | cross-domain | 6 | ranks T1 1.00, T3 2.33, T4 2.67 | – | 0.0094 | **0.0188** | – |
| §8.1 supplementary | macro_f1 | Friedman | T1/T3/T4 | cross-domain | 10 | ranks T1 1.70, T3 2.00, T4 2.30 | – | 0.4066 | 0.4066 | – |
| §10.8 DANN (A) | pr_auc | Friedman | T1/T3/T4/T5 | cross-domain | 6 | ranks T1 1.33, T3 2.83, T4 3.17, T5 2.67 | – | 0.0719 | 0.1438 | – |
| §10.8 DANN (A) | macro_f1 | Friedman | T1/T3/T4/T5 | cross-domain | 10 | ranks T1 2.00, T3 2.60, T4 2.80, T5 2.60 | – | 0.5399 | 0.5399 | – |

- Across-cell tests: two-sided exact Wilcoxon signed-rank on per-cell seed means; Friedman omnibus over models (mean rank, 1 = best). Per-cell tests: paired t-tests over 5 seeds; the last column counts cells with Holm-adjusted p < 0.05 by direction of the difference.
- Holm–Bonferroni within each (family, metric, level); the families were pre-registered separately (docs/SPLIT_PLAN.md §8.1, §8.2, §10.5, §10.8). Bold: Holm-adjusted p < 0.05.
- §10.5 rows: B = target-statistics standardization, T1 column = source standardization of the same model.
- Markdown shows macro-F1 and PR-AUC; the CSV also has balanced accuracy.
