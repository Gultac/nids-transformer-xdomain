# Table 4. Adaptation ablation: cross-domain results

| Metric | Direction | Transformer (T1) | Transformer, LA (T2) | Transformer, CE + MMD (T3) | Transformer, CE + CORAL (T4) | Transformer, CE + DANN (T5) | T1, target-statistics standardization |
|---|---|---|---|---|---|---|---|
| macro_f1 | CIC17→CIC18 | 0.235 ± 0.079 | 0.301 ± 0.072 | 0.303 ± 0.066 | 0.274 ± 0.049 | 0.253 ± 0.016 | 0.166 ± 0.006 |
| macro_f1 | CIC18→CIC17 | 0.243 ± 0.039 | 0.220 ± 0.015 | 0.273 ± 0.051 | 0.266 ± 0.090 | 0.236 ± 0.074 | 0.183 ± 0.032 |
| macro_f1 | UNSW→ToN | 0.554 ± 0.170 | 0.550 ± 0.152 | 0.434 ± 0.237 | 0.531 ± 0.167 | 0.306 ± 0.159 | 0.173 ± 0.006 |
| macro_f1 | UNSW→NF-CIC18 | 0.178 ± 0.115 | 0.110 ± 0.013 | 0.265 ± 0.184 | 0.247 ± 0.104 | 0.381 ± 0.147 | 0.475 ± 0.002 |
| macro_f1 | ToN→UNSW | 0.489 ± 0.027 | 0.400 ± 0.064 | 0.392 ± 0.026 | 0.338 ± 0.061 | 0.446 ± 0.131 | 0.528 ± 0.082 |
| macro_f1 | ToN→NF-CIC18 | 0.581 ± 0.048 | 0.494 ± 0.059 | 0.425 ± 0.034 | 0.380 ± 0.017 | 0.494 ± 0.183 | 0.425 ± 0.039 |
| macro_f1 | NF-CIC18→UNSW | 0.589 ± 0.038 | 0.606 ± 0.085 | 0.449 ± 0.038 | 0.332 ± 0.078 | 0.595 ± 0.145 | 0.202 ± 0.147 |
| macro_f1 | NF-CIC18→ToN | 0.707 ± 0.049 | 0.721 ± 0.100 | 0.453 ± 0.032 | 0.610 ± 0.036 | 0.377 ± 0.122 | 0.232 ± 0.024 |
| macro_f1 | ToN→NF-CIC18 (fam.) | 0.191 ± 0.001 | 0.190 ± 0.001 | 0.151 ± 0.010 | 0.149 ± 0.006 | 0.189 ± 0.006 | 0.191 ± 0.002 |
| macro_f1 | NF-CIC18→ToN (fam.) | 0.129 ± 0.013 | 0.161 ± 0.034 | 0.092 ± 0.008 | 0.133 ± 0.006 | 0.094 ± 0.040 | 0.092 ± 0.025 |
| macro_f1 | mean over directions | 0.390 | 0.375 | 0.324 | 0.326 | 0.337 | 0.267 |
| macro_f1 | mean in-domain (source test), same 10 directions | 0.930 | 0.900 | 0.929 | 0.928 | 0.917 | – |
| pr_auc | UNSW→ToN | 0.819 ± 0.095 | 0.807 ± 0.072 | 0.762 ± 0.098 | 0.775 ± 0.049 | 0.730 ± 0.097 | 0.633 ± 0.007 |
| pr_auc | UNSW→NF-CIC18 | 0.126 ± 0.102 | 0.122 ± 0.128 | 0.111 ± 0.076 | 0.087 ± 0.033 | 0.073 ± 0.013 | 0.081 ± 0.018 |
| pr_auc | ToN→UNSW | 0.115 ± 0.064 | 0.067 ± 0.013 | 0.067 ± 0.005 | 0.062 ± 0.011 | 0.213 ± 0.165 | 0.263 ± 0.205 |
| pr_auc | ToN→NF-CIC18 | 0.142 ± 0.035 | 0.112 ± 0.041 | 0.063 ± 0.012 | 0.059 ± 0.010 | 0.138 ± 0.089 | 0.062 ± 0.011 |
| pr_auc | NF-CIC18→UNSW | 0.241 ± 0.084 | 0.260 ± 0.113 | 0.065 ± 0.014 | 0.056 ± 0.009 | 0.405 ± 0.040 | 0.046 ± 0.000 |
| pr_auc | NF-CIC18→ToN | 0.890 ± 0.011 | 0.897 ± 0.049 | 0.810 ± 0.022 | 0.880 ± 0.015 | 0.785 ± 0.041 | 0.685 ± 0.035 |
| pr_auc | mean over directions | 0.389 | 0.377 | 0.313 | 0.320 | 0.391 | 0.295 |

- T1: CE, no adaptation. T2: logit-adjusted CE. T3/T4/T5: CE + MMD / CORAL / DANN with unlabeled target data from the DA pool (one model per direction). T5 (DANN, §10.8) was added after the week-2 results, pre-registered before it was run. Target-statistics standardization: the saved T1 models, inputs standardized with target-pool statistics instead of source-train statistics (training-free).
- Mean ± std over 5 seeds; macro-F1 over all 10 directions, PR-AUC over the 6 binary directions.
