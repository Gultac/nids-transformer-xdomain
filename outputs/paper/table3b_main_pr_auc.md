# Table 3b. PR-AUC (attack class), binary task

| Setting | Source | Test set | Transformer (T1) | MLP | CNN-LSTM | Random Forest | XGBoost | Prevalence |
|---|---|---|---|---|---|---|---|---|
| in-domain | NF-UNSW-NB15-v3 | NF-UNSW-NB15-v3 | **1.000 ± 0.000** | **1.000 ± 0.000** | **1.000 ± 0.000** | **1.000 ± 0.000** | **1.000 ± 0.000** | 0.089 |
| in-domain | NF-ToN-IoT-v3 | NF-ToN-IoT-v3 | 0.988 ± 0.000 | 0.989 ± 0.000 | 0.989 ± 0.000 | 0.988 ± 0.000 | **0.990 ± 0.000** | 0.768 |
| in-domain | NF-CSE-CIC-IDS2018-v3 | NF-CSE-CIC-IDS2018-v3 | 0.984 ± 0.000 | 0.984 ± 0.000 | 0.984 ± 0.000 | 0.986 ± 0.000 | **0.987 ± 0.000** | 0.089 |
| cross-domain | NF-UNSW-NB15-v3 | NF-ToN-IoT-v3 | **0.819 ± 0.095** | 0.677 ± 0.012 † | 0.755 ± 0.030 † | 0.723 ± 0.012 † | 0.719 ± 0.015 † | 0.768 |
| cross-domain | NF-UNSW-NB15-v3 | NF-CSE-CIC-IDS2018-v3 | **0.126 ± 0.102** | 0.057 ± 0.009 † | 0.074 ± 0.011 † | 0.056 ± 0.003 † | 0.058 ± 0.002 † | 0.089 |
| cross-domain | NF-ToN-IoT-v3 | NF-UNSW-NB15-v3 | 0.115 ± 0.064 | 0.054 ± 0.003 † | **0.124 ± 0.061** | 0.059 ± 0.007 † | 0.053 ± 0.002 † | 0.089 |
| cross-domain | NF-ToN-IoT-v3 | NF-CSE-CIC-IDS2018-v3 | 0.142 ± 0.035 | 0.158 ± 0.033 | 0.121 ± 0.013 | **0.179 ± 0.017** | 0.063 ± 0.004 † | 0.089 |
| cross-domain | NF-CSE-CIC-IDS2018-v3 | NF-UNSW-NB15-v3 | **0.241 ± 0.084** | 0.051 ± 0.002 † | 0.205 ± 0.049 | 0.177 ± 0.056 | 0.106 ± 0.019 | 0.089 |
| cross-domain | NF-CSE-CIC-IDS2018-v3 | NF-ToN-IoT-v3 | **0.890 ± 0.011** | 0.839 ± 0.017 | 0.821 ± 0.011 | 0.855 ± 0.017 | 0.731 ± 0.004 † | 0.768 |

- Mean ± std over 5 seeds. Prevalence = attack share of the test set = PR-AUC of a random ranking. † (Markdown only): mean below the prevalence. Bold: highest mean in the row (ties at 3 decimals all bold).
