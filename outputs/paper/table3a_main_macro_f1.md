# Table 3a. Macro-F1 in-domain and cross-domain, all models

| Setting | Source (task) | Test set | Transformer (T1) | MLP | CNN-LSTM | Random Forest | XGBoost | Chance | Always Benign |
|---|---|---|---|---|---|---|---|---|---|
| in-domain | CIC-IDS2017 (A, 6 families) | CIC-IDS2017 | 0.940 ± 0.003 | 0.940 ± 0.000 | 0.939 ± 0.001 | **0.950 ± 0.001** | **0.950 ± 0.002** | 0.167 | 0.153 |
| in-domain | CSE-CIC-IDS2018 (A, 6 families) | CSE-CIC-IDS2018 | 0.953 ± 0.002 | 0.922 ± 0.019 | 0.933 ± 0.014 | 0.954 ± 0.002 | **0.963 ± 0.001** | 0.167 | 0.148 |
| in-domain | NF-UNSW-NB15-v3 (B, binary) | NF-UNSW-NB15-v3 | 0.999 ± 0.000 | 0.999 ± 0.000 | 0.999 ± 0.000 | **1.000 ± 0.000** | **1.000 ± 0.000** | 0.500 | 0.477 |
| in-domain | NF-ToN-IoT-v3 (B, binary) | NF-ToN-IoT-v3 | **0.847 ± 0.012** | 0.836 ± 0.010 | 0.828 ± 0.004 | 0.795 ± 0.000 | 0.817 ± 0.001 | 0.500 | 0.188 |
| in-domain | NF-CSE-CIC-IDS2018-v3 (B, binary) | NF-CSE-CIC-IDS2018-v3 | 0.987 ± 0.000 | **0.988 ± 0.000** | 0.987 ± 0.000 | 0.983 ± 0.000 | **0.988 ± 0.000** | 0.500 | 0.477 |
| in-domain | NF-ToN-IoT-v3 (B, 5 families) | NF-ToN-IoT-v3 | **0.891 ± 0.011** | 0.880 ± 0.006 | 0.875 ± 0.005 | 0.852 ± 0.000 | 0.868 ± 0.001 | 0.200 | 0.076 |
| in-domain | NF-CSE-CIC-IDS2018-v3 (B, 5 families) | NF-CSE-CIC-IDS2018-v3 | 0.846 ± 0.002 | 0.852 ± 0.002 | 0.851 ± 0.004 | **0.874 ± 0.001** | 0.870 ± 0.002 | 0.200 | 0.191 |
| cross-domain | CIC-IDS2017 (A, 6 families) | CSE-CIC-IDS2018 | **0.235 ± 0.079** | 0.191 ± 0.003 | 0.192 ± 0.006 | 0.176 ± 0.000 | 0.174 ± 0.006 | 0.167 | 0.148 |
| cross-domain | CSE-CIC-IDS2018 (A, 6 families) | CIC-IDS2017 | 0.243 ± 0.039 | 0.162 ± 0.006 | 0.174 ± 0.001 | 0.165 ± 0.001 | **0.271 ± 0.004** | 0.167 | 0.153 |
| cross-domain | NF-UNSW-NB15-v3 (B, binary) | NF-ToN-IoT-v3 | **0.554 ± 0.170** | 0.240 ± 0.012 | 0.401 ± 0.033 | 0.196 ± 0.010 | 0.190 ± 0.001 | 0.500 | 0.188 |
| cross-domain | NF-UNSW-NB15-v3 (B, binary) | NF-CSE-CIC-IDS2018-v3 | 0.178 ± 0.115 | 0.420 ± 0.044 | 0.213 ± 0.055 | 0.341 ± 0.051 | **0.466 ± 0.020** | 0.500 | 0.477 |
| cross-domain | NF-ToN-IoT-v3 (B, binary) | NF-UNSW-NB15-v3 | 0.489 ± 0.027 | 0.435 ± 0.015 | **0.528 ± 0.070** | 0.477 ± 0.000 | 0.477 ± 0.000 | 0.500 | 0.477 |
| cross-domain | NF-ToN-IoT-v3 (B, binary) | NF-CSE-CIC-IDS2018-v3 | 0.581 ± 0.048 | **0.597 ± 0.007** | 0.544 ± 0.039 | 0.477 ± 0.000 | 0.476 ± 0.000 | 0.500 | 0.477 |
| cross-domain | NF-CSE-CIC-IDS2018-v3 (B, binary) | NF-UNSW-NB15-v3 | **0.589 ± 0.038** | 0.460 ± 0.006 | 0.573 ± 0.027 | 0.484 ± 0.004 | 0.485 ± 0.001 | 0.500 | 0.477 |
| cross-domain | NF-CSE-CIC-IDS2018-v3 (B, binary) | NF-ToN-IoT-v3 | **0.707 ± 0.049** | 0.465 ± 0.045 | 0.438 ± 0.025 | 0.257 ± 0.033 | 0.311 ± 0.001 | 0.500 | 0.188 |
| cross-domain | NF-ToN-IoT-v3 (B, 5 families) | NF-CSE-CIC-IDS2018-v3 | **0.191 ± 0.001** | **0.191 ± 0.000** | 0.188 ± 0.002 | **0.191 ± 0.000** | **0.191 ± 0.000** | 0.200 | 0.191 |
| cross-domain | NF-CSE-CIC-IDS2018-v3 (B, 5 families) | NF-ToN-IoT-v3 | **0.129 ± 0.013** | 0.100 ± 0.004 | 0.097 ± 0.009 | 0.076 ± 0.000 | 0.079 ± 0.000 | 0.200 | 0.076 |

- Mean ± std over 5 seeds; reported variants (T1, MLP, CNN-LSTM: CE; RF, XGBoost: argmax; pre-registered rules). Bold: highest mean in the row (ties at 3 decimals all bold).
- Chance: stratified random predictor, 1/K over the K classes present in the test set. Always Benign: macro-F1 of predicting Benign for every flow.
- No target data or labels are used for any model in this table (domain generalization).
