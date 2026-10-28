# Table 7. CIC-IDS2017 → CSE-CIC-IDS2018, all models, with Kilic & Sengul (IEEE Access 2026) as reference

| Model | Reported variant | In-domain accuracy | In-domain macro-F1 | Cross-dataset accuracy | Cross-dataset macro-F1 |
|---|---|---|---|---|---|
| Transformer, CE (DG) | yes | 0.998 ± 0.000 | 0.940 ± 0.003 | 0.805 ± 0.010 | 0.235 ± 0.079 |
| Transformer, LA (DG) | no | 0.973 ± 0.021 | 0.747 ± 0.012 | 0.761 ± 0.097 | 0.301 ± 0.072 |
| Transformer, CE + MMD (DA) | yes | 0.998 ± 0.000 | 0.941 ± 0.002 | 0.734 ± 0.034 | 0.303 ± 0.066 |
| Transformer, CE + CORAL (DA) | yes | 0.998 ± 0.000 | 0.942 ± 0.001 | 0.751 ± 0.058 | 0.274 ± 0.049 |
| Transformer, CE + DANN (DA) | yes | 0.998 ± 0.001 | 0.931 ± 0.010 | 0.716 ± 0.054 | 0.253 ± 0.016 |
| MLP, CE | yes | 0.998 ± 0.000 | 0.940 ± 0.000 | 0.798 ± 0.004 | 0.191 ± 0.003 |
| MLP, LA | no | 0.967 ± 0.005 | 0.712 ± 0.026 | 0.737 ± 0.040 | 0.182 ± 0.013 |
| CNN-LSTM, CE | yes | 0.998 ± 0.000 | 0.939 ± 0.001 | 0.800 ± 0.001 | 0.192 ± 0.006 |
| CNN-LSTM, LA | no | 0.978 ± 0.007 | 0.750 ± 0.045 | 0.743 ± 0.035 | 0.181 ± 0.021 |
| Random Forest, argmax | yes | 0.999 ± 0.000 | 0.950 ± 0.001 | 0.799 ± 0.000 | 0.176 ± 0.000 |
| Random Forest, post-hoc LA | no | 0.985 ± 0.000 | 0.707 ± 0.000 | 0.509 ± 0.025 | 0.229 ± 0.034 |
| XGBoost, argmax | yes | 0.999 ± 0.000 | 0.950 ± 0.002 | 0.800 ± 0.002 | 0.174 ± 0.006 |
| XGBoost, post-hoc LA | no | 0.997 ± 0.000 | 0.865 ± 0.002 | 0.819 ± 0.025 | 0.228 ± 0.045 |
| Majority class (always Benign) | reference | 0.848 | 0.153 | 0.797 | 0.148 |
| Kilic & Sengul 2026: RF | reference (abstract) | near-perfect | ≈ 0.90 | high | 0.127 |
| Kilic & Sengul 2026: XGBoost | reference (abstract) | near-perfect | ≈ 0.90 | high | 0.119 |
| Kilic & Sengul 2026: RF, SHAP-guided feature reduction | reference (abstract) | – | – | – | 0.166 |
| Kilic & Sengul 2026: RF, + port removal | reference (abstract) | – | – | – | 0.207 |
| Kilic & Sengul 2026: XGBoost, feature reduction | reference (abstract) | – | – | – | no gain |

- Mean ± std over 5 seeds. Chance macro-F1 = 0.167 (6 families).
- Reference values are from the abstract of Kilic & Sengul only and are not comparable one-to-one: our cleaning (duplicates, label conflicts, negative rows; 61 vs their 80 features), our 6-family mapping with dropped/known-invalid classes, our caps and stratified splits.
- Cross-dataset accuracy is close to the always-Benign accuracy for every model.
