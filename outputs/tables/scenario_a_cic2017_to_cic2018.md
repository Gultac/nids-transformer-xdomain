# Scenario A: CIC-IDS2017 → CSE-CIC-IDS2018 (6 families), all models

Mean ± std over 5 seeds. In-domain = cic2017 test set; cross-dataset = cic2018 test set. \* = the variant reported in the main tables (pre-registered loss / decision rule, source val only). Chance-level macro-F1 (stratified random predictor) = 0.167. Majority-class (all Benign) accuracy: in-domain 0.848, cross-dataset 0.797.

| Model | In-domain accuracy | In-domain macro-F1 | Cross-dataset accuracy | Cross-dataset macro-F1 |
|---|---:|---:|---:|---:|
| Transformer, CE (DG) * | 0.998 ± 0.000 | 0.940 ± 0.003 | 0.805 ± 0.010 | 0.235 ± 0.079 |
| Transformer, LA (DG) | 0.973 ± 0.021 | 0.747 ± 0.012 | 0.761 ± 0.097 | 0.301 ± 0.072 |
| Transformer, CE + MMD (DA) * | 0.998 ± 0.000 | 0.941 ± 0.002 | 0.734 ± 0.034 | 0.303 ± 0.066 |
| Transformer, CE + CORAL (DA) * | 0.998 ± 0.000 | 0.942 ± 0.001 | 0.751 ± 0.058 | 0.274 ± 0.049 |
| Transformer, CE + DANN (DA) * | 0.998 ± 0.001 | 0.931 ± 0.010 | 0.716 ± 0.054 | 0.253 ± 0.016 |
| MLP, CE * | 0.998 ± 0.000 | 0.940 ± 0.000 | 0.798 ± 0.004 | 0.191 ± 0.003 |
| MLP, LA | 0.967 ± 0.005 | 0.712 ± 0.026 | 0.737 ± 0.040 | 0.182 ± 0.013 |
| CNN-LSTM, CE * | 0.998 ± 0.000 | 0.939 ± 0.001 | 0.800 ± 0.001 | 0.192 ± 0.006 |
| CNN-LSTM, LA | 0.978 ± 0.007 | 0.750 ± 0.045 | 0.743 ± 0.035 | 0.181 ± 0.021 |
| Random Forest, argmax * | 0.999 ± 0.000 | 0.950 ± 0.001 | 0.799 ± 0.000 | 0.176 ± 0.000 |
| Random Forest, post-hoc LA | 0.985 ± 0.000 | 0.707 ± 0.000 | 0.509 ± 0.025 | 0.229 ± 0.034 |
| XGBoost, argmax * | 0.999 ± 0.000 | 0.950 ± 0.002 | 0.800 ± 0.002 | 0.174 ± 0.006 |
| XGBoost, post-hoc LA | 0.997 ± 0.000 | 0.865 ± 0.002 | 0.819 ± 0.025 | 0.228 ± 0.045 |
| *Majority class (always Benign)* | 0.848 | 0.153 | 0.797 | 0.148 |

**Reference values (not comparable one-to-one; reported values from the abstract of Kilic & Sengul, IEEE Access 2026):**

| Reference | In-domain accuracy | In-domain macro-F1 | Cross-dataset accuracy | Cross-dataset macro-F1 |
|---|---:|---:|---:|---:|
| Kilic & Sengul 2026: RF | near-perfect | ≈ 0.90 | high | 0.127 |
| Kilic & Sengul 2026: XGBoost | near-perfect | ≈ 0.90 | high | 0.119 |
| Kilic & Sengul 2026: RF, SHAP-guided feature reduction | – | – | – | 0.166 |
| Kilic & Sengul 2026: RF, + port removal | – | – | – | 0.207 |
| Kilic & Sengul 2026: XGBoost, feature reduction | – | – | – | no gain |

**Protocol differences to state with the reference values:**
- **Cleaning (ours):** exact duplicates and label conflicts removed, rows with negative `Fwd Seg Size Min` dropped, documented redundant-column exceptions; **61 features** vs their unified **80-feature** CICFlowMeter space (Flow ID, IPs and Timestamp removed in both).
- **Labels:** our **6-family** mapping (Benign, DoS, DDoS, BruteForce, Web, Botnet); BruteForce is SSH-only on the 2017 side; known-invalid classes dropped. Their label set differs.
- **Sampling:** caps (benign 500k, 100k per family, water-filling), our stratified splits and test-set sampling; macro-F1 is over the 6 families present.
- **Source of their values:** the abstract only (not checked against the full text).
