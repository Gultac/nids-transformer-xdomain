# Table 10. Label-shift correction (BBSE) on the cross-domain test sets (post hoc, SPLIT_PLAN §11 E1)

| Model | Direction | macro-F1 uncorrected | macro-F1 BBSE | macro-F1 oracle prior | bal. acc. uncorrected | bal. acc. BBSE | bal. acc. oracle prior | PR-AUC uncorrected | PR-AUC BBSE | PR-AUC oracle prior | L1 prior error (BBSE) | ridge solutions |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Transformer (T1)** | **mean over directions** | 0.387 | 0.372 (p_Holm 0.863) | 0.386 | 0.428 | 0.420 (p_Holm 0.967) | 0.419 | 0.389 | 0.385 | 0.389 | 0.446 | 0/50 |
| Transformer (T1) | CIC17→CIC18 | 0.235 | 0.220 | 0.230 | 0.233 | 0.222 | 0.229 | – | – | – | 0.386 ± 0.022 | 0/5 |
| Transformer (T1) | CIC18→CIC17 | 0.243 | 0.240 | 0.244 | 0.269 | 0.262 | 0.258 | – | – | – | 0.160 ± 0.049 | 0/5 |
| Transformer (T1) | UNSW→ToN | 0.560 | 0.548 | 0.560 | 0.581 | 0.561 | 0.562 | 0.819 | 0.819 | 0.819 | 0.262 ± 0.454 | 0/5 |
| Transformer (T1) | UNSW→NF-CIC18 | 0.150 | 0.101 | 0.155 | 0.447 | 0.460 | 0.449 | 0.126 | 0.126 | 0.126 | 1.618 ± 0.199 | 0/5 |
| Transformer (T1) | ToN→UNSW | 0.485 | 0.508 | 0.510 | 0.504 | 0.526 | 0.524 | 0.115 | 0.115 | 0.115 | 0.131 ± 0.125 | 0/5 |
| Transformer (T1) | ToN→NF-CIC18 | 0.581 | 0.477 | 0.502 | 0.567 | 0.500 | 0.512 | 0.142 | 0.119 | 0.142 | 0.168 ± 0.023 | 0/5 |
| Transformer (T1) | NF-CIC18→UNSW | 0.592 | 0.599 | 0.599 | 0.584 | 0.581 | 0.582 | 0.241 | 0.241 | 0.241 | 0.081 ± 0.050 | 0/5 |
| Transformer (T1) | NF-CIC18→ToN | 0.700 | 0.711 | 0.713 | 0.704 | 0.697 | 0.700 | 0.890 | 0.890 | 0.890 | 0.098 ± 0.062 | 0/5 |
| Transformer (T1) | ToN→NF-CIC18 (fam.) | 0.191 | 0.191 | 0.191 | 0.199 | 0.200 | 0.200 | – | – | – | 0.164 ± 0.001 | 0/5 |
| Transformer (T1) | NF-CIC18→ToN (fam.) | 0.129 | 0.131 | 0.158 | 0.196 | 0.188 | 0.177 | – | – | – | 1.385 ± 0.083 | 0/5 |
| **MLP (B1c)** | **mean over directions** | 0.317 | 0.292 (p_Holm 0.863) | 0.342 | 0.357 | 0.352 (p_Holm 0.967) | 0.362 | 0.306 | 0.300 | 0.306 | 0.617 | 0/50 |
| MLP (B1c) | CIC17→CIC18 | 0.191 | 0.176 | 0.188 | 0.191 | 0.181 | 0.189 | – | – | – | 0.394 ± 0.002 | 0/5 |
| MLP (B1c) | CIC18→CIC17 | 0.162 | 0.151 | 0.162 | 0.225 | 0.218 | 0.224 | – | – | – | 0.822 ± 0.042 | 0/5 |
| MLP (B1c) | UNSW→ToN | 0.259 | 0.281 | 0.353 | 0.422 | 0.416 | 0.366 | 0.677 | 0.677 | 0.677 | 1.208 ± 0.082 | 0/5 |
| MLP (B1c) | UNSW→NF-CIC18 | 0.315 | 0.151 | 0.348 | 0.333 | 0.335 | 0.360 | 0.057 | 0.057 | 0.057 | 0.905 ± 0.253 | 0/5 |
| MLP (B1c) | ToN→UNSW | 0.433 | 0.456 | 0.464 | 0.418 | 0.456 | 0.470 | 0.054 | 0.054 | 0.054 | 0.132 ± 0.113 | 0/5 |
| MLP (B1c) | ToN→NF-CIC18 | 0.596 | 0.477 | 0.501 | 0.574 | 0.500 | 0.512 | 0.158 | 0.124 | 0.158 | 0.179 ± 0.000 | 0/5 |
| MLP (B1c) | NF-CIC18→UNSW | 0.457 | 0.461 | 0.462 | 0.452 | 0.459 | 0.461 | 0.051 | 0.051 | 0.051 | 0.081 ± 0.072 | 0/5 |
| MLP (B1c) | NF-CIC18→ToN | 0.469 | 0.472 | 0.553 | 0.581 | 0.579 | 0.608 | 0.839 | 0.839 | 0.839 | 0.796 ± 0.141 | 0/5 |
| MLP (B1c) | ToN→NF-CIC18 (fam.) | 0.191 | 0.191 | 0.191 | 0.199 | 0.200 | 0.199 | – | – | – | 0.165 ± 0.003 | 0/5 |
| MLP (B1c) | NF-CIC18→ToN (fam.) | 0.100 | 0.111 | 0.203 | 0.179 | 0.172 | 0.231 | – | – | – | 1.491 ± 0.012 | 0/5 |
| **CNN-LSTM (B2c)** | **mean over directions** | 0.329 | 0.315 (p_Holm 0.773) | 0.341 | 0.384 | 0.375 (p_Holm 0.801) | 0.380 | 0.350 | 0.347 | 0.350 | 0.581 | 0/50 |
| CNN-LSTM (B2c) | CIC17→CIC18 | 0.192 | 0.179 | 0.188 | 0.193 | 0.184 | 0.190 | – | – | – | 0.393 ± 0.004 | 0/5 |
| CNN-LSTM (B2c) | CIC18→CIC17 | 0.174 | 0.174 | 0.174 | 0.178 | 0.178 | 0.177 | – | – | – | 0.232 ± 0.003 | 0/5 |
| CNN-LSTM (B2c) | UNSW→ToN | 0.432 | 0.445 | 0.446 | 0.483 | 0.474 | 0.458 | 0.755 | 0.755 | 0.755 | 0.643 ± 0.111 | 0/5 |
| CNN-LSTM (B2c) | UNSW→NF-CIC18 | 0.120 | 0.074 | 0.122 | 0.379 | 0.385 | 0.370 | 0.074 | 0.074 | 0.074 | 1.648 ± 0.119 | 0/5 |
| CNN-LSTM (B2c) | ToN→UNSW | 0.527 | 0.482 | 0.520 | 0.528 | 0.502 | 0.520 | 0.124 | 0.106 | 0.124 | 0.177 ± 0.065 | 0/5 |
| CNN-LSTM (B2c) | ToN→NF-CIC18 | 0.544 | 0.486 | 0.518 | 0.550 | 0.500 | 0.518 | 0.121 | 0.122 | 0.121 | 0.122 ± 0.064 | 0/5 |
| CNN-LSTM (B2c) | NF-CIC18→UNSW | 0.573 | 0.559 | 0.562 | 0.570 | 0.549 | 0.550 | 0.205 | 0.205 | 0.205 | 0.047 ± 0.027 | 0/5 |
| CNN-LSTM (B2c) | NF-CIC18→ToN | 0.438 | 0.435 | 0.473 | 0.583 | 0.582 | 0.583 | 0.821 | 0.821 | 0.821 | 0.950 ± 0.075 | 0/5 |
| CNN-LSTM (B2c) | ToN→NF-CIC18 (fam.) | 0.188 | 0.190 | 0.190 | 0.194 | 0.198 | 0.197 | – | – | – | 0.128 ± 0.028 | 0/5 |
| CNN-LSTM (B2c) | NF-CIC18→ToN (fam.) | 0.097 | 0.127 | 0.216 | 0.187 | 0.195 | 0.239 | – | – | – | 1.471 ± 0.028 | 0/5 |
| **Random Forest (B3)** | **mean over directions** | 0.278 | 0.270 (p_Holm 0.049) | 0.330 | 0.377 | 0.373 (p_Holm 0.801) | 0.391 | 0.342 | 0.336 | 0.342 | 0.669 | 0/50 |
| Random Forest (B3) | CIC17→CIC18 | 0.176 | 0.148 | 0.169 | 0.182 | 0.167 | 0.178 | – | – | – | 0.401 ± 0.000 | 0/5 |
| Random Forest (B3) | CIC18→CIC17 | 0.165 | 0.153 | 0.159 | 0.172 | 0.166 | 0.170 | – | – | – | 0.281 ± 0.003 | 0/5 |
| Random Forest (B3) | UNSW→ToN | 0.451 | 0.434 | 0.434 | 0.507 | 0.500 | 0.500 | 0.723 | 0.723 | 0.723 | 0.449 ± 0.012 | 0/5 |
| Random Forest (B3) | UNSW→NF-CIC18 | 0.093 | 0.082 | 0.100 | 0.504 | 0.500 | 0.507 | 0.056 | 0.056 | 0.056 | 1.803 ± 0.010 | 0/5 |
| Random Forest (B3) | ToN→UNSW | 0.477 | 0.477 | 0.477 | 0.500 | 0.500 | 0.500 | 0.059 | 0.130 | 0.059 | 0.178 ± 0.000 | 0/5 |
| Random Forest (B3) | ToN→NF-CIC18 | 0.479 | 0.477 | 0.477 | 0.498 | 0.500 | 0.500 | 0.179 | 0.124 | 0.179 | 0.179 ± 0.000 | 0/5 |
| Random Forest (B3) | NF-CIC18→UNSW | 0.477 | 0.477 | 0.477 | 0.500 | 0.500 | 0.500 | 0.177 | 0.130 | 0.177 | 0.178 ± 0.000 | 0/5 |
| Random Forest (B3) | NF-CIC18→ToN | 0.198 | 0.188 | 0.633 | 0.503 | 0.500 | 0.624 | 0.855 | 0.855 | 0.855 | 1.523 ± 0.006 | 0/5 |
| Random Forest (B3) | ToN→NF-CIC18 (fam.) | 0.191 | 0.191 | 0.191 | 0.200 | 0.200 | 0.200 | – | – | – | 0.170 ± 0.000 | 0/5 |
| Random Forest (B3) | NF-CIC18→ToN (fam.) | 0.076 | 0.076 | 0.187 | 0.200 | 0.200 | 0.230 | – | – | – | 1.528 ± 0.000 | 0/5 |
| **XGBoost (B4)** | **mean over directions** | 0.303 | 0.293 (p_Holm 0.773) | 0.323 | 0.370 | 0.381 (p_Holm 0.967) | 0.371 | 0.288 | 0.312 | 0.288 | 0.642 | 0/50 |
| XGBoost (B4) | CIC17→CIC18 | 0.174 | 0.149 | 0.167 | 0.181 | 0.167 | 0.176 | – | – | – | 0.400 ± 0.005 | 0/5 |
| XGBoost (B4) | CIC18→CIC17 | 0.271 | 0.180 | 0.219 | 0.255 | 0.181 | 0.205 | – | – | – | 0.255 ± 0.001 | 0/5 |
| XGBoost (B4) | UNSW→ToN | 0.368 | 0.511 | 0.571 | 0.427 | 0.516 | 0.573 | 0.719 | 0.719 | 0.719 | 0.770 ± 0.196 | 0/5 |
| XGBoost (B4) | UNSW→NF-CIC18 | 0.191 | 0.098 | 0.200 | 0.401 | 0.507 | 0.383 | 0.058 | 0.058 | 0.058 | 1.480 ± 0.083 | 0/5 |
| XGBoost (B4) | ToN→UNSW | 0.477 | 0.477 | 0.477 | 0.500 | 0.500 | 0.500 | 0.053 | 0.130 | 0.053 | 0.178 ± 0.000 | 0/5 |
| XGBoost (B4) | ToN→NF-CIC18 | 0.476 | 0.477 | 0.477 | 0.496 | 0.500 | 0.500 | 0.063 | 0.124 | 0.063 | 0.179 ± 0.000 | 0/5 |
| XGBoost (B4) | NF-CIC18→UNSW | 0.486 | 0.477 | 0.478 | 0.504 | 0.500 | 0.501 | 0.106 | 0.112 | 0.106 | 0.176 ± 0.003 | 0/5 |
| XGBoost (B4) | NF-CIC18→ToN | 0.313 | 0.297 | 0.305 | 0.539 | 0.542 | 0.442 | 0.731 | 0.731 | 0.731 | 1.292 ± 0.019 | 0/5 |
| XGBoost (B4) | ToN→NF-CIC18 (fam.) | 0.191 | 0.191 | 0.191 | 0.200 | 0.200 | 0.200 | – | – | – | 0.169 ± 0.000 | 0/5 |
| XGBoost (B4) | NF-CIC18→ToN (fam.) | 0.079 | 0.076 | 0.144 | 0.201 | 0.200 | 0.226 | – | – | – | 1.526 ± 0.000 | 0/5 |

- Training-free: the saved final models; weights w from the source-val confusion matrix and the predicted label distribution on the unlabeled target DA pool (Lipton et al., 2018). Decision rule: argmax (family tasks), the stored source-val threshold (binary), for uncorrected and corrected alike.
- Oracle prior: the same correction with the TRUE target-test prior. A diagnostic upper bound that uses target labels; never a method.
- Mean over 5 seeds per direction; model rows: mean over the 10 directions (PR-AUC: 6 binary directions), with the Holm-adjusted p of the two-sided exact Wilcoxon BBSE vs uncorrected (Holm over the 5 models, per metric).
- PR-AUC is unchanged by construction when both weights are positive (monotone rescaling of P(attack)).
- L1 prior error: sum_j |q_hat_j - q_j| between the BBSE prior estimate and the true target-test prior, mean ± std over seeds. Ridge solutions: cond(C) > 1e6 (RLLS-style regularisation towards w = 1).
- Post-hoc analysis, pre-registered before it was run; target labels are used only for scoring and the oracle row.
