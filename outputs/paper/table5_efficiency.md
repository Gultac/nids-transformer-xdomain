# Table 5. Efficiency (selected sizes)

| Model | Input (features / classes) | Params (NN) / nodes (trees) | FLOPs per flow (NN) / comparisons per flow (trees) | Model size (KiB) | GPU batch ms/1k, FP32 / AMP | CPU 1 thread, batch ms/1k | CPU 1 thread, single ms/1k | GPU infer mem, batch 16k (MB) | Train time per run (s, median) | Peak train mem (MB, median) |
|---|---|---|---|---|---|---|---|---|---|---|
| Transformer (T1) | 61 / 6 | 21,286 | 3.02 M | 92 | 11.4 / 6.8 | 337.1 | 1138 | 881 | 271 (GPU) | 877 |
| Transformer (T1) | 46 / 2 | 20,194 | 2.11 M | 88 | 11.4 / 6.6 | 265.8 | 1080 | 670 | 213 (GPU) | 662 |
| Transformer (T1) | 46 / 5 | 20,293 | 2.11 M | 88 | 11.3 / 6.6 | 265.3 | 1080 | 670 | 239 (GPU) | 660 |
| MLP | 61 / 6 | 58,310 | 0.11 M | 238 | 0.5 / 0.7 | 2.2 | 206 | 45 | 40 (GPU) | 291 |
| MLP | 46 / 2 | 54,210 | 0.11 M | 222 | 0.5 / 0.8 | 2.1 | 202 | 44 | 39 (GPU) | 226 |
| MLP | 46 / 5 | 54,405 | 0.11 M | 223 | 0.5 / 0.7 | 2.1 | 207 | 44 | 31 (GPU) | 222 |
| CNN-LSTM | 61 / 6 | 166,086 | 10.90 M | 657 | 16.7 / 3.7 | 256.5 | 1091 | 6118 | 193 (GPU) | 3318 |
| CNN-LSTM | 46 / 2 | 165,826 | 8.32 M | 656 | 8.7 / 3.1 | 168.6 | 1007 | 4718 | 209 (GPU) | 2551 |
| CNN-LSTM | 46 / 5 | 166,021 | 8.32 M | 656 | 14.2 / 3.0 | 158.2 | 1007 | 4718 | 192 (GPU) | 2550 |
| Random Forest | 61 / 6 | 712,696 | 2,615 | 78,034 | – | 39.9 | 15280 | – | 231 (CPU) | – |
| Random Forest | 46 / 2 | 34,278 | 831 | 2,754 | – | 17.7 | 12211 | – | 169 (CPU) | – |
| Random Forest | 46 / 5 | 15,260,892 | 2,356 | 1,550,019 | – | 31.4 | 12898 | – | 124 (CPU) | – |
| XGBoost | 61 / 6 | 78,322 | 5,431 | 3,652 | – | 31.8 | 734 | – | 120 (CPU) | – |
| XGBoost | 46 / 2 | 7,512 | 811 | 499 | – | 6.8 | 469 | – | 50 (CPU) | – |
| XGBoost | 46 / 5 | 280,963 | 10,700 | 10,326 | – | 53.5 | 897 | – | 87 (CPU) | – |

- Latency: ms per 1,000 flows (batch = one batch of 1,000; single = 1,000 sequential one-flow calls), model forward only, median of 20 repeats; GPU = Kaggle T4, CPU = Kaggle CPU with 1 thread.
- Trees: parameters are not defined; nodes over all trees and split comparisons per flow are reported in their own units and are not comparable one-to-one with parameters/FLOPs. Tree efficiency was measured on one config per input shape (cic2017, nf_unsw binary, nf_ton family; seed 0).
- Train time: NN = GPU training time per final run (T4); trees = CPU fit time per run (Kaggle CPU, all cores).
- Wording (decided 2026-10-27): the transformer is lighter than the CNN-LSTM in parameters, FLOPs, size and GPU memory, not in latency, and is not lighter than the MLP on any metric.
