# Subsampling, split and experiment plan

Status: **agreed plan, not implemented yet** (2026-10-26). All counts come from the cleaning baseline (`outputs/clean/cleaning_summary.json`, cleaning v2/v3; v3 only adds `meta_*` columns). The per-class tables were computed exactly from those counts with the split and cap rules below.

---

## 1. Protocol

| Item | Decision |
|---|---|
| **Split** | One fixed stratified **70/15/15** train/val/test split per dataset, stratified on the original `attack` class. Per class: val = ⌊0.15·n⌋, test = ⌊0.15·n⌋, train = the rest. Fixed split seed `20261026`. |
| **Seeds** | The subsampling seed is fixed and separate from the split seed. The 5 training seeds change only model initialization and batch order, so **every run sees exactly the same rows**. |
| **Saved artifact** | A CPU "split" kernel writes one file per dataset: row id, split, `in_train_used`, `in_val_used`, `in_test_used`, `in_da_pool`. Each file gets a SHA-256 that training kernels check, as with the cleaned parquet files. |
| **Test set reuse** | Each dataset's test sample is its **in-domain test** and also its **cross-domain target test**, so in-domain and cross-domain numbers are directly comparable. |
| **Target labels** | Never used to train or select models. Selection (early stopping, hyperparameters, decision threshold) uses **source val only**. |
| **DG setting** | Pure domain generalization: source train only, no target data of any kind. |
| **DA setting** (MMD, CORAL) | Source train plus **unlabeled target-train features** from the DA pool (below). |
| **DA pool** | A **uniform random sample of 500,000 target-train rows** (all rows if fewer), drawn with its own seed and **without looking at labels**. The capped train sample can't be used here: its class proportions were set using labels, so they would leak label information into "unlabeled" DA. |
| **Preprocessing** | Signed log1p, then standardization. Fitted on the source train sample only and applied unchanged to source val/test, the DA pool and target test. |
| **Multi-class ToN↔CIC2018** | Family `Other` is removed from train, val and test of this sub-task; it is still kept in the binary task. The subsamples are the same as in the binary task, read through the `family` column. The **DA pool is not filtered**: removing `Other` from it would need target labels, and real unlabeled target traffic contains classes the model wasn't trained on. |
| **`meta_*` columns** | Never features. They are used only for the leakage analysis (§6) and, if chosen later, time-based splits. |

## 2. Caps

| | Benign | Attacks | Within-cap rule |
|---|---:|---:|---|
| Scenario A, train | 500,000 | 100,000 **per family** | The cap is shared out smallest class first: classes that fit are kept whole, and the remainder is split equally among the larger classes. |
| Scenario B, train | 500,000 | 50,000 **per original attack class** | Classes below the cap are kept whole. |
| Val (both) | 107,142 | A: 21,428 per family; B: 10,714 per class | Train caps × 15/70, so val keeps the capped train class proportions. |
| Test | – | – | Natural class distribution. Size cap of 1,000,000 rows: above it, classes with fewer than 10,000 test rows are kept whole and the rest are sampled proportionally. Only nf_cic2018 goes over the cap (fraction 0.757; attack share moves from 8.7% to 8.9%). |

Model selection metric on source val: macro-F1 for multi-class; F1 on the attack class plus PR-AUC for binary.

## 3. Per-class counts

"Final" is the cleaned count. "Train / Val / Test" are the 70/15/15 split. "used" means after caps and test sampling. **Bold** = fewer than 100 test rows.

### cic2017 (scenario A)

| Class | Family | Final | Train | Val | Test | Train used | Val used | Test used |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Benign | Benign | 1,859,679 | 1,301,777 | 278,951 | 278,951 | 500,000 | 107,142 | 278,951 |
| DoS Hulk | DoS | 172,530 | 120,772 | 25,879 | 25,879 | 85,383 | 18,298 | 25,879 |
| DDoS | DDoS | 127,992 | 89,596 | 19,198 | 19,198 | 89,596 | 19,198 | 19,198 |
| DoS GoldenEye | DoS | 10,277 | 7,195 | 1,541 | 1,541 | 7,195 | 1,541 | 1,541 |
| FTP-Patator | BruteForce | 5,927 | 4,149 | 889 | 889 | 4,149 | 889 | 889 |
| DoS slowloris | DoS | 5,372 | 3,762 | 805 | 805 | 3,762 | 805 | 805 |
| DoS Slowhttptest | DoS | 5,228 | 3,660 | 784 | 784 | 3,660 | 784 | 784 |
| SSH-Patator | BruteForce | 3,217 | 2,253 | 482 | 482 | 2,253 | 482 | 482 |
| Web Attack - Brute Force | Web | 1,470 | 1,030 | 220 | 220 | 1,030 | 220 | 220 |
| Bot | Botnet | 1,397 | 979 | 209 | 209 | 979 | 209 | 209 |
| Web Attack - XSS | Web | 652 | 458 | 97 | **97** | 458 | 97 | **97** |
| Web Attack - Sql Injection | Web | 21 | 15 | 3 | **3** | 15 | 3 | **3** |
| **Total** (attack %) | | 2,193,762 (15.2) | 1,535,646 | 329,058 | 329,058 | **698,480 (28.4)** | 149,668 | **329,058 (15.2)** |

Families, train used / test used: Benign 500,000 / 278,951 · DoS 100,000 / 29,009 · DDoS 89,596 / 19,198 · BruteForce 6,402 / 1,371 · Web 1,503 / 320 · Botnet 979 / 209.

### cic2018 (scenario A)

| Class | Family | Final | Train | Val | Test | Train used | Val used | Test used |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Benign | Benign | 4,743,647 | 3,320,553 | 711,547 | 711,547 | 500,000 | 107,142 | 711,547 |
| DDoS attacks-LOIC-HTTP | DDoS | 575,012 | 402,510 | 86,251 | 86,251 | 49,394 | 10,585 | 86,251 |
| DDOS attack-HOIC | DDoS | 198,860 | 139,202 | 29,829 | 29,829 | 49,394 | 10,584 | 29,829 |
| DoS attacks-Hulk | DoS | 145,199 | 101,641 | 21,779 | 21,779 | 64,262 | 13,771 | 21,779 |
| Bot | Botnet | 144,058 | 100,842 | 21,608 | 21,608 | 100,000 | 21,428 | 21,608 |
| SSH-Bruteforce | BruteForce | 94,048 | 65,834 | 14,107 | 14,107 | 65,834 | 14,107 | 14,107 |
| DoS attacks-GoldenEye | DoS | 41,392 | 28,976 | 6,208 | 6,208 | 28,976 | 6,208 | 6,208 |
| DoS attacks-Slowloris | DoS | 9,660 | 6,762 | 1,449 | 1,449 | 6,762 | 1,449 | 1,449 |
| DDOS attack-LOIC-UDP | DDoS | 1,730 | 1,212 | 259 | 259 | 1,212 | 259 | 259 |
| Brute Force -Web | Web | 545 | 383 | 81 | **81** | 383 | 81 | **81** |
| Brute Force -XSS | Web | 218 | 154 | 32 | **32** | 154 | 32 | **32** |
| SQL Injection | Web | 77 | 55 | 11 | **11** | 55 | 11 | **11** |
| **Total** (attack %) | | 5,954,446 (20.3) | 4,168,124 | 893,161 | 893,161 | **866,426 (42.3)** | 185,657 | **893,161 (20.3)** |

Families, train used / test used: Benign 500,000 / 711,547 · DDoS 100,000 / 116,339 · DoS 100,000 / 29,436 · Botnet 100,000 / 21,608 · BruteForce 65,834 / 14,107 · Web 592 / 124.

### nf_unsw (scenario B, binary)

| Class | Final | Train | Val | Test | Train used | Val used | Test used |
|---|---:|---:|---:|---:|---:|---:|---:|
| Benign | 966,017 | 676,213 | 144,902 | 144,902 | 500,000 | 107,142 | 144,902 |
| Exploits | 39,661 | 27,763 | 5,949 | 5,949 | 27,763 | 5,949 | 5,949 |
| Fuzzers | 26,234 | 18,364 | 3,935 | 3,935 | 18,364 | 3,935 | 3,935 |
| Reconnaissance | 11,610 | 8,128 | 1,741 | 1,741 | 8,128 | 1,741 | 1,741 |
| Generic | 5,324 | 3,728 | 798 | 798 | 3,728 | 798 | 798 |
| DoS | 5,229 | 3,661 | 784 | 784 | 3,661 | 784 | 784 |
| Backdoor | 3,470 | 2,430 | 520 | 520 | 2,430 | 520 | 520 |
| Shellcode | 1,638 | 1,148 | 245 | 245 | 1,148 | 245 | 245 |
| Analysis | 1,226 | 860 | 183 | 183 | 860 | 183 | 183 |
| Worms | 138 | 98 | 20 | **20** | 98 | 20 | **20** |
| **Total** (attack %) | 1,060,547 (8.9) | 742,393 | 159,077 | 159,077 | **566,180 (11.7)** | 121,317 | **159,077 (8.9)** |

### nf_ton (scenario B)

| Class | Family | Final | Train | Val | Test | Train used | Val used | Test used |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| xss | Web | 1,537,877 | 1,076,515 | 230,681 | 230,681 | 50,000 | 10,714 | 230,681 |
| Benign | Benign | 938,842 | 657,190 | 140,826 | 140,826 | 500,000 | 107,142 | 140,826 |
| password | BruteForce | 689,559 | 482,693 | 103,433 | 103,433 | 50,000 | 10,714 | 103,433 |
| ddos | DDoS | 448,407 | 313,885 | 67,261 | 67,261 | 50,000 | 10,714 | 67,261 |
| injection | Web | 333,860 | 233,702 | 50,079 | 50,079 | 50,000 | 10,714 | 50,079 |
| scanning | Other | 35,897 | 25,129 | 5,384 | 5,384 | 25,129 | 5,384 | 5,384 |
| dos | DoS | 34,023 | 23,817 | 5,103 | 5,103 | 23,817 | 5,103 | 5,103 |
| Backdoor | Other | 19,955 | 13,969 | 2,993 | 2,993 | 13,969 | 2,993 | 2,993 |
| mitm | Other | 4,664 | 3,266 | 699 | 699 | 3,266 | 699 | 699 |
| ransomware | Other | 2,683 | 1,879 | 402 | 402 | 1,879 | 402 | 402 |
| **Total** (attack %) | | 4,045,767 (76.8) | 2,832,045 | 606,861 | 606,861 | **768,060 (34.9)** | 164,579 | **606,861 (76.8)** |

### nf_cic2018 (scenario B; test sampled with fraction 0.757 for classes with at least 10,000 test rows)

| Class | Family | Final | Train | Val | Test | Train used | Val used | Test used |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Benign | Benign | 8,018,534 | 5,612,974 | 1,202,780 | 1,202,780 | 500,000 | 107,142 | 910,667 |
| DDoS_attacks-LOIC-HTTP | DDoS | 265,826 | 186,080 | 39,873 | 39,873 | 50,000 | 10,714 | 30,189 |
| DDOS_attack-HOIC | DDoS | 244,060 | 170,842 | 36,609 | 36,609 | 50,000 | 10,714 | 27,718 |
| DoS_attacks-Hulk | DoS | 100,071 | 70,051 | 15,010 | 15,010 | 50,000 | 10,714 | 11,365 |
| SSH-Bruteforce | BruteForce | 93,980 | 65,786 | 14,097 | 14,097 | 50,000 | 10,714 | 10,673 |
| DoS_attacks-GoldenEye | DoS | 27,410 | 19,188 | 4,111 | 4,111 | 19,188 | 4,111 | 4,111 |
| Infilteration | Other | 26,483 | 18,539 | 3,972 | 3,972 | 18,539 | 3,972 | 3,972 |
| DoS_attacks-Slowloris | DoS | 3,510 | 2,458 | 526 | 526 | 2,458 | 526 | 526 |
| Bot | Other | 2,804 | 1,964 | 420 | 420 | 1,964 | 420 | 420 |
| DDOS_attack-LOIC-UDP | DDoS | 1,723 | 1,207 | 258 | 258 | 1,207 | 258 | 258 |
| Brute_Force_-Web | Web | 588 | 412 | 88 | **88** | 412 | 88 | **88** |
| SQL_Injection | Web | 91 | 65 | 13 | **13** | 65 | 13 | **13** |
| **Total** (attack %) | | 8,785,080 (8.7) | 6,149,566 | 1,317,757 | 1,317,757 | **743,833 (32.8)** | 159,386 | **1,000,000 (8.9)** |

### Sizes used

| Dataset / task | Train used | Val used | Test used | DA pool (unlabeled) |
|---|---:|---:|---:|---:|
| cic2017 | 698,480 | 149,668 | 329,058 | 500,000 |
| cic2018 | 866,426 | 185,657 | 893,161 | 500,000 |
| nf_unsw | 566,180 | 121,317 | 159,077 | 500,000 |
| nf_ton | 768,060 | 164,579 | 606,861 | 500,000 |
| nf_cic2018 | 743,833 | 159,386 | 1,000,000 | 500,000 |
| nf_ton, family task (Other removed) | 723,817 | 155,101 | 597,383 | 500,000 (unfiltered) |
| nf_cic2018, family task (Other removed) | 723,330 | 154,994 | 995,608 | 500,000 (unfiltered) |

Family task, train used: ToN = Benign 500k, Web 100k, BruteForce 50k, DDoS 50k, DoS 23,817. CIC2018-v3 = Benign 500k, DDoS 101,207, DoS 71,646, BruteForce 50k, Web **477**.

## 4. Small classes and families (fewer than ~100 test rows)

| Dataset | Class / family | Test rows |
|---|---|---:|
| cic2017 | Web Attack - XSS / Web Attack - Sql Injection | 97 / 3 |
| cic2018 | Brute Force -Web / -XSS / SQL Injection | 81 / 32 / 11 |
| cic2018 | Web family | 124 (borderline) |
| nf_unsw | Worms | 20 |
| nf_cic2018 | Brute_Force_-Web / SQL_Injection | 88 / 13 |
| nf_cic2018 | Web family | 101 (borderline; also the target Web family in ToN→CIC2018) |

No family is strictly under 100; the Web family on the CIC-IDS2018 side is the weak spot.

**Reporting rules:**
1. Per-class and per-family recall is reported as **k/n with a Wilson 95% interval** (k = mean over the 5 seeds; the test set is the same for every seed), with **†** when n < 100.
2. Headline macro-F1 is reported twice: over all families, and without families that have fewer than 100 test rows.
3. Classes with n < 30 (Sql Injection 3, SQL Injection 11 / 13, Worms 20) are reported as raw counts only, never as percentages.
4. Binary scenario B: per-class detection rates are listed for every class. Classes with n < 100 are left out of "mean detection rate across classes".
5. The paper states that the CIC-IDS2018 Web family is small (train used 592 / 477) and that its cross-domain numbers carry wide intervals.

## 5. Methods, losses and baselines

### Imbalance-aware loss: logit-adjusted cross-entropy

Training loss: ℓ(x, y) = CE(f(x) + τ·log π, y), with π the class priors of the **source train sample actually used** (after caps) and **τ = 1** fixed (Menon et al., *Long-tail learning via logit adjustment*, ICLR 2021).

**Why logit adjustment instead of focal loss:**
- **It targets balanced error.** Logit-adjusted CE is Fisher-consistent for the balanced error, which is what our headline metrics (macro-F1, per-family recall) measure. Focal loss down-weights easy examples; it was designed for foreground/background imbalance in object detection and has no such guarantee.
- **No tuning.** τ = 1 is the theoretically motivated default, so no extra hyperparameter has to be chosen from source val. Focal loss needs γ, plus usually per-class α weights.
- **It suits domain shift.** Optimizing balanced error doesn't depend on the target's class priors, which are unknown and very different from the source's (attack share 8.7–76.8% across datasets). Under DG this is the right goal.
- **It combines cleanly with alignment.** It acts only on the logits, so it composes with MMD/CORAL, which act on the representation.
- **It's new relative to the earlier paper.** The CNN-LSTM project already used focal loss with class weights.

**Post-hoc logit adjustment** (argmax of log p(y|x) − τ·log π) applies the same correction to the tree baselines, which have no logit loss, so all models get comparable imbalance handling.

### Domain alignment (DA)

MMD (multi-kernel, Gaussian) and CORAL on the penultimate representation, between source train batches and DA-pool batches.
- Alignment weight λ is **fixed** (λ = 1, linear warm-up over the first 5 epochs) rather than tuned, because tuning λ would need target labels. Selection uses source val only.
- A λ-sensitivity curve on one direction may be reported as a clearly labelled post-hoc analysis, not as model selection.

### Ablation ladder (transformer)

| Step | Loss | Alignment | Target data used | Setting |
|---|---|---|---|---|
| 1 | CE | none | none | DG |
| 2 | Logit-adjusted CE | none | none | DG |
| 3 | Logit-adjusted CE | MMD | unlabeled DA pool | DA |
| 4 | Logit-adjusted CE | CORAL | unlabeled DA pool | DA |

Steps 1→2 isolate the loss; steps 2→3/4 isolate alignment. **"Ours" = step 3 or 4**; which one is decided by the pre-registered rule in §8, not by target-test results.

### Baselines (DG, 5 seeds, same splits, same preprocessing)

| Model | Hardware | Imbalance handling | Hyperparameters |
|---|---|---|---|
| MLP | GPU | Logit-adjusted CE | Small grid (4 settings) on source val |
| CNN-LSTM (from `~/Projects/nids-cnn-lstm`: Conv1d 64→128, LSTM 128, dense 64, dropout 0.3) | GPU | Logit-adjusted CE | As in the earlier paper; no new tuning |
| Random Forest (200 trees) | CPU | Post-hoc logit adjustment | As in the earlier paper |
| XGBoost (hist, 300 rounds, depth 8, early stopping on source val) | CPU | Post-hoc logit adjustment | `subsample = colsample_bytree = 0.8`, so the 5 seeds actually differ (with 1.0, XGBoost is deterministic) |

Baselines use the same imbalance-aware objective as our model, so the comparison isolates the **architecture**. The loss effect is measured separately by the ablation.

## 6. Leakage from random within-dataset splits

A stratified random split puts flows from the same attack session (same tool, target and timing, so near-identical feature vectors) into both train and test. Exact duplicates are gone, but near-duplicates are not. This inflates **in-domain** scores; cross-domain scores are not affected.

1. **Report it explicitly.** In-domain random-split results are labelled as optimistic upper bounds. The paper's claims rest on cross-domain results.
2. **Measure it.** After preprocessing, an exact nearest-neighbour search on the GPU (in chunks) finds each test row's closest training row.
   - Report the **near-duplicate rate per class**: the share of test rows whose nearest training row is within ε, with ε fixed in advance as the 1st percentile of nearest-neighbour distances *within the training sample*. The exact-match rate (distance 0) is reported too.
   - Report in-domain scores on the **test rows with no near-duplicate** in training, next to the full scores.
   - No labels are used for training; this is evaluation only.
3. **Time-based splits:** to be decided later. Cleaning v3 adds `meta_source_file` (scenario A, the day file) and `meta_flow_start_ms` (scenario B), so day- or time-blocked splits become possible without re-cleaning.

## 7. Run grid and compute

### Run grid

Directions: scenario A = 2017→2018, 2018→2017. Scenario B binary = all 6 ordered pairs of {UNSW, ToN, CIC2018}. Scenario B families = ToN→CIC2018, CIC2018→ToN.

A DG model is trained **once per source** and evaluated on its in-domain test and on every target test. DA models are trained **once per direction**.

| # | Model | Loss | Alignment | Setting | A (6 fam.) | B binary | B families | Configs | Seeds | Runs | Hardware |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| T1 | Transformer | CE | – | DG | 2 sources | 3 sources | 2 sources | 7 | 5 | 35 | GPU |
| T2 | Transformer | LA | – | DG | 2 | 3 | 2 | 7 | 5 | 35 | GPU |
| T3 | Transformer | LA | MMD | DA | 2 dirs | 6 dirs | 2 dirs | 10 | 5 | 50 | GPU |
| T4 | Transformer | LA | CORAL | DA | 2 | 6 | 2 | 10 | 5 | 50 | GPU |
| B1 | MLP | LA | – | DG | 2 | 3 | 2 | 7 | 5 | 35 | GPU |
| B2 | CNN-LSTM | LA | – | DG | 2 | 3 | 2 | 7 | 5 | 35 | GPU |
| B3 | Random Forest | post-hoc LA | – | DG | 2 | 3 | 2 | 7 | 5 | 35 | CPU |
| B4 | XGBoost | post-hoc LA | – | DG | 2 | 3 | 2 | 7 | 5 | 35 | CPU |
| H1 | Transformer tuning | CE | – | DG | 2 | 3 | 2 | 7 × 8 settings | 1 | 56 | GPU |
| H2 | MLP tuning | LA | – | DG | 2 | 3 | 2 | 7 × 4 settings | 1 | 28 | GPU |
| | **Total** | | | | | | | | | **240 final GPU runs (170 transformer + 70 baseline) + 84 tuning runs = 324 GPU runs; 70 CPU runs** | |

The transformer is tuned with CE (H1) and the same hyperparameters are reused for T2–T4, so the steps of the ablation differ only in loss and alignment.

### Compute estimate

These are **assumptions to be checked by the pilot**. Single-GPU T4, mixed precision, batch 2,048, data kept on the GPU; early stopping on source val with patience 5 (at most 30 epochs, about 20 expected); about 0.75M train rows.

| Item | Runs | Assumed time per run | GPU hours (one GPU) |
|---|---:|---:|---:|
| Pilot (measure speed, check the pipeline end to end) | – | – | 1.0 |
| H1 Transformer tuning (at most 10 epochs) | 56 | 4 min | 3.7 |
| T1 + T2 Transformer DG (CE, LA) | 70 | 8 min | 9.3 |
| T3 + T4 Transformer DA (MMD, CORAL; about 2× per step) | 100 | 14 min | 23.3 |
| H2 MLP tuning | 28 | 1.5 min | 0.7 |
| B1 MLP DG | 35 | 3 min | 1.8 |
| B2 CNN-LSTM DG (the LSTM runs step by step over 30 positions) | 35 | 10 min | 5.8 |
| **Total GPU work** | **324** | | **≈ 45.6 h** |
| B3 + B4 Random Forest / XGBoost | 70 | 5–10 min | 0 (about 8 CPU hours; CPU sessions use no weekly quota) |

Each run also evaluates on every test set and saves predictions. That is included in the per-run times; inference on at most about 3M rows takes seconds.

### Quota

The weekly GPU quota is **30.00 h**, according to `kaggle quota` on 2026-10-26. It resets Saturday 00:00 UTC; the next reset is 2026-10-31.

Plan: run on **GPU T4 ×2** (`kaggle kernels push --accelerator NvidiaTeslaT4`), with two independent runs at a time, one per GPU (`CUDA_VISIBLE_DEVICES=0` / `1`).

- **T4 ×2 accounting, measured on 2026-10-26:** kernel `nids-xdomain-quota-probe` ran on T4 ×2 (the log lists `GPU 0: Tesla T4` and `GPU 1: Tesla T4`) and held the session for 600 s. Quota used went from 0.00 h to **0.17 h**. **Kaggle charges session time, not GPU time: a T4 ×2 session-hour costs one quota hour.**
- So with two runs at a time, about 45.6 h of single-GPU work needs about **23 session-hours**, plus inefficiency (the two queues won't finish together, plus per-session startup): roughly **25–28 quota hours**.
- That is just under the 30 h of one week, with almost no margin, so the plan uses **two weekly quotas**. Week 1 (until the 2026-10-31 reset): pilot, tuning, DG runs and baselines, about 12 h. Week 2: DA runs, about 12–14 h. This leaves room for reruns.
- **5 seeds everywhere; seeds are not cut.**

Sessions stop after 12 hours. Each kernel works through a queue of runs, skips completed runs, and saves every finished run to its output, so the next version resumes from the previous output (as in the CNN-LSTM project).

## 8. Statistics and pre-registered choices

- **Paired tests with 5 seeds.** A Wilcoxon signed-rank test over 5 seeds can't reach p < 0.05 (its smallest two-sided p-value is 0.0625).
  - Per direction: report mean ± std over seeds, plus a **paired t-test across seeds**.
  - Across directions: compare methods over all directions with **Wilcoxon or Friedman + Nemenyi** (Demšar 2006), using the per-direction seed means.
  - Correct for multiple comparisons with Holm–Bonferroni.
- **Choosing "ours" between MMD and CORAL:** whichever has the higher mean **source-val** score averaged over all directions. Both are reported in the ablation table.
- **Decision threshold (binary):** the threshold that maximizes F1 on source val, plus the default 0.5. Both are reported; the target is never used.

## 9. Open items

- [x] T4 ×2 quota accounting: charged by session time (0.17 h for a 10-minute session on 2 × T4); see §7.
- [x] Cleaning v3 (meta columns): all 5 outputs, with `meta_*` dropped, are byte-identical to v2; per-class counts, step counts and feature lists are unchanged (2026-10-26).
- [ ] Pilot run: measure throughput and replace the per-run time assumptions in §7.
- [ ] Time-based splits: decision deferred (§6.3).
