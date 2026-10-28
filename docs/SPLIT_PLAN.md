# Subsampling, split and experiment plan

Status: **agreed plan; splits implemented** (2026-10-26). All counts come from the cleaning baseline (`outputs/clean/cleaning_summary.json`, cleaning v2/v3; v3 only adds `meta_*` columns). The per-class tables were computed exactly from those counts with the split and cap rules below.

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

Model selection metric on source val (early stopping, tuning): **macro-F1** for every task, multi-class and binary (mean of the benign and attack F1). **Balanced accuracy** on source val is logged as a secondary metric and is not used for selection. Binary tasks also report attack-class F1 and PR-AUC.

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
6. **Reference levels (decided 2026-10-27).** Every PR-AUC is printed next to the **attack prevalence of that test set**, which is the PR-AUC of a random classifier. Every family-task macro-F1 is printed next to a **chance-level macro-F1**: a stratified random predictor that draws labels from the class distribution of that same test set. With expected counts, that predictor gets F1 = p_j for each class j, so the chance level is exactly 1/K, where K is the number of classes present in that test set. Both references are computed from the test-set class counts, so they need no runs.

## 5. Methods, losses and baselines

### Imbalance-aware loss: logit-adjusted cross-entropy

Training loss: ℓ(x, y) = CE(f(x) + τ·log π, y), with π the class priors of the **source train sample actually used** (after caps) and **τ = 1** fixed (Menon et al., *Long-tail learning via logit adjustment*, ICLR 2021).

**Why logit adjustment instead of focal loss:**
- **It targets balanced error.** Logit-adjusted CE is Fisher-consistent for the balanced error, which is what our headline metrics (macro-F1, per-family recall) measure. Focal loss down-weights easy examples; it was designed for foreground/background imbalance in object detection and has no such guarantee.
- **No tuning.** τ = 1 is the theoretically motivated default, so no extra hyperparameter has to be chosen from source val. Focal loss needs γ, plus usually per-class α weights.
- **It suits domain shift.** Optimizing balanced error doesn't depend on the target's class priors, which are unknown and very different from the source's (attack share 8.7–76.8% across datasets). Under DG this is the right goal.
- **It combines cleanly with alignment.** It acts only on the logits, so it composes with MMD/CORAL, which act on the representation.
- **It's new relative to the earlier paper.** The CNN-LSTM project already used focal loss with class weights.

**Post-hoc logit adjustment** (argmax of log p(y|x) − τ·log π) applies the same correction to the tree baselines, which have no logit loss. Trees are scored both ways (plain argmax and post-hoc LA) from the same fitted model, so this costs no extra runs.

**Week-1 outcome and decision (2026-10-27, source val only).** Mean source-val macro-F1 over the 5 seeds of the week-1 final runs (kernel `nids-xdomain-grid-w1` v1):

| Config | T1 Transformer CE | T2 Transformer LA | B1 MLP LA | B2 CNN-LSTM LA |
|---|---:|---:|---:|---:|
| cic2017 a_family | **0.966** | 0.808 | 0.766 | 0.800 |
| cic2018 a_family | **0.976** | 0.900 | 0.870 | 0.878 |
| nf_unsw b_binary | 0.9995 | 0.9995 | 0.9995 | 0.9996 |
| nf_ton b_binary | **0.900** | 0.896 | 0.896 | 0.899 |
| nf_cic2018 b_binary | 0.979 | 0.979 | 0.979 | 0.979 |
| nf_ton b_family | **0.925** | 0.878 | 0.876 | 0.873 |
| nf_cic2018 b_family | **0.949** | 0.842 | 0.881 | 0.862 |
| **Mean over 7 configs** | **0.956** | 0.900 | 0.895 | 0.899 |
| Mean source-val balanced accuracy | 0.958 | 0.964 | 0.972 | 0.969 |

- **What LA did:** LA (τ = 1) lowers source-val macro-F1 sharply on the multiclass tasks: cic2017 −0.159, cic2018 −0.077, nf_cic2018 family −0.107, nf_ton family −0.047. On the binary tasks it changes macro-F1 by ≤ 0.004. Balanced accuracy goes **up**.
- **Why:** this is the expected trade-off. LA optimises balanced error, so it gives up precision on rare classes to gain their recall. On the cic2017 test set, T1 → T2 moves Botnet precision from 0.59 to 0.06 and Web precision from 0.97 to 0.36, and Benign recall from 0.999 to 0.970. Macro-F1, the selection metric (§8), penalises that loss of precision.
- **Decision:** by the source-val rule, **CE is the base loss for T3/T4**. LA stays in the paper only as the loss ablation (T1 vs T2).
- **Pre-registered loss rule (recorded before the CE baseline runs):** for **every** model (transformer, MLP, CNN-LSTM, RF, XGBoost), the loss reported in the main tables is the one with the **higher mean source-val macro-F1 over the 7 DG configs and 5 seeds**. Both losses are reported in the appendix. For the transformer this already gives **CE** (0.956 vs 0.900). For the MLP and CNN-LSTM it is decided by the B1c/B2c runs (§7). For RF and XGBoost it is plain argmax vs post-hoc LA. Test or target results never enter this choice.

### Domain alignment (DA)

MMD (multi-kernel, Gaussian) and CORAL on the penultimate representation, between source train batches and DA-pool batches.
- Alignment weight λ is **fixed** (λ = 1, linear warm-up over the first 5 epochs) rather than tuned, because tuning λ would need target labels. Selection uses source val only.
- A λ-sensitivity curve on one direction may be reported as a clearly labelled post-hoc analysis, not as model selection.

### Ablation ladder (transformer)

| Step | Loss | Alignment | Target data used | Setting |
|---|---|---|---|---|
| 1 | CE | none | none | DG |
| 2 | Logit-adjusted CE | none | none | DG |
| 3 | CE | MMD | unlabeled DA pool | DA |
| 4 | CE | CORAL | unlabeled DA pool | DA |

Steps 1→2 isolate the loss (the loss ablation); steps 1→3/4 isolate alignment. The base loss of steps 3/4 was changed from LA to CE on 2026-10-27, by the source-val rule (see "Week-1 outcome" above). **Both alignment variants are reported** as "ours" (CE + MMD, CE + CORAL); no choice between them is made, so no selection by source val or target results is needed.

### Baselines (DG, 5 seeds, same splits, same preprocessing)

| Model | Hardware | Imbalance handling | Hyperparameters |
|---|---|---|---|
| MLP | GPU | CE (B1c) and logit-adjusted CE (B1); reported loss by the pre-registered rule | Small grid (4 settings) on source val, tuned with LA (H2); the CE runs reuse the H2 setting per config |
| CNN-LSTM (from `~/Projects/nids-cnn-lstm`: Conv1d 64→128, LSTM 128, dense 64, dropout 0.3) | GPU | CE (B2c) and logit-adjusted CE (B2); reported loss by the pre-registered rule | As in the earlier paper; no new tuning |
| Random Forest (200 trees) | CPU | Plain argmax and post-hoc logit adjustment (same fit); reported variant by the pre-registered rule | As in the earlier paper |
| XGBoost (hist, 300 rounds, depth 8, early stopping on source val) | CPU | Plain argmax and post-hoc logit adjustment (same fit); reported variant by the pre-registered rule | `subsample = colsample_bytree = 0.8`, so the 5 seeds actually differ (with 1.0, XGBoost is deterministic) |

Every neural model is trained with both CE and LA, and the trees are scored both ways. Each model then reports its loss by the same pre-registered source-val rule. The architecture comparison is therefore never confounded by giving one model a different loss than the others. Week 1 had exactly that confound: T1 used CE while B1/B2 used LA. The loss effect itself is measured by the ablation (T1 vs T2) and, for the baselines, by B1 vs B1c and B2 vs B2c.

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
| T3 | Transformer | CE | MMD | DA | 2 dirs | 6 dirs | 2 dirs | 10 | 5 | 50 | GPU |
| T4 | Transformer | CE | CORAL | DA | 2 | 6 | 2 | 10 | 5 | 50 | GPU |
| B1 | MLP | LA | – | DG | 2 | 3 | 2 | 7 | 5 | 35 | GPU |
| B2 | CNN-LSTM | LA | – | DG | 2 | 3 | 2 | 7 | 5 | 35 | GPU |
| B1c | MLP | CE | – | DG | 2 | 3 | 2 | 7 | 5 | 35 | GPU |
| B2c | CNN-LSTM | CE | – | DG | 2 | 3 | 2 | 7 | 5 | 35 | GPU |
| B3 | Random Forest | plain / post-hoc LA (same fit) | – | DG | 2 | 3 | 2 | 7 | 5 | 35 | CPU |
| B4 | XGBoost | plain / post-hoc LA (same fit) | – | DG | 2 | 3 | 2 | 7 | 5 | 35 | CPU |
| H1 | Transformer tuning | CE | – | DG | 2 | 3 | 2 | 7 × 8 settings | 1 | 56 | GPU |
| H2 | MLP tuning | LA | – | DG | 2 | 3 | 2 | 7 × 4 settings | 1 | 28 | GPU |
| | **Total** | | | | | | | | | **310 final GPU runs (170 transformer + 140 baseline) + 84 tuning runs = 394 GPU runs; 70 CPU runs** | |

The transformer is tuned with CE (H1) and the same hyperparameters (size and per-config learning rate) are reused for T2–T4, so the steps of the ablation differ only in loss and alignment. B1c/B2c reuse the B1/B2 architectures and learning rates (H2 selection per config; CNN-LSTM defaults) and change only the loss. The MLP was tuned with LA. Re-tuning it with CE would itself be a choice made after seeing week-1 results, so it is not done; this asymmetry is stated in the paper.

**H1 grid (transformer, CE, 1 seed, at most 10 epochs, run for each of the 7 DG configs):** width d ∈ {32, 64} × layers ∈ {2, 3} × learning rate ∈ {1e-3, 5e-4}; d_ff = 2d, 4 heads, dropout 0.1. These are 4 sizes; the pilot model (d = 64, 3 layers) is one of them.
**Selection rule: one transformer size for the whole paper.** For each DG config and size, take the best source-val macro-F1 over the two learning rates; score each size by the **mean of these values over all 7 DG configs**. Among the sizes whose mean is **within 1 percentage point** of the best mean, pick the **smallest** (fewest FLOPs per flow, then fewest parameters; FLOPs differ slightly between the 61- and 46-feature inputs, so the mean over configs is used). That size is used in every config and in T1–T4. The **learning rate is then chosen per DG config** for that size (higher source-val macro-F1; exact ties go to grid order, i.e. 1e-3 first). Params, FLOPs and latency are reported for **every size tried** (§9), not only the selected one, and the per-config val table of all sizes is reported so the effect of using one size is visible.

**H2 grid (MLP, LA, 1 seed, at most 10 epochs, per DG config):** hidden layers ∈ {[256, 128, 64], [128, 64]} × learning rate ∈ {1e-3, 5e-4}; selection by best source-val macro-F1.

**CNN-LSTM:** hyperparameters of the earlier paper, no tuning.

### Compute estimate (measured by the pilot, 2026-10-26)

Pilot: kernel `nids-xdomain-pilot` v1 on T4 ×2 (torch 2.11, AMP, batch 2,048, data on the GPU). Report: `outputs/pilot/pilot_report.txt`.

| Measured | Value |
|---|---|
| Transformer DG, scenario A (61 features), cic2017 | 33,746 train rows/s (20.7 s per epoch for 698k rows); converged in **14 epochs** (best epoch 9) |
| Transformer DG, scenario B (46 features), nf_ton | 40,833 rows/s (18.8 s per epoch for 768k rows) |
| Transformer DA, MMD (A) | 12,856 rows/s, **2.6×** the DG time per epoch |
| Transformer DA, CORAL (A) | 16,815 rows/s, **2.0×** the DG time per epoch |
| MLP DG (A) | 569,274 rows/s (1.2 s per epoch); converged in 15 epochs |
| CNN-LSTM DG (A) | 85,904 rows/s (8.1 s per epoch) |
| Val pass per epoch (transformer) | 1.2–1.5 s |
| Inference, transformer | about 103k rows/s (A), 135k rows/s (B); scoring all test sets of a run takes seconds |
| Two runs at once on T4 ×2 | ×1.05 and ×0.93 the isolated time per epoch, so **no slowdown** |
| Pilot cost | 0.33 quota hours (19.5 min) |

Estimate: 15 epochs per run (as measured for DG; DA is assumed to be the same), 60 s overhead per run (process start, loading, preprocessing, inference), B DA speed scaled from A by the measured B/A ratio for DG, and actual train-sample sizes per source and direction.

| Item | Runs | GPU hours (one GPU) |
|---|---:|---:|
| Pilot (done) | – | 0.33 |
| H1 Transformer tuning (at most 10 epochs) | 56 | 4.0 |
| T1 + T2 Transformer DG (CE, LA) | 70 | 7.1 |
| T3 Transformer DA, MMD | 50 | 11.2 |
| T4 Transformer DA, CORAL | 50 | 8.8 |
| H2 MLP tuning | 28 | 0.6 |
| B1 MLP DG | 35 | 0.8 |
| B2 CNN-LSTM DG | 35 | 1.8 |
| B1c MLP DG, CE (added 2026-10-27) | 35 | 0.5 |
| B2c CNN-LSTM DG, CE (added 2026-10-27) | 35 | 1.5 |
| Post-hoc near-duplicate analysis (10.3) | – | 0.3 |
| **Total** | **394** | **≈ 36.5 h** (was assumed 45.6 h) |
| Worst case: DA needs all 30 epochs | | +20 h, about 54.5 h |
| B3 + B4 Random Forest / XGBoost | 70 | 0 (CPU) |

**Week 1, measured (kernel `nids-xdomain-grid-w1` v1, 2026-10-26/27):** 224 runs, 0 failures. Single-GPU hours by block: H1 2.25, H2 0.16, T1 2.39, T2 1.74, B1 0.49, B2 1.45; 8.48 in total vs 13.6 estimated, because the selected d32/l2 model is cheaper than the pilot size. The session took **4.67 h**, which is what Kaggle charges. Quota used this week: 5.17 h of 30 (with the probe and the pilot). B1c/B2c are estimated from the measured B1/B2 times.

### Quota

The weekly GPU quota is **30.00 h**, according to `kaggle quota` on 2026-10-26. It resets Saturday 00:00 UTC; the next reset is 2026-10-31.

Plan: run on **GPU T4 ×2** (`kaggle kernels push --accelerator NvidiaTeslaT4`), with two independent runs at a time, one per GPU (`CUDA_VISIBLE_DEVICES=0` / `1`).

- **T4 ×2 accounting, measured on 2026-10-26:** kernel `nids-xdomain-quota-probe` ran on T4 ×2 (the log lists `GPU 0: Tesla T4` and `GPU 1: Tesla T4`) and held the session for 600 s. Quota used went from 0.00 h to **0.17 h**. **Kaggle charges session time, not GPU time: a T4 ×2 session-hour costs one quota hour.**
- With two runs at a time (measured: no slowdown), ≈ 34.5 h of single-GPU work needs **≈ 19 quota hours** including about 10% for uneven queues. That fits in **one** weekly quota (29.5 h left after the probe and the pilot). The worst case (DA needs all 30 epochs) is ≈ 30 quota hours, so the plan keeps **two weeks**:
  - **Week 1** (until the 2026-10-31 reset): H1, H2, T1, T2, B1, B2, about 8 quota hours.
  - **Week 1 actual:** 4.67 quota hours.
  - **Week 2:** B1c, B2c, T3, T4 (kernel `nids-xdomain-grid-w2`), then the post-hoc analysis.
  - **Week-2 estimate (2026-10-27), calibrated on the measured week-1 runs.** Inputs: T1 seconds per epoch, epochs and per-run overhead for each source; B1/B2 times scaled by the measured CE/LA ratio of T1/T2; the pilot's DA cost per epoch (MMD ×2.6, CORAL ×2.0, measured at d64/l3).
    - **Smaller model, smaller speed-up:** the selected d32/l2 model trains only about 2× faster per epoch than the pilot size, not 5×, because a small model leaves the GPU underused.
    - **More epochs:** CE runs used about 25 epochs, not the 15 assumed.

| Week-2 block | Runs | Single-GPU hours |
|---|---:|---:|
| B1c MLP CE | 35 | 0.7 |
| B2c CNN-LSTM CE | 35 | 1.9 |
| T3 + T4, central (DA ×2.6 / ×2.0, T1 epochs) | 100 | 14.2 |
| T3 + T4, pessimistic (DA ×3.5 / ×2.5; the MMD kernel cost does not shrink with the model) | 100 | 18.1 |
| T3 + T4, worst case (pessimistic and all 30 epochs) | 100 | 22.2 |
| **Total** | **170** | **16.8 central · 20.7 pessimistic · 24.9 worst** |

With two runs at a time plus 10% for uneven queues, that is **≈ 9.3 / 11.4 / 13.7 session hours**. Quota left this week: 24.83 h, resetting 2026-10-31. The central case fits in one session under the 11 h budget. The other two need a second, resumed session. All three cases fit in this week's quota.
- **5 seeds everywhere; seeds are not cut.**

Sessions stop after 12 hours. Each kernel works through a queue of runs, skips completed runs, and saves every finished run to its output, so the next version resumes from the previous output (as in the CNN-LSTM project).

## 8. Statistics and pre-registered choices

- **Paired tests with 5 seeds.** A Wilcoxon signed-rank test over 5 seeds can't reach p < 0.05 (its smallest two-sided p-value is 0.0625).
  - Per direction: report mean ± std over seeds, plus a **paired t-test across seeds**.
  - Across directions: compare methods over all directions with **Wilcoxon or Friedman + Nemenyi** (Demšar 2006), using the per-direction seed means.
  - Correct for multiple comparisons with Holm–Bonferroni.
- **MMD and CORAL:** both are reported; neither is selected.
- **Loss per model (pre-registered 2026-10-27, before the CE baseline runs):** the reported loss is the one with the higher mean source-val macro-F1 over 7 configs × 5 seeds; both are in the appendix (§5, "Week-1 outcome").
- **Caveat (stated in the paper):** under DA, early stopping uses source-val macro-F1, and alignment lowers source-val scores (pilot, epoch 2–3, LA base loss: MMD 0.853, CORAL 0.815, DG 0.950). Source-val selection therefore tends to prefer epochs with weaker alignment. This is accepted, because the alternative needs target labels.
- **Decision threshold (binary):** the threshold that maximizes F1 on source val, plus the default 0.5. Both are reported; the target is never used.

### 8.1 Test specification for the grid results (recorded 2026-10-27, before running the tests)

Local CPU work from `outputs/grid_w1/grid_summary.json` and `outputs/grid_w2/grid_summary.json`, with `src/nidsx/stats.py`; output in `outputs/stats/`.

- **Comparisons.** Each is "B vs T1", with the difference taken as B − T1.

| Comparison | In-domain cells | Cross-domain cells |
|---|---|---|
| T2 vs T1 (loss) | 7 configs | 10 (source model on target) |
| T3 vs T1 (MMD) | 10 directions (source test of the DA run vs T1's source test) | 10 directions (DA run vs T1's cross cell) |
| T4 vs T1 (CORAL) | 10 | 10 |
| B1c vs T1 (MLP, CE) | 7 configs | 10 |
| B2c vs T1 (CNN-LSTM, CE) | 7 configs | 10 |

- **Metrics.** **Macro-F1 (primary)**, balanced accuracy, and PR-AUC (binary cells only: 3 in-domain configs or 6 DA in-domain directions, and 6 cross-domain cells). All are argmax metrics, except PR-AUC, which needs no threshold.
- **Per cell.** Two-sided **paired t-test** over the 5 seeds (scipy `ttest_rel`), pairing seed i with seed i.
  - If all 5 differences are identical, the t statistic is undefined. The cell is then reported as "n/a (zero variance)" and left out of the correction; its mean difference is still shown.
- **Across cells.** Two-sided **Wilcoxon signed-rank** on the per-cell seed means, one test per (comparison, setting), with exact p-values. The smallest p is 0.0156 with 7 cells, 0.0020 with 10, 0.031 with 6 and 0.25 with 3, so the 3-cell PR-AUC in-domain test cannot reach significance; it is reported for completeness.
- **Friedman omnibus tests.**
  - T1/T2/T3/T4 over the 10 cross-domain directions.
  - T1/B1c/B2c over the 7 in-domain configs and over the 10 cross-domain cells.
  - Each is run per metric. They are reported as omnibus tests. The pairwise Wilcoxon tests above, Holm-corrected, take the place of Nemenyi as the post-hoc test (a change from the wording above).
- **Holm–Bonferroni families**, at α = 0.05, one family per metric and level:
  - (a) all per-cell t-tests of that metric, across the 5 comparisons and both settings (91 tests for macro-F1);
  - (b) all across-cell Wilcoxon tests of that metric (10 for macro-F1);
  - (c) the Friedman tests of that metric.
- **Reported for every test:** mean difference, sign count (cells or seeds where B > T1), raw p and Holm-adjusted p.

**Supplementary family for claim 3 (recorded 2026-10-27, before running).** The Friedman test above includes T2 (LA), which is not an adaptation method. So that claim 3 does not rest on T2, there is a separate test:
- **Friedman** over **T1, T3, T4** (no adaptation vs MMD vs CORAL), cross-domain only.
- On **PR-AUC** (6 binary directions) and on **macro-F1** (10 directions), using the per-direction seed means.
- **Holm** across these 2 tests, as their own family. The families above are left unchanged, so no existing adjusted p-value moves.
- Output: `outputs/stats/friedman_t1_t3_t4.txt` / `.json`.

### 8.2 Test specification: T1 vs the tree baselines B3/B4 (recorded 2026-10-28, before running the tests)

The tree baselines (§10.6) were not in §8.1. This family adds them with the same design, so that the paper can compare the transformer with the trees statistically. Local CPU work from `outputs/grid_w1/grid_summary.json` and `outputs/trees/s1–s4/trees_summary.json`, with `src/nidsx/stats.py --trees`; output in `outputs/stats/trees_stats_report.txt` / `trees_stats_summary.json`.

- **Variants:** T1 (CE, DG) and the pre-registered reported tree variant (`outputs/trees/trees_loss_rule.json`: **argmax** for both RF and XGBoost). No other variant is tested.
- **Comparisons:** B3 (RF) vs T1 and B4 (XGBoost) vs T1, difference = B − T1; the same cells as the DG rows of §8.1: **7 in-domain configs** and **10 cross-domain cells** each.
- **Metrics:** macro-F1 (primary), balanced accuracy (argmax), PR-AUC (binary cells: 3 in-domain, 6 cross-domain).
- **Per cell:** two-sided paired t-test over the 5 seeds (seed i with seed i), as in §8.1; zero-variance cells reported as n/a and left out of the correction.
- **Across cells:** two-sided exact Wilcoxon signed-rank on per-cell seed means, one per (comparison, setting).
- **Friedman omnibus:** T1/B3/B4 over the 7 in-domain configs and over the 10 cross-domain cells, per metric; mean ranks reported.
- **Holm–Bonferroni**, α = 0.05, one family per (metric, level) **within this section only**: (a) the per-cell t-tests (34 for macro-F1), (b) the 4 Wilcoxon tests, (c) the 2 Friedman tests. §8.1 families and their adjusted p-values are unchanged.
- **Descriptive, not tested:** for the 6 binary cross-domain cells, the number of cells whose **seed-mean PR-AUC is below the attack prevalence** of the target test set (§4 rule 6), and the number of (cell, seed) runs below it, for all reported models (T1, T3, T4, B1c, B2c, B3, B4).

## 9. Efficiency metrics

The title claims "lightweight", so every model is measured with the same protocol. NN models are measured once per **(model, input shape)**: scenario A (61 features, 6 classes), scenario B binary (46 features, 2 classes), scenario B families (46 features, 5 classes). Measurements are made on the T4 in the pilot / training kernels and on the Kaggle CPU; tree models are measured in their CPU kernels.

| Metric | Definition | How it is measured |
|---|---|---|
| Parameters | Trainable parameters (NN). Trees: total number of nodes over all trees. | `sum(p.numel())`; RF/XGBoost node counts from the fitted model. |
| FLOPs per sample | Forward pass for one flow; one multiply-add = 2 FLOPs. Trees: mean number of split comparisons per flow (summed over trees), reported in its own column, not as FLOPs. | `torch.utils.flop_counter.FlopCounterMode` on a single flow. LSTM layers are added analytically (8·(in·h + h²) per step per layer), because the counter does not count cuDNN/aten LSTM ops. |
| Latency, batch | ms per 1,000 flows, passed as **one batch of 1,000**. | Model forward only (preprocessing reported separately). Median of 20 timed repeats after 5 warm-ups; `torch.cuda.synchronize()` around GPU timings. |
| Latency, single | ms per 1,000 flows, passed as **1,000 sequential single-flow calls**. | Same protocol. This is the streaming/online case. |
| Devices for latency | GPU: T4, FP32 eval and AMP (FP16) eval. CPU: Kaggle CPU, `torch.set_num_threads(1)` (deployment-like) and all cores. | Each (device, mode) is a separate column. |
| Peak GPU memory | `torch.cuda.max_memory_allocated()`: (a) during training (one epoch, batch 2,048, including DA batches for T3/T4); (b) during inference with batch 1,000 and 16,384. | Reset with `torch.cuda.reset_peak_memory_stats()` before each measurement. |
| Saved model size | Bytes of the saved FP32 `state_dict` (NN); `joblib` (RF) / `ubj` (XGBoost) file size. | Measured after training. |
| Training cost | Wall time per epoch and total GPU time per run (from the run logs). | Reported per run; summarized per model. |

Efficiency table, as it will appear in the paper (one row per model and input shape; values filled from the measurements):

| Model | Input (features / classes) | Params | FLOPs / flow | GPU batch ms/1k (FP32 / AMP) | GPU single ms/1k | CPU batch ms/1k (1 thread / all) | CPU single ms/1k | Peak GPU mem train / infer | Model size | Train time / run |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Transformer (ours) | 61 / 6 · 46 / 2 · 46 / 5 | | | | | | | | | |
| MLP | same three | | | | | | | | | |
| CNN-LSTM | same three | | | | | | | | | |
| Random Forest | same three | nodes | comparisons / flow | – | – | | | – | | CPU time |
| XGBoost | same three | nodes | comparisons / flow | – | – | | | – | | CPU time |

DA variants (T3/T4) have the same inference cost as T2 (alignment is a training-time loss only); their training time and training memory are reported separately.

All four transformer sizes of the H1 grid (d ∈ {32, 64} × layers ∈ {2, 3}) and both MLP sizes of H2 are measured, so the paper can show the accuracy/efficiency trade-off and not only the selected model. Note from the pilot: at d = 64 / 3 layers, the transformer (15.1 M FLOPs per flow) is **heavier than the CNN-LSTM baseline** (10.9 M); the smaller sizes decide whether the "lightweight" claim holds in FLOPs and latency.

**Measured in week 1 (`outputs/grid_w1/efficiency.json`); selected size d = 32, 2 layers.** Latency is in ms per 1,000 flows.

| Model | Input | Params | FLOPs / flow | Size | GPU batch FP32 / AMP | CPU 1 thread, batch | GPU mem infer, batch 16k |
|---|---|---:|---:|---:|---:|---:|---:|
| Transformer d32/l2 | 61 / 6 | 21,286 | 3.02 M | 92 KiB | 11.4 / 6.8 | 337 | 881 MB |
| Transformer d32/l2 | 46 / 2 | 20,194 | 2.11 M | 88 KiB | 11.4 / 6.6 | 266 | 670 MB |
| CNN-LSTM | 61 / 6 | 166,086 | 10.90 M | 657 KiB | 16.7 / 3.7 | 257 | 6,118 MB |
| CNN-LSTM | 46 / 2 | 165,826 | 8.32 M | 656 KiB | 8.7 / 3.1 | 169 | 4,718 MB |
| MLP 256-128-64 | 61 / 6 | 58,310 | 0.11 M | 238 KiB | 0.5 / 0.7 | 2.2 | 45 MB |

**Wording for the paper and docs (decided 2026-10-27):**
- The transformer is lighter than the CNN-LSTM in **parameters (~8×), FLOPs per flow (~4×), saved model size (~7×) and GPU inference memory (~7×)**.
- It is **not** faster than the CNN-LSTM in latency: the CNN-LSTM is faster with AMP on the GPU (3.7 vs 6.8) and on one CPU thread (257 vs 337 for 61 features; 169 vs 266 for 46).
- It is not lighter than the MLP on any metric.
- "Lightweight" therefore refers to parameters, FLOPs, size and memory relative to the CNN-LSTM, never to latency or to the MLP.

**Preliminary values (pilot, untrained weights; size and speed do not depend on training).** T4, torch 2.11; Kaggle CPU with 2 threads.

| Model | Input | Params | FLOPs / flow | Size | GPU batch ms/1k (FP32 / AMP) | GPU single ms/1k (FP32) | CPU batch ms/1k (1 thread / 2) | CPU single ms/1k (1 thread) | GPU mem infer, batch 1k / 16k | Peak GPU mem train |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Transformer | 61 / 6 | 108,806 | 15.1 M | 437 KiB | 17.0 / 10.9 | 1,227 | 618 / 376 | 1,493 | 120 / 1,749 MiB | 1,474 MiB (DG); 2,513 (MMD); 2,038 (CORAL) |
| Transformer | 46 / 2 | 106,626 | 10.9 M | 429 KiB | 14.2 / 9.9 | 1,218 | 480 / 265 | 1,413 | 91 / 1,328 MiB | 1,139 MiB |
| MLP | 61 / 6 | 58,310 | 0.11 M | 238 KiB | 0.44 / 0.60 | 354 | 1.8 / 1.1 | 160 | 12 / 45 MiB | 261 MiB |
| MLP | 46 / 2 | 54,210 | 0.11 M | 222 KiB | 0.48 / 0.65 | 361 | 1.8 / 1.1 | 165 | 11 / 44 MiB | – |
| CNN-LSTM | 61 / 6 | 166,086 | 10.9 M | 657 KiB | 10.2 / 3.4 | 669 | 191 / 112 | 869 | 391 / 6,118 MiB | 3,291 MiB |
| CNN-LSTM | 46 / 2 | 165,826 | 8.3 M | 656 KiB | 14.3 / 2.8 | 678 | 139 / 70 | 842 | 306 / 4,718 MiB | – |

The 46 / 5 shape is within 0.2% of 46 / 2 for every model. CNN-LSTM FLOPs include the LSTM: counted by `FlopCounterMode` where the torch version supports it (2.14), otherwise analytically (2.11); both give the same totals.

## 10. Post-hoc analyses

Run after the main grid, on saved models and predictions. They are **analyses, not model selection**: nothing here feeds back into hyperparameters or the choice of "ours". CPU kernels unless stated.

### 10.1 Feature-shift analysis (KS test)

- For every direction (source → target) and every feature: two-sample Kolmogorov–Smirnov statistic **D** between the source train sample and the target test sample, both after the source's preprocessing (log1p + standardization fitted on source train). KS is invariant to monotone transforms, so D equals the raw-feature D; preprocessing is applied for consistency with what the model sees.
- 100,000 rows per side (stratified-proportional subsample, fixed seed) to keep it cheap. With samples this large almost every p-value is ≈ 0, so the paper reports **D as the effect size**, ranks features by D, and gives p-values with Holm correction only for completeness.
- Also computed on **benign traffic only**, to separate covariate shift within a class from shift caused by different class mixes.
- Linked to results: Spearman correlation between a feature's D and its importance drop (10.2), and between the mean D of a direction and its cross-domain performance drop.

### 10.2 Feature importance: in-domain vs cross-domain

- **Transformer / MLP / CNN-LSTM:** SHAP values with `shap.GradientExplainer` (background: 500 rows of source train; explained: 2,000 rows stratified by class from the source test set (in-domain) and from each target test set (cross-domain)). All 5 seeds; mean |SHAP| per feature, averaged over seeds. CPU is enough for models this small (estimated < 1 CPU-hour in total).
- **Transformer, secondary:** CLS-token attention rollout averaged over the same rows, reported with the usual caveat that attention is not an explanation; used only to check agreement with SHAP (Spearman).
- **RF / XGBoost:** exact TreeSHAP on the same rows.
- Reported: top-10 features per (model, direction) in-domain vs cross-domain, rank correlation (Spearman, Kendall) between the two rankings, and top-10 overlap. Features with high shift (10.1) and high in-domain importance are flagged as likely causes of cross-domain degradation.

### 10.3 Near-duplicate leakage (agreed in §6)

- For each dataset: exact nearest-neighbour search of every **test** row against the **train sample** in the preprocessed feature space (L2), in chunks on the GPU. **Needs GPU: ≈ 0.3 GPU-hours** in total (largest case ~0.87M train × 1.0M test × 61 features).
- ε = 1st percentile of nearest-neighbour distances within the train sample (computed on a 100k subsample), fixed before looking at test results. The exact-match rate (distance 0) is reported too.
- Reported per class: near-duplicate rate, and in-domain scores (from the saved predictions) on the full test set vs on the test rows that have **no** near-duplicate in train.

Post-hoc compute: ≈ 0.3 GPU-hours (10.3) and a few CPU-hours (10.1, 10.2). Added to the week-2 budget.

## 10.4 Week-2 observations (recorded 2026-10-27; no result or selection changed)

Source: `outputs/grid_w2/` (kernel `nids-xdomain-grid-w2` v1: 170 runs, 0 left, 9.43 session hours) together with `outputs/grid_w1/`. All values are means over 5 seeds. These are observations, not conclusions; the statistical tests are in §8.1.

- **DA vs T1 on PR-AUC.** T3 (CE + MMD) and T4 (CE + CORAL) beat T1 on cross-domain PR-AUC in **0 of 6** binary directions.
  - **Below the attack prevalence** (worse than a random ranking; negative transfer): **T3 in 4 of 6** directions (nf_cic2018→unsw 0.065, ton→nf_cic2018 0.063, ton→unsw 0.067, unsw→ton 0.762 vs 0.768). **T4 in 4 of 6** (nf_cic2018→unsw 0.056, ton→nf_cic2018 0.059, ton→unsw 0.062, unsw→nf_cic2018 0.087 vs 0.089). **T1 in 0 of 6.**
- **DA vs T1 on macro-F1.** Higher only in scenario A and in unsw→nf_cic2018.
  - T3 is higher in 3 of 10 directions: cic2017→cic2018 +0.068, cic2018→cic2017 +0.030, unsw→nf_cic2018 +0.087.
  - T4 is higher in 4 of 10: the same three (+0.039, +0.023, +0.070) and nf_cic2018→ton family (+0.004).
  - In the other directions DA is lower by up to 0.257 (T4, nf_cic2018→unsw).
- **DA and the in-domain (source) test.** DA changes in-domain macro-F1 by −0.020 to +0.020.
  - The largest drop is cic2018→cic2017 (T3 −0.018, T4 −0.020); the largest gain is ton→nf_cic2018 family (+0.020 / +0.019).
  - In-domain PR-AUC changes by at most 0.001.
- **With CE, in-domain macro-F1 is about level across architectures:**

| Config | T1 Transformer | B1c MLP | B2c CNN-LSTM |
|---|---|---|---|
| cic2017 family | 0.940±0.003 | 0.940±0.000 | 0.939±0.001 |
| cic2018 family | 0.953±0.002 | 0.922±0.019 | 0.933±0.014 |
| nf_unsw binary | 0.999±0.000 | 0.999±0.000 | 0.999±0.000 |
| nf_ton binary | 0.847±0.012 | 0.836±0.010 | 0.828±0.004 |
| nf_cic2018 binary | 0.987±0.000 | 0.988±0.000 | 0.987±0.000 |
| nf_ton family | 0.891±0.011 | 0.880±0.006 | 0.875±0.005 |
| nf_cic2018 family | 0.846±0.002 | 0.852±0.002 | 0.851±0.004 |

  - Within 0.01 in 3 of 7 configs (cic2017 family, nf_unsw binary, nf_cic2018 binary).
  - The transformer is higher on cic2018 (+0.031 / +0.020), nf_ton binary (+0.011 / +0.019) and nf_ton family (+0.011 / +0.016).
  - It is lower on nf_cic2018 family (−0.006 / −0.005).
- **Baselines with CE vs LA:** every model's reported loss is CE (`outputs/grid_w2/loss_rule.json`). Source val: T1 0.9563 vs T2 0.9002; B1c 0.9531 vs B1 0.8951; B2c 0.9542 vs B2 0.8986.

## 10.5 Pre-registered: target-statistics standardization (recorded 2026-10-27, before any code or run)

One extra, **training-free** method, an AdaBN-style input renormalization. Nothing is retrained, and no existing result or selection changes.

- **Models.** Every saved DG model of **T1, B1c and B2c**: 3 models × 7 configs × 5 seeds = **105 models**, as saved by `nids-xdomain-grid-w1` and `-w2` (`model.pt`, `preprocessor.npz`, `result.json`).
- **Directions.** All **cross-domain** test sets of each model: the same 10 directions as the DA runs, 150 (model, seed, direction) evaluations.
- **Method.** The source-fitted transform is z = (s(x) − μ_src) / σ_src, with s(x) = sign(x)·log1p(|x|). For the target test set it is replaced by z = (s(x) − μ_tgt) / σ_tgt.
  - μ_tgt and σ_tgt are the per-feature mean and std of s(x) over the **unlabeled target DA pool**. This is the same label-agnostic 500k-row pool as for DA (`in_da_pool`), unfiltered by task, so the family task's `Other` rows stay in.
  - The std floor is the same as at training (σ < 1e-6 → 1).
  - No target labels are used. No model weights, batch-norm statistics or thresholds change.
- **Binary threshold.** Unchanged: the source-val threshold stored in each run's `result.json`.
- **Metrics.** Macro-F1, balanced accuracy and per-class results (argmax) for both standardizations, plus metrics at the source-val threshold. Binary tasks add PR-AUC with the target attack prevalence; family tasks add chance-level macro-F1 (§4 rule 6).
- **Reproduction check.** The source-standardized predictions are recomputed in the same kernel and compared with the saved `result.json` metrics and `pred_<ds>.npz` logits (argmax agreement; macro-F1 and PR-AUC difference). A mismatch above 1e-3 in macro-F1 or PR-AUC is reported and the run is flagged.
- **Statistics.**
  - Per (model, direction): target-std vs source-std, paired t-test over the 5 seeds.
  - Across directions: Wilcoxon signed-rank on the per-direction seed means, for each model.
  - Holm–Bonferroni within each metric family, as in §8.1.
  - **Primary metric:** macro-F1. Secondary: PR-AUC (binary only) and balanced accuracy.
- **Reporting.**
  - Target-std results are always shown **next to** the source-std results of the same models.
  - The method is reported whatever the outcome. It is a post-hoc addition, labelled as such in the paper, decided after the week-2 results were seen.
  - It is not combined with DA, and nothing in it is selected using the target.
- **Kernel.** `nids-xdomain-adapt`, GPU, inference only. It attaches clean, splits and the week-1 and week-2 grid outputs.
- **Cost estimate.** About 95M target rows per pass, two passes (source-std reproduction and target-std), about 190M rows in total; two thirds of them go through the transformer and CNN-LSTM. At ≈ 150k rows/s on a T4, plus data loading and pool statistics, this is ≈ 25–35 min, i.e. **≈ 0.5 quota hours** of the 15.4 h left this week. On a CPU kernel it would cost no GPU quota but take ≈ 5 h.

## 10.6 Agreed protocol: tree baselines and post-hoc analyses (recorded 2026-10-27, before any code or run)

Decided by the author on 2026-10-27. This refines §5 (B3/B4) and §10.1–10.3. Nothing here changes an existing result or selection. Target labels are used only for scoring.

### Tree baselines B3 (Random Forest) and B4 (XGBoost): Kaggle CPU kernels

- **Settings: the earlier paper's** (`~/Projects/nids-cnn-lstm/configs/default.yaml`).
  - **RF:** 200 trees, full depth (`max_depth = None`), `n_jobs = -1`.
  - **XGBoost:** `hist`, 300 rounds, depth 8, learning rate 0.1, early stopping after 20 rounds on source-val `mlogloss`, objective `multi:softprob` for every task. The one change is `subsample = colsample_bytree = 0.8`, so that the 5 seeds differ (§5).
  - No tuning.
- **Data:** the same 7 DG configs, 5 seeds (`random_state` = seed), the same `*_used` train / val / test samples, and the same test sets (in-domain and every cross-domain target).
  - Inputs go through the same source-fitted signed-log1p + standardization. Trees are invariant to it, and it puts TreeSHAP in the same space as the neural-network attributions.
- **Two decision rules from the same fit** (§5):
  - **argmax** of p(y|x);
  - **post-hoc LA**: argmax of log(p + 1e-12) − τ·log π, with τ = 1 and π = the source train prior.
  - For binary tasks, each rule has its own source-val threshold (as for the neural networks), and PR-AUC uses the rule's normalized scores.
  - The reported rule for each tree model follows the pre-registered loss rule (§8): higher mean source-val macro-F1 over 7 configs × 5 seeds. Both rules go in the appendix.
- **Metrics:** as for the neural networks (macro-F1, balanced accuracy, accuracy, per-class results, confusion matrix; PR-AUC with prevalence; chance level).
- **Comparability with published RF/XGBoost on CIC-IDS2017 → CSE-CIC-IDS2018** (the author cites Kilic & Sengul, IEEE Access 2026): for the scenario A direction cic2017→cic2018, **accuracy and macro-F1** are reported for every model (T1, T2, T3, T4, B1/B1c, B2/B2c, B3, B4). Any comparison with published numbers must state the protocol differences: cleaning (deduplication, conflict removal, invalid classes), the 6-family label mapping, caps and splits.
- **Reference values from Kilic & Sengul (IEEE Access 2026), as given by the author from the paper's abstract (2026-10-27).** They are used only as reference rows in the cic2017→cic2018 table, never as a target or for any choice.
  - **Their protocol:** flow-based RF and XGBoost trained on CICIDS2017 and tested on CSE-CIC-IDS2018, in a unified 80-feature CICFlowMeter space after removing Flow ID, IPs and Timestamp.
  - **In-domain:** near-perfect accuracy and weighted F1 (macro-F1 ≈ 0.90).
  - **Cross-dataset macro-F1:** RF 0.127, XGBoost 0.119, with high overall accuracy.
  - SHAP-guided feature reduction raised RF to 0.166, and an additional port-removal ablation to 0.207. XGBoost did not improve.
  - **Protocol differences to state next to these values:**
    - our cleaning (deduplication, conflict removal, rows with negative `Fwd Seg Size Min` dropped, documented redundant-column exceptions, giving 61 features vs their 80);
    - our 6-family label mapping vs their label set;
    - classes dropped as known-invalid;
    - the caps (benign 500k, 100k per family) and our stratified splits and test sampling;
    - our macro-F1 is over the 6 families present.
  - Their numbers come from the abstract only (not checked against the full text), so the table cites them as reported values.
- **Efficiency (§9):** for each (model, input shape), measured on seed 0 of the first config with that shape:
  - total nodes and leaves;
  - mean comparisons per flow, i.e. the decision-path length summed over trees, on 10k test rows;
  - saved model size (joblib for RF, ubj for XGBoost);
  - CPU latency in ms per 1k flows, batch and single, with 1 thread and with all cores;
  - fit time per run.
- **Saved per run:** predictions (`pred_<ds>.npz`) and the XGBoost model (`.ubj`). Full-depth RF models are not saved because of their size (as in the earlier paper).
- **Sharding:** 70 runs (2 models × 7 configs × 5 seeds) are spread over **4 CPU kernels** (`nids-xdomain-trees-1` … `-4`) by a fixed greedy longest-first assignment on estimated cost. Each kernel is resumable (11 h budget), as in the grid.
- **TreeSHAP, in the same kernels:**
  - **XGBoost:** exact TreeSHAP (`pred_contribs`, the margin of the row's true class) on the P2 rows (2,000 per test set).
  - **RF:** exact path-dependent TreeSHAP (`shap.TreeExplainer`, the probability of the true class) on **10 trees chosen at random** (fixed seed) from each forest, on **500** P2 rows per test set (the first 500 of the P2 order). The SHAP values of a forest are the mean of its trees' SHAP values, and the trees are i.i.d., so this is an unbiased Monte-Carlo estimate of the full forest's attributions. Full-depth trees make exact SHAP over all 200 trees too expensive.

### P1. Feature shift (KS): Kaggle CPU kernel `nids-xdomain-shift`

- **Directions:** all 10 directions (task-specific samples, with `Other` dropped for b_family).
  - Source sample: source train. Target sample: target test.
  - **100,000 rows per side**, stratified-proportional, fixed seed.
- **D per feature**, two-sided `ks_2samp`:
  - (a) with **the same transform on both sides**, which equals raw-feature D because KS is invariant to monotone maps;
  - (b) the same on **benign rows only**;
  - (c) **added post hoc:** source rows with source standardization vs target rows with **target-pool** standardization (§10.5), i.e. the shift left after matching the target mean and std.
- **Reported:** D as the effect size, features ranked by D, mean D per direction. p-values are Holm-corrected within each direction and variant, for completeness only.
- Many features are discrete or tied (ports, flags, counts). D is still well defined, and the report notes the ties.

### P2. Feature attribution, in-domain vs cross-domain: GPU kernel `nids-xdomain-posthoc`

- **Models:** T1, B1c and B2c (the reported models), 7 configs × 5 seeds, plus B3/B4 TreeSHAP from the tree kernels.
- **Rows:** for every (task, test set), **2,000 rows stratified by class with water-filling** (small classes kept whole, the rest shared equally). Fixed seed `default_rng([20261029, crc32(task/dataset)])`. The **same rows** are used for every model and seed, including the trees.
- **Method: expected gradients** (the estimator of `shap.GradientExplainer`), implemented in torch.
  - **200 samples per row:** a background row b drawn from **500 source-train rows** (fixed seed), α ~ U(0, 1), gradient of the **true-class logit** at b + α(x − b), times (x − b).
  - FP32, computed in each model's own standardized input space.
  - Check: completeness error |Σ attributions − (f(x) − E_b f(b))|, reported.
- **Importance:** mean |attribution| per feature, normalized to sum to 1 for each (model, seed, test set), then averaged over seeds.
- **Attention rollout (T1, secondary):** head-averaged attention with the residual (0.5·A + 0.5·I, rows renormalized), multiplied across layers, CLS row over the feature tokens, averaged over the same rows. Compared with the expected-gradients ranking by Spearman.
- **Reported per (model, direction):** top-10 features in-domain vs cross-domain, Spearman and Kendall between the two importance vectors, and top-10 overlap.
- **Linking, done locally from the P1/P2 outputs:**
  - per direction and model, Spearman between feature D (P1a) and the importance change (cross − in-domain);
  - across the 10 directions, Spearman between mean D and T1's cross-domain macro-F1 drop (in-domain − cross-domain; n = 10, a small sample).

### P3. Near-duplicate leakage: the same GPU kernel

- **Per DG config (7):** the train sample and test sample, with the task's `drop` applied, in the source-standardized space. It is checked to equal the saved T1 seed-0 `preprocessor.npz`.
- **Distances:**
  - exact L2 nearest neighbour in FP32: matmul candidates (top-8), then the exact distance recomputed for those candidates;
  - **ε = 1st percentile** of the nearest-neighbour distance (self excluded) of 100,000 train rows against the full train sample, fixed before any score is computed;
  - exact duplicates counted by hashing the raw feature rows.
- **Reported per class:** test rows with a near-duplicate in train (count and rate) and exact matches.
  - In-domain macro-F1, balanced accuracy and PR-AUC of T1, B1c and B2c (5 seeds, from the saved `pred_<ds>.npz`) on **all test rows vs only the rows without a near-duplicate**. Recall per class is reported on the same split.

### Compute and quota

| Kernel | Hardware | Estimate | GPU quota |
|---|---|---|---|
| `nids-xdomain-trees-1…4` | CPU | RF ≈ 15–30 min per fit, XGBoost ≈ 3–8 min, so ≈ 12–20 CPU hours in total, ≈ 3–5 h per kernel. Uncertain: full-depth RF cost depends on the data; resumable if a kernel hits its budget. | 0 |
| `nids-xdomain-shift` | CPU | ≈ 15 min | 0 |
| `nids-xdomain-posthoc` | GPU T4×2: P2 on GPU 0 and P3 on GPU 1 in parallel | P2: 255 (model, seed, test set) units × 400k forward/backward passes ≈ 40–55 min, plus loading; P3 ≈ 15 min | **≈ 1.0 h** of the 15.1 h left this week |

**Implementation notes (2026-10-27, from building and smoke-testing; no change to the protocol):**
- **Tree kernels avoid torch.** They import shared helpers from `nidsx.common`, because on macOS torch and XGBoost bundle conflicting OpenMP runtimes.
- **XGBoost class encoding.** XGBoost is trained on the classes present in the source train sample, encoded 0..k′−1. Every real source sample has all k classes, so this is the identity; the smoke data lacks classes.
- **CNN-LSTM gradients.** For the expected gradients, only the LSTM module of the CNN-LSTM is put in train mode, because cuDNN's LSTM backward pass requires it. It is a single layer with no dropout, so the forward output is unchanged (verified: maximum difference 0). BatchNorm and Dropout stay in eval mode.
- **Completeness check.** Expected-gradient completeness is a Monte-Carlo quantity. On the smoke models, the median relative error per row is 0.03–0.18 at 200 samples and 0.03–0.06 at 2,000.
- **Nearest-neighbour search.** The chunked search matches brute force to within 2.4·10⁻⁷, including the self-exclusion across chunk boundaries.
- **`nids-xdomain-posthoc` v1 (2026-10-27): P2 failed and P3 completed.**
  - **Failure:** P2 ran out of CUDA memory on the first CNN-LSTM model (B2c, cic2017, seed 0). At 256 rows × 200 samples = 51,200 interpolated inputs per forward/backward batch, cuDNN's train-mode LSTM requested 16.3 GiB on a 14.6 GiB T4. T1 and B1c had run fine at that batch size.
  - **P3:** completed on the other GPU (7 configs, 20.3 min). It is kept from v1 (`outputs/posthoc/v1/neardup_summary.json`) and not re-run, because it is deterministic and its code is unchanged.
  - **v2 changes (no protocol change):**
    - expected-gradient batch capped per model (`posthoc.eg_batch`: CNN-LSTM 8,192, about 2.5 GB on CPU; transformer and MLP 51,200);
    - each model's records saved as soon as it finishes, so a crash keeps completed models;
    - P2 split over both GPUs (`posthoc.parts: [attrib]`).

## 10.7 Pre-registered: attribution ranking stability re-check (recorded 2026-10-28, before running)

Feature-importance rankings will support a claim in the Discussion. P2 used 200 expected-gradient samples per row, and the completeness errors on the real models (median relative error 0.12–0.27) show noticeable Monte-Carlo noise per row. This check measures how stable the rankings are.

- **Subset:** **seed 0** of T1, B1c and B2c, for all 7 configs and every test set (in-domain and cross-domain): 21 models, 51 (model, test set) units.
  - The same 2,000 attribution rows and the same 500 background rows as P2.
  - **2,000 samples per row** instead of 200. Everything else is unchanged.
- **Measures, per (model, config, test set):**
  - **Spearman** (primary) and top-10 overlap between the seed-0 importance vectors at 200 and at 2,000 samples;
  - for context, the seed-to-seed Spearman at 200 samples (seed 0 vs seed 1), i.e. the variation from training alone.
- **Reported:** median and minimum over the units, per model. Also the stability of the **seed-averaged** in-domain-vs-cross-domain comparison: the Spearman between the importance change (cross − in-domain) computed with seed 0 at 200 samples and at 2,000.
- **Kernel:** `nids-xdomain-posthoc` v3, `posthoc.parts: [recheck]`, split over both GPUs.
  - Estimate from the v2 timings (×10 samples): ≈ 44 GPU-min, so ≈ 25–30 min of session, **≈ 0.45 quota hours**. This is above the 0.3 h first quoted; the full seed-0 set was kept so that every direction is checked.
- **Use of the result:** it decides only how firmly rankings are worded. No result, selection or protocol depends on it.

## 10.8 Pre-registered: T5 = transformer + CE + DANN (recorded 2026-10-28, before any code or run)

**Why.** T3/T4 (MMD, CORAL) are moment-matching methods. A reviewer can object that only "classical" DA was tested. T5 adds the standard adversarial method, DANN (Ganin et al., *Domain-adversarial training of neural networks*, JMLR 2016), under the same protocol. It is a **post-hoc addition** decided after the week-2 results were seen, and the paper labels it as such. It is reported whatever the outcome; nothing about it is selected on target data. No existing result, selection or test family changes.

**Method.**
- **Where:** the same embedding that MMD/CORAL align: `model.embed(x)`, i.e. the layer-normed CLS token of the transformer (d = 32).
- **Domain classifier:** a small MLP, `Linear(d, 64) → ReLU → Linear(64, 1)` (one hidden layer of 64), PyTorch default initialisation under the run seed. Its input is the embedding passed through a **gradient reversal layer** (GRL). The GRL is the identity in the forward pass and multiplies the gradient by −λ_p in the backward pass.
- **Domain data:** every step uses the source train batch (2,048 rows) and 2,048 rows drawn with replacement from the **same label-agnostic 500k unlabeled target DA pool** as T3/T4 (`in_da_pool`, unfiltered by task, source-fitted preprocessing). Domain labels: source 0, target 1.
- **Loss:** CE(source logits, y) + BCE-with-logits(domain logits, domain labels), with the BCE averaged over all 4,096 rows. The domain classifier gets the full gradient of the BCE. The encoder gets that gradient scaled by −λ_p.
- **GRL schedule (Ganin et al., 2016):** λ_p = 2 / (1 + exp(−10·p)) − 1, where p is training progress, updated **every step**: p = (completed steps) / (max_epochs × steps per epoch), with max_epochs = 30 (`training.max_epochs`). λ_p rises from 0 to 0.987 at p = 0.5 and to ≈ 1 at the end. Early stopping can end a run before p = 1.
- **Maximum alignment weight = 1**, taken from the literature (the schedule above saturates at 1) and equal to T3/T4's λ = 1. It is **not tuned**. T3/T4's 5-epoch linear warm-up does not apply; the λ_p schedule replaces it.
- **Learning rate: not Ganin's annealing.** We use the per-config learning rate of the H1 selection with AdamW and ReduceLROnPlateau, exactly as in T1–T4, so that T5 differs from T3/T4 only in the alignment term. The domain classifier's parameters are in the same optimizer (same learning rate and weight decay). Gradient clipping (norm 1.0) applies jointly. The domain classifier and its loss run in FP32 outside autocast, as the MMD/CORAL losses do.
- **Everything else is as T3/T4:** size d32/l2 (one size, §7), CE base loss, batch 2,048, max 30 epochs, patience 5, early stopping on **source-val macro-F1**, binary threshold maximising F1 on **source val**. The §8 caveat on source-val early stopping under DA applies too.

**Runs.** Block **T5**: the same 10 directions as T3/T4 (2 scenario A, 6 scenario B binary, 2 scenario B family) × 5 seeds = **50 runs**. Each run is tested on the source test (in-domain) and the target test (cross-domain), as in T3/T4. Run ids are `T5__transformer__<config>__to_<target>__s<seed>`.
- **Kernel:** `nids-xdomain-grid-dann` (GPU T4 ×2). It attaches clean, splits and `nids-xdomain-grid-w1`. The settings come from the week-1 `selection.json`, SHA-256 checked as in week 2. The kernel is resumable with an 11 h budget.
- **Saved per run:** as T3/T4 (`result.json`, `pred_<ds>.npz`, `model.pt`, `preprocessor.npz`), plus `domain_clf.pt`. Inference and model size are unchanged, because the domain classifier exists only at training time.
- **Diagnostics, logged per epoch:** domain BCE, domain-classifier accuracy on the training batches, and λ_p. A domain accuracy near 0.5 means that the classifier cannot separate source from target embeddings. This is reported as a diagnostic and never used for selection.
- Output in `outputs/grid_dann/` (`grid_report.txt`, `grid_summary.json`).

**Statistics** (local, `python -m nidsx.stats --dann`; output `outputs/stats/dann_stats_report.txt` / `dann_stats_summary.json`). These are new families. §8.1, its supplementary T1/T3/T4 Friedman, §8.2 and §10.5 keep their committed results and adjusted p-values unchanged.
- **(A) Friedman T1 / T3 / T4 / T5, cross-domain** (no adaptation, MMD, CORAL, DANN), on per-direction seed means: **PR-AUC** (6 binary directions) and **macro-F1** (10 directions). Holm over these 2 tests, as their own family. Mean ranks are reported. The committed T1/T3/T4 test (`friedman_t1_t3_t4.txt`) stays as it is and is reported next to it.
- **(B) T5 vs T1, paired**, difference = T5 − T1, with the same cells as T3/T4 in §8.1:
  - 10 in-domain cells (T5's source test vs T1's source test) and 10 cross-domain cells (T5's target test vs T1's cross-domain cell);
  - metrics: **macro-F1 (primary)**, balanced accuracy (argmax), PR-AUC (binary cells: 6 + 6);
  - per cell: two-sided paired t-test over the 5 seeds (seed i with seed i); zero-variance cells are reported as n/a and left out of the correction;
  - across cells: two-sided exact Wilcoxon signed-rank on per-cell seed means, one per setting (in-domain, cross-domain).
  - **Holm–Bonferroni**, α = 0.05, one family per (metric, level) **within this section only**: (a) the per-cell t-tests (20 for macro-F1), (b) the 2 Wilcoxon tests.
- **Descriptive, not tested:** for the 6 binary cross-domain cells, the number of cells and runs with PR-AUC below the target attack prevalence (as in §8.2), for T5 next to T1, T3 and T4. Also the domain-classifier accuracy at the best epoch, per direction.
- **Reported for every test:** as in §8.1 (mean difference, sign count, raw p, Holm-adjusted p).

**Outputs, as for T3/T4.** T5 is added to the DA ablation table (Table 4), the statistical-tests table (Table 6, as the new §10.8 families) and the Scenario A cic2017→cic2018 table (accuracy and macro-F1). It is added to the PR-AUC-below-prevalence counts. The §0 claim-3 wording in PROJECT_STATUS is then revised from "three label-free adaptation methods" to include DANN, whatever the result.

**Cost estimate**, from the measured week-2 runs (T4 CORAL: 50 runs, 6.04 single-GPU hours, mean 24.1 epochs, 16.9 s per epoch). DANN's per-step work matches CORAL's: one encoder pass over 2 × 2,048 rows, a domain head of about 2k parameters, and no kernel matrix.
- **Central:** ≈ 6 single-GPU hours, ≈ **3.3 session hours** (2 GPUs; the measured week-2 ratio of session time to summed GPU time was 0.51).
- **Pessimistic:** every run uses all 30 epochs and each epoch costs 1.3 × CORAL's: ≈ 9.8 GPU hours, ≈ **5.4 session hours**.
- Quota on 2026-10-28: 14.12 h left of 30, resetting 2026-10-31.

**Outcome (2026-10-28; nothing above was changed after the run).** Kernel `nids-xdomain-grid-dann` v1: 50/50 runs, 2.32 session hours (below the central estimate). Results and wording are in PROJECT_STATUS §0.3. In short: no cross-domain difference between T5 and T1 is Holm-significant; the T1/T3/T4/T5 Friedman is not significant (PR-AUC p_Holm 0.14, macro-F1 0.54); the significant results are in-domain losses for T5 (balanced accuracy, Wilcoxon p_Holm 0.020); the domain-classifier accuracy at the best epoch is 0.435–0.498.

## 11. Post-hoc robustness experiments (pre-registered 2026-10-28)

Recorded before any code for them was written. Their purpose is to anticipate two reviewer objections: "the cross-domain collapse is just label shift" (E1) and "DA failed because λ was not tuned" (E2). Both are **post-hoc additions**, decided after all main results were seen, and the paper labels them so. They are reported whatever the outcome.
- No existing result, configuration value, split or selection changes.
- New settings are added as new keys of `configs/train.yaml` (version bump). No existing key changes value.
- Target labels are used only for final scoring and for the E1 oracle diagnostic. Neither is ever used for a choice.

### E1. Label-shift correction: BBSE (Lipton, Wang & Smola, ICML 2018), training-free

**Models.** The saved final models of **T1, B1c, B2c** (CE) and **B3, B4** (argmax rule, as reported): 7 DG configs × 5 seeds each, evaluated on **all 10 cross-domain directions**. That is 5 models × 10 directions × 5 seeds = **250 (model, direction, seed) evaluations**.
- **NN models:** `model.pt` and `preprocessor.npz` from the grid-w1/w2 outputs. Inference is on the GPU with exactly the inference path of the original runs (AMP, `train.predict_logits`).
- **XGBoost (B4):** the saved `model.ubj` from the tree kernels.
- **RF (B3):** the full-depth forests were never saved (§10.6). They are **refitted deterministically** with the same data, preprocessing and `random_state = seed`. RF fitting does not depend on `n_jobs`.
- **Reproduction check, every model:** test predictions are recomputed and compared with the saved `pred_<ds>.npz` and the committed metrics. It reports argmax agreement and the |difference| in macro-F1 and PR-AUC. A difference above 1e-3 is flagged and reported, as in §10.5.

**Decision rule** (each model's reported rule):
- family tasks: argmax;
- binary tasks: the source-val F1 threshold stored with the run, applied to P(attack). This is the `val_threshold` rule in the run summaries.
- The **uncorrected comparator uses the same rule**, so every comparison is like for like.
- **Secondary, descriptive only:** binary with plain argmax (the rule of the main tables, §8.1) is also reported, uncorrected vs BBSE, so that E1 can be read against Tables 3/4.

**Procedure, per (model, seed, direction):**
1. **Source-val confusion.** On the **source val** sample, compute the joint confusion matrix C[i, j] = P_S(ŷ = i, y = j), with rows = predicted and columns = true, normalised to sum to 1.
2. **Target predicted distribution.** On the **unlabeled target DA pool** (the existing 500k-row, label-agnostic pool, disjoint from target test; source-fitted preprocessing), compute μ̂_T[i] = P_T(ŷ = i).
3. **Weights.** Solve w = C⁻¹ μ̂_T by least squares (`numpy.linalg.lstsq`), clip w to ≥ 0, then renormalise so that Σ_j w_j π_S,j = 1, where π_S is the **source-train prior** (the prior stored with the run).
   - If cond(C) > 1e6 (2-norm), or C is singular, use the **RLLS-style regularised solution** (Azizzadenesheli et al., ICLR 2019): w = 1 + θ, with θ = argmin ‖Cθ − (μ̂_T − C·1)‖² + 10⁻³‖θ‖², i.e. shrinkage towards w = 1. It is followed by the same clip and renormalisation. Every use is logged.
   - Also logged: cond(C), the raw w before clipping, and the number of clipped classes.
4. **Corrected posteriors on target test:** p_T(y | x) ∝ w_y · p_S(y | x), where p_S is the model's softmax (NN) or `predict_proba` (trees).
   - Prediction uses argmax for families and the **unchanged source-val threshold** on the corrected P(attack) for binary.
   - If all weights of a row's support are 0, that row keeps p_S (counted and logged).
5. **Metrics on target test:** macro-F1 and balanced accuracy (primary: macro-F1), plus PR-AUC for binary.
   - **Note, stated in the paper:** for binary, the corrected P(attack) = w₁p₁ / (w₀p₀ + w₁p₁) is a strictly monotone function of p₁ whenever w₀, w₁ > 0, so **PR-AUC is unchanged by construction**. It can only change if a weight is clipped to 0. It is reported to show this.

**Diagnostics (never a method):**
- **Oracle prior, a diagnostic upper bound:** the same correction with the **true target-test prior** q, i.e. w_j = q_j / π_S,j. It shows how much of the cross-domain gap label shift could explain at best. It uses target labels and is labelled as such everywhere.
- **Prior-estimation error:** q̂_j = w_j π_S,j (BBSE estimate) vs the true target-test prior q, as **L1 error** Σ_j |q̂_j − q_j| per (model, seed, direction), with mean over seeds per direction.
- **Known violation of the label-shift assumption, stated in the paper:** for the two family directions, the DA pool contains the target's `Other` traffic (it is label-agnostic, §1), while target test excludes `Other`. In every direction, p(x | y) also differs between datasets (P1), which BBSE assumes away.

**Statistics (family "E1"; BBSE vs uncorrected, difference = BBSE − uncorrected):**
- **Per model:** two-sided exact Wilcoxon signed-rank over the **10 directions** (per-direction seed means; **6** binary directions for PR-AUC). There are **5 tests per metric**, with **Holm across the 5 models**, separately per metric (macro-F1, balanced accuracy, PR-AUC).
- **Per cell:** two-sided paired t-test over the 5 seeds, per (model, direction).
  - Holm across **all cells of that metric in E1**: 50 for macro-F1 and balanced accuracy, 30 for PR-AUC. This is our reading of "within the direction set".
  - Zero-variance cells are reported as n/a and left out of the correction, as in §8.1. For PR-AUC this will usually be every cell.
- The oracle-prior results and the L1 errors are descriptive and are not tested.

**Kernels:**
- `nids-xdomain-bbse-nn` (GPU; attaches clean, splits, grid-w1, grid-w2). Estimate ≈ 105 models × (val + 1–2 pools + 1–2 test sets) ≈ 250M rows, ≈ **0.5–0.8 quota hours**.
- `nids-xdomain-bbse-trees` (CPU; attaches clean, splits and trees-1…4 for `model.ubj`; RF refit ≈ 1.6 CPU-hours as measured, plus predictions; ≈ 2.5 h; 0 GPU quota).
- Output: `outputs/bbse/`.

### E2. Alignment-weight sensitivity for MMD (T3) and CORAL (T4)

- **λ ∈ {0.1, 0.3, 3}**; λ = 1 is the existing T3/T4 runs. The same 5-epoch linear warm-up to λ is used, so only the target value of the ramp changes.
- **Everything else is identical to the final T3/T4 runs:** CE, d = 32, 2 layers, the per-config learning rate of the week-1 selection (SHA-256 checked), batch sizes, the DA pool, max 30 epochs, patience 5, early stopping on source-val macro-F1, and the binary threshold on source val.
- **Runs:** all 10 directions, **seeds 0, 1, 2**: 2 methods × 3 λ × 10 directions × 3 seeds = **180 GPU runs**.
  - Run ids: `E2__<mmd|coral>__lam<λ>__<config>__to_<target>__s<seed>`.
  - Kernel: `nids-xdomain-e2` (GPU T4×2), the existing resumable runner.
  - **Model selection:** source-val macro-F1 only. No λ is selected for any reported method.
- **Comparison set (seeds 0–2 only, for a fair comparison):** λ = 1 (the existing T3/T4 runs, seeds 0–2) and T1 (its cross-domain cells, seeds 0–2).
- **Reported:** cross-domain macro-F1 (10 directions) and PR-AUC (6 binary directions), mean ± std over the 3 seeds per (method, λ, direction), plus the mean over directions, for λ ∈ {0.1, 0.3, 1, 3} and T1.
- **Statistics (family "E2"):**
  - **Friedman omnibus**, per method (MMD, CORAL) and per metric: the 5 conditions {T1, λ = 0.1, 0.3, 1, 3} over the 10 directions (macro-F1) or the 6 binary directions (PR-AUC), on seed-0–2 means. That is **4 tests, Holm over the 4**. Mean ranks are reported.
  - **Pairwise, to answer the key question** "does any λ beat T1, and is it significant?": a two-sided exact Wilcoxon of each λ vs T1, per method and metric, on the same seed means. That is **8 tests per metric** (2 methods × 4 λ), with **Holm over the 8 within each metric** (family "E2-pairwise").
  - **Stated limit:** with 6 PR-AUC directions, the smallest exact two-sided Wilcoxon p is 0.031, so no PR-AUC pairwise test can survive Holm over 8 (0.031 × 8 > 0.05). With 10 directions the smallest p is 0.002, which can.
  - **Answer criterion:** "a λ beats T1" means a higher mean over directions **and** a Holm-significant pairwise test in its favour. A λ that is best only in hindsight on the target is reported as such, an oracle choice, and never as a method.
- **Cost:** measured T3/T4 wall time per run (729 s / 435 s) × 90 runs each ≈ **29 GPU hours**, ≈ **15 session hours** (measured session/GPU ratio 0.51). The pessimistic case (all 30 epochs) is ≈ 19 session hours.
  - Quota on 2026-10-28: 11.80 h left of 30, resetting 2026-10-31 00:00 UTC.
  - **Session 1** starts after the E1 kernel, with a session budget of **9.0 h**. This leaves a margin against quota exhaustion, which would kill the session.
  - **Session 2** resumes from session 1's output after the reset.
  - Output: `outputs/e2/`.

### Outputs (both experiments)
- `outputs/paper/table10_bbse.md` / `.csv`: per model, uncorrected vs BBSE vs oracle prior. It has the mean over directions plus per-direction rows, and the L1 prior error.
- `outputs/paper/table11_lambda_sensitivity.md` / `.csv`.
- `outputs/paper/fig8_lambda_sensitivity.png` / `.pdf`: mean cross-domain macro-F1 (left) and PR-AUC (right) vs λ (log x-axis) for T3 and T4, with ± std bands (std over the 3 seeds of the mean over directions) and T1 (seeds 0–2) as a horizontal dashed line.
- `outputs/stats/e1_e2_stats_summary.json`, with every test of both families.

## 12. Open items

- [x] T4 ×2 quota accounting: charged by session time (0.17 h for a 10-minute session on 2 × T4); see §7.
- [x] Cleaning v3 (meta columns): all 5 outputs, with `meta_*` dropped, are byte-identical to v2; per-class counts, step counts and feature lists are unchanged (2026-10-26).
- [x] Split kernel `gltaczeynalzade/nids-xdomain-splits` v1 (2026-10-26, `configs/splits.yaml` v1): input SHA-256 values verified; all per-class counts identical to §3 (0 differences); output SHA-256 values in `outputs/splits/split_summary.json`.
- [x] Pilot run `nids-xdomain-pilot` v1 (2026-10-26): speeds, convergence and efficiency measured; §7 estimate replaced by measurements; preliminary NN efficiency values in §9.
- [x] Week-1 grid `nids-xdomain-grid-w1` v1 (2026-10-27): 224 runs, 0 failures; H1 selected d32/l2 (one size, mean val 0.9515 vs best 0.9541); results in `outputs/grid_w1/`.
- [x] Week-1 review decisions (2026-10-27): CE baselines B1c/B2c added; loss rule pre-registered; T3/T4 base loss = CE; reference levels for PR-AUC and family macro-F1; efficiency wording (§5, §7, §8, §9, §4).
- [ ] Week-2 kernel `nids-xdomain-grid-w2`: B1c, B2c, T3 (CE + MMD), T4 (CE + CORAL); written and smoke-tested (2026-10-27), not yet run.
- Week-1 cross-domain results against the reference levels (§4 rule 6; observation, not a selection input):
  - **Scenario B family tasks:** all 8 cross-domain cells (4 models × 2 directions) are **at or below chance** (macro-F1 0.13–0.19 vs 0.20).
  - **Scenario A:** the cross-domain cells are 0.15–0.30 vs a chance level of 0.167. Only the transformer is clearly above it.
  - **Binary, PR-AUC below the attack prevalence (worse than random ranking):** 7 of 24 cross-domain cells, all with UNSW or CIC2018 as the target (prevalence ≈ 0.089).
  - **Binary, nf_ton as the target:** the prevalence is 0.768, so PR-AUC values of 0.68–0.90 are only modestly above random.
- [ ] Time-based splits: decision deferred (§6.3).
