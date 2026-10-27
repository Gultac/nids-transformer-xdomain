# Project status

**Paper (final framing, 2026-10-27):** *Beyond In-Distribution Accuracy: A Leakage-Controlled Cross-Dataset Evaluation of Lightweight Transformers and Unsupervised Domain Adaptation for Network Intrusion Detection* (target: Q1 journal). The working title until 2026-10-27 was *Beyond In-Distribution Accuracy: A Lightweight Transformer Framework for Generalizable Network Intrusion Detection Under Class Imbalance*. Claims and evidence are in §0.

**Goal:** a lightweight transformer for flow-based intrusion detection, evaluated on more than in-distribution accuracy. The questions are how well it generalizes across datasets (cross-domain) and how it handles severe class imbalance. Rows that are duplicated or carry conflicting labels inflate in-distribution scores, so they are removed before any experiment.

**Stage (2026-10-27):** EDA, cleaning, splits, pilot, the week-1 and week-2 grids (310 final GPU runs + 84 tuning runs), target-statistics standardization (150 evaluations) and the paired tests are done. Next: the post-hoc analyses (SPLIT_PLAN §10). Plan, decisions and observations: [`docs/SPLIT_PLAN.md`](SPLIT_PLAN.md).

Numbers below come from `outputs/clean/cleaning_summary.json` (cleaning kernel version 3, `configs/harmonization.yaml` version 3, sha256 `bd6a63ee…53437a`). v3 only adds `meta_*` columns (`meta_source_file` for scenario A, `meta_flow_start_ms` for scenario B). With those columns dropped, every v3 file is byte-identical to the v2 baseline, so all counts below are unchanged from v2.

---

## 0. Paper framing and claims (recorded 2026-10-27)

The claims are the author's wording. Each is followed by the committed evidence and, where the numbers call for it, a precision note. Sources: `outputs/grid_w1/`, `outputs/grid_w2/`, `outputs/adapt/`, `outputs/stats/` (tests per SPLIT_PLAN §8.1 and §10.5, Holm-corrected).

1. **In-domain scores are high and uninformative across architectures.**
   - With CE, in-domain macro-F1 for T1 / B1c / B2c ranges from 0.828 to 0.999. The three models are within 0.01 of each other in 3 of 7 configs, and nf_unsw is 0.999 for every model.
   - Friedman on macro-F1, T1/B1c/B2c in-domain: Holm p = 0.56. No per-config T1-vs-B1c/B2c t-test survives Holm.
   - *Precision note:* on cic2018 the transformer is ahead by 0.020–0.031 (0.953 vs 0.922 / 0.933), but that difference is not significant after Holm.
2. **Cross-dataset transfer collapses** (family tasks at or below chance; several binary PR-AUC values below prevalence).
   - Scenario B family tasks: all 8 cross-domain cells (T1, T2, B1, B2) and all 6 cells of T1/B1c/B2c are at or below chance (≤ 0.19 vs 0.20).
   - Binary PR-AUC is below the attack prevalence in 4/6 directions for B1c, 2/6 for B2c, and 4/6 for each of T3 and T4. For T1 it is 0/6.
   - *Precision note:* Scenario A cross-domain family macro-F1 is mostly **above** chance: 0.15–0.30 vs 0.167. T1 is 0.235 / 0.243, and B1c / B2c are 0.162–0.192. So "at or below chance" is exact for Scenario B families only; for Scenario A, "near chance" is accurate.
3. **Three label-free adaptation methods (MMD, CORAL, target-statistics standardization) give no reliable gain and often cause negative transfer** (Friedman p = 0.006 for T1–T4 on cross-domain PR-AUC).
   - T3 and T4 beat T1 on PR-AUC in 0/6 binary directions. Wilcoxon raw p = 0.031, Holm p = 0.31.
   - On macro-F1, T3 is better in 3/10 and T4 in 4/10 directions; neither Wilcoxon is significant.
   - Per-direction t-tests that survive Holm all favour T1: T3 on nf_cic2018→unsw and →ton, and T4 on ton→nf_cic2018 family.
   - Target-statistics standardization: no Wilcoxon is significant. Of the 15 per-direction results that survive Holm, 13 favour the source standardization. Under target standardization, T1's PR-AUC falls below prevalence in 5/6 directions.
   - *Precision note:* p = 0.006 is the **Holm-adjusted** Friedman p (raw 0.002), with mean ranks T1 1.33, T2 1.67, T3 3.33, T4 3.67. The test includes T2 (LA, a loss variant), not only adaptation methods.
4. **The transformer matches baselines with ~8x fewer parameters than CNN-LSTM, with the best mean rank on balanced accuracy only.**
   - Parameters: 21.3k vs 166.1k (7.8×). FLOPs per flow 3.0M vs 10.9M (3.6×). Size 92 vs 657 KiB. GPU inference memory 881 vs 6,118 MB.
   - Not faster in latency: the CNN-LSTM is faster with AMP and on one CPU thread. Not lighter than the MLP (SPLIT_PLAN §9).
   - Friedman T1/B1c/B2c on balanced accuracy is significant in-domain (Holm p = 0.018; ranks 1.14 / 2.86 / 2.00) and cross-domain (Holm p = 0.018; ranks 1.20 / 2.40 / 2.40).
   - *Precision note:* T1 also has the best mean rank on macro-F1 (in-domain 1.71, cross-domain 1.40) and on cross-domain PR-AUC (1.33), but those Friedman tests are **not significant** (Holm p = 0.56 / 0.20 / 0.23). Exact wording: "significant only on balanced accuracy".
5. **Dataset quality findings from cleaning:** §3 (cleaning decisions, duplicates and label conflicts), §5 (known invalid classes) and the cleaning report (`outputs/clean/cleaning_report.txt`).

**Not yet in the evidence:** the tree baselines B3 (Random Forest) and B4 (XGBoost) from SPLIT_PLAN §5/§7 have not been run.

---

## 1. Data sources (Kaggle)

| Kaggle dataset | Contents | Format |
|---|---|---|
| `dhoogla/cicids2017` | CIC-IDS2017, cleaned by dhoogla (metadata columns removed), 8 day files | parquet |
| `dhoogla/csecicids2018` | CSE-CIC-IDS2018, cleaned and de-duplicated by dhoogla, 10 day files | parquet |
| `gltaczeynalzade/nf-v3-nids` (private) | UQ NetFlow v3: NF-UNSW-NB15-v3, NF-ToN-IoT-v3, NF-CSE-CIC-IDS2018-v3 (BagIt folders) | CSV |

The EDA (`outputs/eda/eda_report.txt`) confirmed each NetFlow v3 file's identity from its contents: attack classes, IP prefixes and row counts. All three identifications were high-confidence and agreed with the filenames.

Two schemas:
- **Scenario A** (dhoogla CIC-IDS2017 + CSE-CIC-IDS2018): identical 78 column names in the same order across all 18 files. The dhoogla files store dtypes per file, so everything is cast to one type.
- **Scenario B** (three NetFlow v3 datasets): identical 55 columns.

The two families share no features apart from Protocol, so they are separate feature spaces.

## 2. Cleaned datasets

Each file has the features (Float32), `label` (Int8, 0 = benign / 1 = attack), `attack` (original class name, String) and `family` (String). Scenario A has **61 features**, scenario B **46**.

| Dataset | File | Raw rows | Final rows | Kept | Benign | Attack | sha256 v3 (prefix) |
|---|---|---:|---:|---:|---:|---:|---|
| CIC-IDS2017 (dhoogla) | `cic2017.parquet` | 2,313,810 | 2,193,762 | 94.81% | 1,859,679 | 334,083 (15.23%) | `cac805fd2780` |
| CSE-CIC-IDS2018 (dhoogla) | `cic2018.parquet` | 6,659,532 | 5,954,446 | 89.41% | 4,743,647 | 1,210,799 (20.33%) | `f3250866dacd` |
| NF-UNSW-NB15-v3 | `nf_unsw.parquet` | 2,365,424 | 1,060,547 | 44.84% | 966,017 | 94,530 (8.91%) | `597733c5c63f` |
| NF-ToN-IoT-v3 | `nf_ton.parquet` | 27,520,260 | 4,045,767 | 14.70% | 938,842 | 3,106,925 (76.79%) | `7848f31b6cd7` |
| NF-CSE-CIC-IDS2018-v3 | `nf_cic2018.parquet` | 20,115,529 | 8,785,080 | 43.67% | 8,018,534 | 766,546 (8.73%) | `0be9e5d3a379` |

The full SHA-256 values are in `cleaning_summary.json`. Training kernels must check them before using the data. Each file's SHA-256 without its `meta_*` columns (= the v2 file) is also recorded there (`sha256_without_meta`).

### Class distributions (final)

**cic2017**

| Family | Rows | % | Classes (final rows) |
|---|---:|---:|---|
| Benign | 1,859,679 | 84.77 | Benign 1,859,679 |
| DoS | 193,407 | 8.82 | DoS Hulk 172,530, DoS GoldenEye 10,277, DoS slowloris 5,372, DoS Slowhttptest 5,228 |
| DDoS | 127,992 | 5.83 | DDoS 127,992 |
| BruteForce | 9,144 | 0.42 | FTP-Patator 5,927, SSH-Patator 3,217 |
| Web | 2,143 | 0.10 | Web Attack - Brute Force 1,470, Web Attack - XSS 652, Web Attack - Sql Injection 21 |
| Botnet | 1,397 | 0.06 | Bot 1,397 |

**cic2018**

| Family | Rows | % | Classes (final rows) |
|---|---:|---:|---|
| Benign | 4,743,647 | 79.67 | Benign 4,743,647 |
| DDoS | 775,602 | 13.03 | DDoS attacks-LOIC-HTTP 575,012, DDOS attack-HOIC 198,860, DDOS attack-LOIC-UDP 1,730 |
| DoS | 196,251 | 3.30 | DoS attacks-Hulk 145,199, DoS attacks-GoldenEye 41,392, DoS attacks-Slowloris 9,660 |
| Botnet | 144,058 | 2.42 | Bot 144,058 |
| BruteForce | 94,048 | 1.58 | SSH-Bruteforce 94,048 |
| Web | 840 | 0.01 | Brute Force -Web 545, Brute Force -XSS 218, SQL Injection 77 |

**nf_unsw** (family = Benign/Other only; see §4)

| Family | Rows | % | Classes (final rows) |
|---|---:|---:|---|
| Benign | 966,017 | 91.09 | Benign 966,017 |
| Other | 94,530 | 8.91 | Exploits 39,661, Fuzzers 26,234, Reconnaissance 11,610, Generic 5,324, DoS 5,229, Backdoor 3,470, Shellcode 1,638, Analysis 1,226, Worms 138 |

**nf_ton**

| Family | Rows | % | Classes (final rows) |
|---|---:|---:|---|
| Web | 1,871,737 | 46.26 | xss 1,537,877, injection 333,860 |
| Benign | 938,842 | 23.21 | Benign 938,842 |
| BruteForce | 689,559 | 17.04 | password 689,559 |
| DDoS | 448,407 | 11.08 | ddos 448,407 |
| Other | 63,199 | 1.56 | scanning 35,897, Backdoor 19,955, mitm 4,664, ransomware 2,683 |
| DoS | 34,023 | 0.84 | dos 34,023 |

**nf_cic2018**

| Family | Rows | % | Classes (final rows) |
|---|---:|---:|---|
| Benign | 8,018,534 | 91.27 | Benign 8,018,534 |
| DDoS | 511,609 | 5.82 | DDoS_attacks-LOIC-HTTP 265,826, DDOS_attack-HOIC 244,060, DDOS_attack-LOIC-UDP 1,723 |
| DoS | 130,991 | 1.49 | DoS_attacks-Hulk 100,071, DoS_attacks-GoldenEye 27,410, DoS_attacks-Slowloris 3,510 |
| BruteForce | 93,980 | 1.07 | SSH-Bruteforce 93,980 |
| Other | 29,287 | 0.33 | Infilteration 26,483, Bot 2,804 |
| Web | 679 | 0.01 | Brute_Force_-Web 588, SQL_Injection 91 |

**Points that matter for the experiments:**
- **NF-ToN-IoT-v3 flips from mostly benign to mostly attack:** 61% benign in the raw data, 23% benign / 77% attack after cleaning. 85% of its rows were duplicates.
- **Web is tiny on the CIC-IDS2018 side:** 840 rows (cic2018) and 679 rows (nf_cic2018).
- **BruteForce is SSH-only on the CIC-IDS2018 side.**
- **The rarest classes kept:** Web Attack - Sql Injection (21), SQL_Injection (91), Worms (138).

## 3. Cleaning decisions

All rules live in `configs/harmonization.yaml`. The kernel embeds that file verbatim and writes a copy, with its SHA-256, to its output. Steps run per dataset, in the order below. Every step is counted overall and per class, and the run stops if the counts don't add up: for every class, raw = invalid + dropped class + negative + duplicates + conflicts + final.

### Both scenarios

| Decision | Reason |
|---|---|
| Cast all features to Float32 with one schema | The dhoogla parquet files store each column with a per-file integer/float width. Float32 is the model input type. |
| Normalize −0.0 to 0.0 | So that equal values always compare (and hash) as equal. |
| Remove exact duplicates on (Float32 features + original class name) | Duplicates inflate scores and leak between train and test. Duplicates are checked on the Float32 values, which is what the model sees. |
| Remove **all** rows of conflicting-label groups (identical features, more than one original class) | No classifier can separate them, and they add label noise. The original class (not family or binary label) is used, so every surviving row is unambiguous for any target derived from it. |
| Compare rows with two independent 64-bit hashes (128 bits) | Memory-safe on 27.5M rows; the chance of two different rows colliding is negligible. |

Conflicting-label rows, before vs after deduplication (both numbers are needed to state the effect correctly):

| Dataset | Rows in conflict groups before dedup | Rows removed after dedup |
|---|---:|---:|
| cic2017 | 448 (0.02%) | 406 (0.02%) |
| cic2018 | 2,440 (0.04%) | 1,088 (0.02%) |
| nf_unsw | 31,469 (1.33%) | 2,510 (0.24%) |
| nf_ton | 16,712,972 (60.73%) | 92,522 (2.24%) |
| nf_cic2018 | 4,867,355 (24.80%) | 41,311 (0.47%) |

### Scenario A (cic2017, cic2018)

| Decision | Reason |
|---|---|
| Replace U+FFFD with `-` in class names (`Web Attack � XSS` → `Web Attack - XSS`) | Encoding damage in the source: the original en dash was lost. |
| Drop PortScan (1,956), Heartbleed (11), Infiltration (36), Infilteration (118,483) rows | Not part of the shared family set. Infiltration in CSE-CIC-IDS2018 is known to be mislabeled: in the EDA, almost all of 2018's conflicting labels came from the two Infiltration days. |
| Drop 10 constant columns: Fwd/Bwd Avg Bytes/Bulk, Fwd/Bwd Avg Packets/Bulk, Fwd/Bwd Avg Bulk Rate, Bwd PSH Flags, Bwd URG Flags, Fwd URG Flags, CWE Flag Count | The first 8 are constant in all 18 files. Fwd URG Flags and CWE Flag Count are constant in 15 of 18 files. |
| Drop Subflow Fwd/Bwd Packets and Avg Fwd/Bwd Segment Size | Identical to Total Fwd Packets / Total Backward Packets / Fwd Packet Length Mean / Bwd Packet Length Mean on all 8,973,342 rows. |
| Drop Subflow Fwd Bytes and Subflow Bwd Bytes (**documented exception**) | Equal to Fwd/Bwd Packets Length Total on all but **1** and **199** of 8,973,342 rows (largest differences 29,662 and 494,519). The config records these counts, and the report warns if a run sees different ones. |
| Drop rows with a negative value in: Flow Duration, Flow Bytes/s, Flow Packets/s, all 14 Flow/Fwd/Bwd IAT columns, Fwd/Bwd Header Length, Fwd Seg Size Min | Counter overflow and clock artefacts. In total 2,838 rows (cic2017) and 15 (cic2018); per-file and per-rule counts are in the report. |
| Keep Init Fwd/Bwd Win Bytes = −1 | Valid "not observed" sentinel. |

Result: 77 features − 10 constant − 6 redundant = **61 features**.

### Scenario B (nf_unsw, nf_ton, nf_cic2018)

| Decision | Reason |
|---|---|
| Read the CSV with explicit types (features Float64) | No type guessing. The EDA showed guessed types differing between the three files. |
| Drop FLOW_START/END_MILLISECONDS, IPV4_SRC/DST_ADDR, L4_SRC/DST_PORT, DNS_QUERY_ID | Flow identifiers and shortcut features that don't carry over between networks. |
| SRC_TO_DST_SECOND_BYTES / DST_TO_SRC_SECOND_BYTES: inf, NaN, null → 0 | Only NF-UNSW-NB15-v3 has them: 122,493 rows (inf 59,068 + null 63,425 in SRC_TO_DST; inf 122,493 in DST_TO_SRC). |
| Keep the binary `Label` | Label and Attack agree on every row of all three datasets. |

Result: 53 features − 7 dropped = **46 features**.

## 4. Label families

**Scenario A** (multi-class over families; `label` = family ≠ Benign):

| Family | Classes |
|---|---|
| Benign | Benign |
| DoS | DoS Hulk, DoS GoldenEye, DoS slowloris, DoS Slowhttptest; DoS attacks-Hulk, DoS attacks-GoldenEye, DoS attacks-Slowloris, DoS attacks-SlowHTTPTest* |
| DDoS | DDoS; DDoS attacks-LOIC-HTTP, DDOS attack-HOIC, DDOS attack-LOIC-UDP |
| BruteForce | FTP-Patator, SSH-Patator; FTP-BruteForce*, SSH-Bruteforce |
| Web | Web Attack - Brute Force / XSS / Sql Injection; Brute Force -Web, Brute Force -XSS, SQL Injection |
| Botnet | Bot |

**Scenario B, ToN-IoT ↔ CSE-CIC-IDS2018 family sub-task** (map `ton_cic2018`):

| Family | Classes |
|---|---|
| Benign | Benign |
| DoS | dos; DoS_attacks-* |
| DDoS | ddos; DDOS_attack-*, DDoS_attacks-* |
| BruteForce | password; FTP-BruteForce*, SSH-Bruteforce |
| Web | xss, injection; Brute_Force_-Web, Brute_Force_-XSS*, SQL_Injection |
| Other | everything else (scanning, Backdoor, mitm, ransomware; Bot, Infilteration). Kept in the files, excluded from the family sub-task only. |

**NF-UNSW-NB15-v3** (map `unsw`): Benign, or Other for every attack. The family sub-task is ToN ↔ CIC2018 only, and UNSW's "DoS" is a different kind of attack from CIC's DoS/DDoS floods.

\* known invalid class (§5): mapped in the config, but no rows remain.

## 5. Known invalid classes

| Dataset | Class | Rows removed |
|---|---|---:|
| cic2018 | FTP-BruteForce | 53 |
| cic2018 | DoS attacks-SlowHTTPTest | 55 |
| nf_cic2018 | FTP-BruteForce | 386,720 |
| nf_cic2018 | DoS_attacks-SlowHTTPTest | 105,550 |
| nf_cic2018 | Brute_Force_-XSS | 480 |

**Reason (as in the config):** failed or degenerate attack traffic. After cleaning, all rows of each class collapse to a single feature vector that is also labelled with another class. In cleaning run v1, every row of these classes was removed by the conflicting-label rule. They are now excluded explicitly, right after loading, as their own step in the row accounting. Consequence: **the BruteForce family is SSH-only on the CSE-CIC-IDS2018 side.**

## 6. Kaggle kernels and workflow

Code is written locally. Each kernel is pushed with the Kaggle API, runs as a committed version (internet off; CPU, or GPU T4×2 for training and inference), and its outputs are downloaded back. Paired tests run locally (`python -m nidsx.stats`, output in `outputs/stats/`).

| Kernel | Purpose | Latest version | Local output |
|---|---|---|---|
| `gltaczeynalzade/nids-xdomain-eda` | EDA of every input file | v2 | `outputs/eda/` (v1 in `outputs/eda_v1/`, not committed) |
| `gltaczeynalzade/nids-xdomain-clean` | cleaning + harmonization, writes the 5 parquet files (+ `meta_*` columns) | v3 | `outputs/clean/` (report + summary only; v1 in `outputs/clean_v1/`, not committed) |
| `gltaczeynalzade/nids-xdomain-splits` | row-aligned split assignments (CPU) | v1 | `outputs/splits/` |
| `gltaczeynalzade/nids-xdomain-pilot` | speed / convergence / efficiency pilot (GPU T4×2) | v1 | `outputs/pilot/` |
| `gltaczeynalzade/nids-xdomain-grid-w1` | H1, H2, T1, T2, B1, B2 (GPU T4×2; models and predictions stay on Kaggle) | v1 | `outputs/grid_w1/` |
| `gltaczeynalzade/nids-xdomain-grid-w2` | B1c, B2c, T3, T4, loss rule (GPU T4×2) | v1 | `outputs/grid_w2/` |
| `gltaczeynalzade/nids-xdomain-adapt` | target-statistics standardization, inference only (GPU) | v1 | `outputs/adapt/` |

- `make eda` / `make clean`: push, check the status every 60–90 s until the run completes or errors, then `kaggle kernels output` into `outputs/<kernel>/`. The cleaning kernel downloads only `cleaning_report.txt` and `cleaning_summary.json` (`--file-pattern`); the parquet files stay on Kaggle.
- `make clean-build`: `scripts/build_kernel.py` embeds `configs/harmonization.yaml` into `kaggle/clean/build/clean.py`, which is the copy that gets pushed.
- `make eda-smoke` / `make clean-smoke`: run the kernel locally on small synthetic files with the real schemas before every push.
- Later training kernels attach the cleaned data with `"kernel_sources": ["gltaczeynalzade/nids-xdomain-clean"]` and check the SHA-256 values above. Kaggle always attaches the latest version of a kernel, so this check is what guarantees the data is the baseline.
- Credentials: `~/.kaggle/kaggle.json` (chmod 600). The Kaggle CLI and polars are in the venv `~/.venvs/nids-transformer-xdomain` (`make setup`).
- Location: `~/Projects/nids-transformer-xdomain`. The project was moved out of `~/Documents` on 2026-10-26: iCloud "Optimize Mac Storage" had offloaded files there (including git objects), which made reads hang.

## 7. Next steps

1. **Post-hoc analyses (SPLIT_PLAN §10):** the plan is to be agreed before anything runs.
2. **Tree baselines B3/B4:** still planned in SPLIT_PLAN; not run.
3. **Paper write-up** along §0.
