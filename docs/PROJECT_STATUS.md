# Project status

**Paper (final framing, 2026-10-27):** *Beyond In-Distribution Accuracy: A Leakage-Controlled Cross-Dataset Evaluation of Lightweight Transformers and Unsupervised Domain Adaptation for Network Intrusion Detection* (target: Q1 journal). The working title until 2026-10-27 was *Beyond In-Distribution Accuracy: A Lightweight Transformer Framework for Generalizable Network Intrusion Detection Under Class Imbalance*. Claims and evidence are in §0.

**Goal:** a lightweight transformer for flow-based intrusion detection, evaluated on more than in-distribution accuracy. The questions are how well it generalizes across datasets (cross-domain) and how it handles severe class imbalance. Rows that are duplicated or carry conflicting labels inflate in-distribution scores, so they are removed before any experiment.

**Stage (2026-10-28):** all planned experiments and analyses are done:
- EDA, cleaning, splits and the pilot;
- the week-1 and week-2 grids: 310 final GPU runs and 84 tuning runs;
- T5 = transformer + CE + DANN: 50 GPU runs (SPLIT_PLAN §10.8, pre-registered before code; §0.3);
- target-statistics standardization: 150 evaluations;
- the tree baselines B3/B4: 70 CPU runs;
- the paired tests, the supplementary Friedman T1/T3/T4, the T1 vs B3/B4 family (SPLIT_PLAN §8.2) and the DANN families (§10.8);
- E1 (BBSE label-shift correction, SPLIT_PLAN §11): 175 models, done (§0.4); E2 (λ sensitivity, 180 runs): 73/180 after session 1;
- the post-hoc analyses: KS feature shift, attribution, near-duplicates, linking, and the attribution ranking-stability re-check (§0.1);
- all paper tables and figures in `outputs/paper/` (§0.2).

Next: paper write-up (§7). Plan, decisions and observations: [`docs/SPLIT_PLAN.md`](SPLIT_PLAN.md). Quota on 2026-10-29: GPU 18.49 h used of 30 before E2 (resets 2026-10-31).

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
3. **Four label-free adaptation methods (MMD, CORAL, DANN, target-statistics standardization) give no reliable gain over no adaptation; MMD, CORAL and target standardization often cause negative transfer, and DANN's effect is mixed across directions** (Friedman p = 0.006 for T1–T4 on cross-domain PR-AUC; DANN: §0.3). *Revised 2026-10-28 after T5; previously "Three label-free adaptation methods (MMD, CORAL, target-statistics standardization) give no reliable gain and often cause negative transfer".*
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

- **Claim 3, supplementary test (2026-10-27).** Friedman over **T1 / T3 / T4 only** (without T2), as its own 2-test Holm family:
  - cross-domain **PR-AUC**: Holm **p = 0.019**, mean ranks T1 1.00, T3 2.33, T4 2.67;
  - cross-domain macro-F1: Holm p = 0.41, ranks 1.70 / 2.00 / 2.30.
  - So claim 3 holds on PR-AUC without relying on T2 (`outputs/stats/friedman_t1_t3_t4.txt`).
  - **With DANN added** (§10.8 family A, T1/T3/T4/T5), the 4-way Friedman is **not significant**: PR-AUC p_Holm 0.14 (ranks T1 1.33, T5 2.67, T3 2.83, T4 3.17), macro-F1 p_Holm 0.54. T1 still has the best mean rank on both. The T1/T3/T4 result above is unchanged; the paper reports both.

## 0.1 Results added on 2026-10-28 (tree baselines and post-hoc analyses)

**Tree baselines B3 (Random Forest) / B4 (XGBoost)** (`outputs/trees/`; 4 CPU shards, 70 runs, none failed; SPLIT_PLAN §10.6):
- **Loss rule:** argmax for both (source-val macro-F1: RF 0.955 vs 0.896 with post-hoc LA; XGBoost 0.960 vs 0.930).
- **In-domain macro-F1:** the trees are within −0.05 to +0.03 of T1.
  - Trees higher: Scenario A (cic2017 0.950 vs T1 0.940; cic2018 B4 0.963 vs 0.953) and nf_cic2018 family (0.87 vs 0.85).
  - Trees lower: nf_ton binary and family (B3 0.795 / 0.852 vs T1 0.847 / 0.891).
- **Cross-domain macro-F1:** T1 has the highest mean of the five reported models (T1, B1c, B2c, B3, B4) in 5 of 10 directions, with 1 near-tie. B4 is highest on cic2018→cic2017 (0.271) and unsw→nf_cic2018 (0.466).
- **Cross-domain PR-AUC:** T1 is highest in 4 of 6 binary directions. Below the attack prevalence: B3 3/6, B4 5/6.
- The trees are not in the §8.1 families; they have their own pre-registered family (SPLIT_PLAN §8.2), results below.
- **Efficiency:** seed 0, first config of each input shape. Tree size depends strongly on the config: RF has 34k nodes on nf_unsw binary but 15.3M (1.5 GB) on nf_ton family. CPU latency for a 1k batch on 1 thread: RF 18–40 ms, XGBoost 7–54 ms.

**Scenario A table, cic2017→cic2018** (`outputs/tables/scenario_a_cic2017_to_cic2018.md`): accuracy and macro-F1 for every model, with the Kilic & Sengul (IEEE Access 2026) abstract values as reference rows and the protocol differences.
- **Cross-dataset accuracy** is 0.73–0.81 for every reported variant (RF with post-hoc LA: 0.51), against a **majority-class (always Benign) accuracy of 0.797**. High cross-dataset accuracy here means mostly predicting Benign.
- **Cross-dataset macro-F1** (reported variants): T1 0.235, T3 0.303, T4 0.274, MLP 0.191, CNN-LSTM 0.192, RF 0.176, XGBoost 0.174. Chance is 0.167. Kilic & Sengul report RF 0.127 and XGBoost 0.119.

**P1 feature shift** (`outputs/shift/`; KS D, source train vs target test, 100k rows per side):
- **Mean D:** Scenario A 0.19 / 0.22; Scenario B 0.34–0.56. Features with D > 0.5: 13–31 per Scenario B direction, 0 in Scenario A.
- **Most shifted features:** TTL (`MIN_TTL` / `MAX_TTL`, D 0.74–0.89) and retransmission counts (D 0.82–0.93) in Scenario B; `Fwd IAT Min` and `Fwd Packet Length Min` (D 0.32–0.46) in Scenario A.
- **After target-statistics standardization**, mean D **rises** in Scenario A (0.19 → 0.41, 0.22 → 0.42) and changes by −0.12 to +0.11 in Scenario B. This is consistent with that method not helping (claim 3).

**P2 attribution** (`outputs/posthoc/`; expected gradients for T1 / B1c / B2c, 105 models; TreeSHAP for B3 / B4):
- **Ranking agreement, in-domain vs cross-domain** (Spearman of seed-averaged importance, median over the 10 directions): T1 0.86, B1c 0.61, B2c 0.67, B3 0.92, B4 0.81. Top-10 overlap: 8/10 for T1, B3 and B4; 6/10 for B1c and B2c.
- **T1 attention rollout vs expected gradients:** Spearman median 0.82 (0.48–0.92).
- **Completeness error** at 200 samples (median relative error per model and test set): T1 0.27, B1c 0.12, B2c 0.25. Ranking stability is in SPLIT_PLAN §10.7 and below.
- **Ranking stability re-check** (SPLIT_PLAN §10.7, posthoc v3: seed 0, 51 model/test-set units, 2,000 vs 200 samples, 0.45 quota hours; `outputs/posthoc/stability_report.txt`):
  - Spearman between the 200- and 2,000-sample importances: median 0.997 (T1), 1.000 (B1c), 0.996 (B2c); minimum 0.990 over all units. Top-10 overlap is at least 9/10 everywhere.
  - Importance change (cross-domain minus in-domain): Spearman ≥ 0.963.
  - Completeness error falls from 0.27 / 0.11 / 0.25 to 0.085 / 0.035 / 0.081.
  - Seed-to-seed Spearman at 200 samples is lower (median 0.76 / 0.85 / 0.90, minimum 0.49). So **Monte-Carlo noise is negligible for the rankings**; the variation that matters comes from training seeds, which the seed-averaged importances already account for.

**P3 near-duplicates** (posthoc v1; exact nearest neighbour from test to the train sample; ε = 1st percentile of nearest-neighbour distances within train):
- **0 exact duplicates** between test and train in all 7 configs, which confirms the cleaning.
- **Near-duplicate rate** 0.37–1.06% of test rows. That is about what i.i.d. sampling gives when ε is the 1% quantile, so there is **no excess near-duplicate leakage**. The exception is cic2018 Web: 11 of 124 rows (8.9%).
- **Removing near-duplicates** changes in-domain macro-F1 by at most +0.006 (cic2018: T1 0.953 → 0.959) and by ≤ 0.002 elsewhere.

**Linking** (`outputs/linking/`; descriptive):
- **Feature D vs importance change, per direction:** median Spearman T1 0.24, B1c 0.03, B2c 0.10, B3 0.08, B4 0.13. 5 of 50 correlations survive Holm within their model, all positive (ρ 0.41–0.53).
- **Mean D vs macro-F1 drop across the 10 directions:** T1 ρ = +0.13, p = 0.73 (pre-registered); other models −0.32 to −0.03. More shift does not predict a bigger drop at n = 10.

**T1 vs B3/B4 tests** (SPLIT_PLAN §8.2, pre-registered in commit b7c0101 before running; `outputs/stats/trees_stats_report.txt`; Holm within this family only, §8.1 unchanged):
- **Friedman T1/B3/B4, cross-domain:** macro-F1 p_Holm **0.041** (mean ranks T1 1.30, B4 2.20, B3 2.50); PR-AUC p_Holm **0.031** (T1 1.17, B3 2.00, B4 2.83). In-domain: not significant (macro-F1 p 0.37; ranks B4 1.57, B3 2.14, T1 2.29).
- **Wilcoxon across cells** (macro-F1): cross-domain B3 − T1 −0.106 (1/10 cells B3 better, p 0.049, p_Holm 0.195); B4 − T1 −0.078 (2/10, p_Holm 0.32). Balanced accuracy, cross-domain B3: p_Holm 0.039. In-domain: no difference (mean diffs −0.008 / −0.001).
- **Per cell** (macro-F1, 34 t-tests): Holm-significant cross-domain cells all favour T1 (nf_cic2018→ton binary: B3 and B4; nf_cic2018 family→ton: B3 and B4). In-domain, Holm-significant cells go both ways: trees better on cic2017 (B3), cic2018 (B4), nf_unsw (B3, B4; +0.0005), nf_cic2018 binary (B4) and nf_cic2018 family (B3, B4); T1 better than B3 on nf_ton binary, nf_ton family and nf_cic2018 binary.
- **Descriptive, PR-AUC below the attack prevalence** (seed-mean, 6 binary cross-domain cells; runs out of 30): T1 0/6 (6/30 runs), T3 4/6 (21), T4 4/6 (21), B1c 4/6 (20), B2c 2/6 (11), B3 3/6 (15), B4 5/6 (26).

## 0.2 Paper tables and figures (2026-10-28)

`make paper` (`src/nidsx/paper.py`) rebuilds everything in `outputs/paper/` from committed result files only (grid, trees, adapt, stats, shift, posthoc, linking, cleaning, splits); no data or models are read.
- **Style:** Okabe-Ito colours plus a distinct marker per model (T1 blue circle, MLP orange square, CNN-LSTM vermillion triangle, RF green diamond, XGBoost purple inverted triangle); cividis for heatmaps; figures 300-dpi PNG + PDF, 7.2 in wide.
- **Tables (CSV + Markdown):** `table1_datasets`, `table2_label_mapping`, `table3a_main_macro_f1`, `table3b_main_pr_auc` (with chance, always-Benign and prevalence references), `table4_da_ablation` (T1/T2/T3/T4/T5 + target-std), `table5_efficiency`, `table6_statistical_tests` (all families: §8.1, supplementary Friedman, §10.5, §8.2, §10.8), `table7_scenario_a_vs_kilic_sengul` (with T5).
- **Figures:** `fig1_in_vs_cross_macro_f1` (mean 0.92–0.93 in-domain → 0.28–0.39 cross-domain for all five models), `fig2_t1_source_target_heatmap`, `fig3_pr_auc_vs_prevalence`, `fig4_efficiency_vs_cross_domain` (neural networks only; tree nodes/comparisons stay in Table 5), `fig5_t1_confusion_cic2017_to_cic2018` (in-domain and cross-domain side by side), `fig6_top_shifted_features`, `fig7_t1_importance_in_vs_cross` (coloured by KS D).

## 0.3 T5 = transformer + CE + DANN (2026-10-28)

SPLIT_PLAN §10.8, pre-registered in commit b894eea before any code. Kernel `nids-xdomain-grid-dann` v1: 50 runs, none failed, 2.32 session hours (estimate 3.3 central). Outputs: `outputs/grid_dann/`, `outputs/stats/dann_stats_report.txt`, `outputs/stats/friedman_t1_t3_t4_t5.txt`. It is a post-hoc addition to the paper, labelled as such.

- **Cross-domain, means over directions:** macro-F1 T5 0.337 vs T1 0.390 (T3 0.324, T4 0.326); PR-AUC T5 0.391 vs T1 0.389 (T3 0.313, T4 0.320).
- **Mixed per direction:** T5 has higher macro-F1 than T1 in 3/10 directions: unsw→nf_cic2018 (+0.203, 5/5 seeds), cic2017→cic2018 (+0.018), nf_cic2018→unsw (+0.006). It is much lower on nf_cic2018→ton binary (−0.330) and unsw→ton (−0.248). On PR-AUC it is higher in 2/6 (nf_cic2018→unsw 0.405 vs 0.241, 5/5 seeds; ton→unsw 0.213 vs 0.115).
- **T5 vs T1 tests (§10.8 family B, Holm within the family):** no cross-domain difference is significant on any metric (Wilcoxon macro-F1 p_Holm 0.26, PR-AUC 1.00, balanced accuracy 0.43; no per-cell t-test survives Holm).
- **In-domain cost, the only significant results:**
  - balanced accuracy Wilcoxon across the 10 source tests: −0.024, T5 better in 1/10, p_Holm 0.020;
  - nf_cic2018 family source test: macro-F1 −0.044 (p_Holm 0.002) and balanced accuracy −0.157 (p_Holm < 0.001);
  - PR-AUC on 3 binary source tests: −0.001 to −0.006 (p_Holm < 0.05).
- **PR-AUC below the attack prevalence** (binary cross-domain cells): T5 2/6 cells (14/30 runs), vs T1 0/6 (6/30), T3 4/6 (21/30) and T4 4/6 (21/30). The two cells are unsw→ton (0.730 vs 0.768) and unsw→nf_cic2018 (0.073 vs 0.089).
- **Domain-classifier diagnostics:** at the best epoch, the training-batch domain accuracy is 0.435–0.498 per direction (mean over seeds), i.e. the classifier cannot separate source from target embeddings. The GRL coefficient at the best epoch is 0.56–0.99. So adversarial alignment reaches its own objective, but this does not translate into reliable target gains.
- **Wording for the paper:** "DANN, like MMD and CORAL, gives no statistically reliable cross-domain gain over the non-adapted transformer. Its average PR-AUC equals T1's, but this hides large gains and losses in individual directions, and it costs in-domain balanced accuracy."

## 0.4 Robustness experiments E1 / E2 (SPLIT_PLAN §11, pre-registered in commit 8daeb3a before any code)

**E1: BBSE label-shift correction** (`outputs/bbse/`, `outputs/stats/e1_e2_stats_summary.json`, `outputs/paper/table10_bbse.md`).
- **Runs:** kernels `nids-xdomain-bbse-nn` v1 (105 NN models, 17 min, 0.29 quota h) and `nids-xdomain-bbse-trees` v1 (70 tree models; RF refit, XGBoost loaded; 2.0 CPU h).
- **Reproduction:** the recomputed test predictions match the saved ones in every case (macro-F1 / PR-AUC difference 0; XGBoost argmax agreement ≥ 0.99998 because of float16 ties). All 250 weight solutions used least squares (no ridge).
- **Decision rule:** argmax for families, the source-val threshold for binary.
- **Mean cross-domain macro-F1 over the 10 directions** (uncorrected → BBSE / oracle prior):

| Model | macro-F1 uncorr. | BBSE | oracle prior | Wilcoxon p / p_Holm | bal. acc. uncorr. | BBSE | oracle prior | Wilcoxon p / p_Holm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| T1 | 0.387 | 0.372 | 0.386 | 0.43 / 0.86 | 0.428 | 0.420 | 0.419 | 0.32 / 0.97 |
| B1c MLP | 0.317 | 0.292 | 0.342 | 0.85 / 0.86 | 0.357 | 0.352 | 0.362 | 0.43 / 0.97 |
| B2c CNN-LSTM | 0.329 | 0.315 | 0.341 | 0.19 / 0.77 | 0.384 | 0.375 | 0.380 | 0.16 / 0.80 |
| B3 RF | 0.278 | 0.270 | 0.330 | 0.010 / **0.049** (worse) | 0.377 | 0.373 | 0.391 | 0.16 / 0.80 |
| B4 XGBoost | 0.303 | 0.293 | 0.323 | 0.23 / 0.77 | 0.370 | 0.381 | 0.371 | 0.77 / 0.97 |

- **Result:** BBSE lowers mean macro-F1 for every model (−0.008 to −0.025). The only significant across-direction test is B3, which is worse (p_Holm 0.049).
- **Holm-significant per-cell results (macro-F1, 50 tests):** 3 better / 9 worse; none for T1 or B2c. For balanced accuracy, 4 better / 9 worse.
- **Oracle prior (diagnostic only):** for T1, even the *true* target prior gives 0.386 vs 0.387. For the other models it adds at most +0.05. Label shift explains little of the cross-domain gap.
- **Prior estimation is poor where the shift is large:** mean L1 error 1.49 (UNSW→NF-CIC18 binary), 1.48 (NF-CIC18→ToN family), 0.93 (NF-CIC18→ToN binary). The other directions are 0.11–0.67. 57/150 NN evaluations had a negative raw weight clipped to 0. That makes a class unpredictable, so PR-AUC can change, contrary to the "unchanged by construction" note, which holds only with both weights > 0.

**E2: λ sensitivity** (kernel `nids-xdomain-e2`, 180 runs): session 1 (v1, 2026-10-29 06:15–15:16 UTC, 9.0 h, 9.0 quota h) completed 73/180 runs (all MMD λ runs except UNSW→ToN / UNSW→NF-CIC18 binary, 1 CORAL run); 107 left, estimated 17.2 GPU h ≈ 8.6 h wall on 2 GPUs. Session 2 resumes after the 2026-10-31 quota reset (the kernel attaches its own previous output).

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
| `gltaczeynalzade/nids-xdomain-grid-dann` | T5 = transformer + CE + DANN, 50 runs (SPLIT_PLAN §10.8; GPU T4×2; week-1 output attached for the selection) | v1 | `outputs/grid_dann/` |
| `gltaczeynalzade/nids-xdomain-bbse-nn` / `-bbse-trees` | E1 BBSE (SPLIT_PLAN §11; GPU / CPU) | v1 / v1 | `outputs/bbse/` |
| `gltaczeynalzade/nids-xdomain-e2` | E2 λ sensitivity, 180 runs (GPU T4×2; resumable, attaches its own output) | v1 running | `outputs/e2/` |
| `gltaczeynalzade/nids-xdomain-adapt` | target-statistics standardization, inference only (GPU) | v1 | `outputs/adapt/` |
| `gltaczeynalzade/nids-xdomain-trees-1` … `-4` | B3 RF / B4 XGBoost + TreeSHAP, one shard each (CPU) | v1 | `outputs/trees/s1…s4/`, merged `outputs/trees/` (`make trees-report`) |
| `gltaczeynalzade/nids-xdomain-shift` | P1 KS feature shift (CPU) | v1 | `outputs/shift/` |
| `gltaczeynalzade/nids-xdomain-posthoc` | v1: P3 near-duplicates (P2 ran out of memory); v2: P2 attribution; v3: §10.7 ranking re-check (GPU T4×2) | v3 | `outputs/posthoc/` (v1 P3 in `outputs/posthoc/v1/`) |

- `make eda` / `make clean`: push, check the status every 60–90 s until the run completes or errors, then `kaggle kernels output` into `outputs/<kernel>/`. The cleaning kernel downloads only `cleaning_report.txt` and `cleaning_summary.json` (`--file-pattern`); the parquet files stay on Kaggle.
- `make clean-build`: `scripts/build_kernel.py` embeds `configs/harmonization.yaml` into `kaggle/clean/build/clean.py`, which is the copy that gets pushed.
- `make eda-smoke` / `make clean-smoke`: run the kernel locally on small synthetic files with the real schemas before every push.
- Later training kernels attach the cleaned data with `"kernel_sources": ["gltaczeynalzade/nids-xdomain-clean"]` and check the SHA-256 values above. Kaggle always attaches the latest version of a kernel, so this check is what guarantees the data is the baseline.
- Credentials: `~/.kaggle/kaggle.json` (chmod 600). The Kaggle CLI and polars are in the venv `~/.venvs/nids-transformer-xdomain` (`make setup`).
- **Pushing several kernels:** `scripts/push_queue.sh "<build dir>|<output dir>|<out subdir>|<file pattern>" ...` retries refused pushes, then waits for each kernel and downloads it. `scripts/kaggle_run.sh` uses `OUT_SUBDIR` to flatten `/kaggle/working/<subdir>/` into the output folder.
- **Download stalls:** `kaggle kernels output` sometimes hangs or times out on kernels with many output files (grid-w2, posthoc, trees). In that case, download each file into a fresh folder with `--file-pattern '<name>$'`, under a timeout (`perl -e 'alarm 600; exec @ARGV' ...`).
- **Local analysis modules** (no Kaggle):
  - `python -m nidsx.stats` (paired tests; `--adapt`; `--friedman-t1-t3-t4`; `--dann`, i.e. `make stats-dann`);
  - `nidsx.compare` (Scenario A table);
  - `nidsx.linking`;
  - `nidsx.stability` (§10.7);
  - `nidsx.trees report` (merge the tree shards).
  - All run with `PYTHONPATH=src`; `nidsx.trees report` also needs `NIDSX_CONFIG=configs/train.yaml`.
- **Smoke tests before every push:** `make grid-smoke grid-w2-smoke grid-dann-smoke adapt-smoke trees-smoke shift-smoke posthoc-smoke`. The CPU tree code does not import torch, because on macOS torch and XGBoost load conflicting OpenMP runtimes.
- Location: `~/Projects/nids-transformer-xdomain`. The project was moved out of `~/Documents` on 2026-10-26: iCloud "Optimize Mac Storage" had offloaded files there (including git objects), which made reads hang.

## 7. Next steps

1. **Paper write-up** along §0 and §0.1, using the wording precision notes in §0 and the tables/figures in `outputs/paper/` (§0.2).
2. **Housekeeping:** `rmdir ~/Documents/nids-transformer-xdomain` (an empty folder left by the move). Before using `~/Projects/nids-cnn-lstm`, run `make setup` there.
