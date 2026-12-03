# Why Do Network Intrusion Detectors Fail on Unseen Networks?

Code and result files for:

> G. Zeynalzada, J. Zeynalov, P. Zeynalova. *Why Do Network Intrusion Detectors Fail on Unseen Networks? Evidence
> for Conditional Shift from a Leakage-Controlled Cross-Dataset Study.* Journal of Cybersecurity and Privacy (MDPI),
> manuscript jcp-4701944, **under review**.

## What the study does

Models are trained on one dataset and tested both in-domain and on other datasets. Duplicates and rows with
conflicting labels are removed before any split.

- **Scenario A** — CIC-IDS2017 ↔ CSE-CIC-IDS2018 (CICFlowMeter features, 6 attack families).
- **Scenario B** — NF-UNSW-NB15-v3, NF-ToN-IoT-v3, NF-CSE-CIC-IDS2018-v3 (NetFlow v3 features; binary and 5-family tasks).
- **Models** — feature-tokenised Transformer (~21k parameters), MLP, CNN-LSTM, Random Forest, XGBoost.
- **Adaptation** — MMD, CORAL, DANN, target-statistics standardisation, and post-hoc BBSE label-shift correction.
- **Seeds** — 5 per configuration.
- **Statistics** — the tests (paired t-tests / Wilcoxon / Friedman, Holm correction) were written into
  `docs/SPLIT_PLAN.md` (§8, §10.5–10.8, §11) before the corresponding results were computed.

## Repository structure

| Folder | Contents |
|---|---|
| `configs/` | `datasets.yaml` (inputs), `harmonization.yaml` (cleaning rules), `splits.yaml` (splits, caps), `train.yaml` (models, grids, seeds) |
| `src/nidsx/` | Python package: models, losses, training, evaluation, adaptation, BBSE, trees, post-hoc analyses, statistics, paper tables/figures |
| `kaggle/<stage>/` | One Kaggle kernel per stage: `kernel-metadata.json` + entry script |
| `scripts/` | `build_kernel.py` (embeds config and package into a kernel), `kaggle_run.sh` / `push_queue.sh` (push, wait, download), synthetic-data generators for smoke tests |
| `outputs/` | Committed result files (reports, JSON summaries) per stage; `outputs/paper/` holds the paper tables and figures |
| `docs/` | `SPLIT_PLAN.md` (protocol, pre-registered tests, decisions) and `PROJECT_STATUS.md` (results log) |

Main modules in `src/nidsx/`: `models.py`, `losses.py` (CE, logit-adjusted CE, MMD, CORAL, DANN), `train.py`,
`evaluate.py`, `grid.py`, `adapt.py` (target-statistics standardisation), `bbse.py`, `trees.py` (RF/XGBoost +
TreeSHAP), `shift.py` (KS feature shift), `posthoc.py` (attribution, near-duplicates), `stats.py`, `robust.py`
(E1/E2 statistics), `compare.py`, `linking.py`, `stability.py`, `efficiency.py`, `paper.py`.

## Paper tables and figures

All files are in `outputs/paper/` (tables as `.csv` + `.md`, figures as `.png` + `.pdf`) and are generated locally
from the committed result files (no data or models needed): `make paper` (`nidsx.paper`), except the BBSE table,
which comes from `make robust` (`nidsx.robust`). File names use the numbering of the analysis code; the table below
maps them to the manuscript.

**Main text**

| Manuscript | Content | File |
|---|---|---|
| Table 1 | Datasets after cleaning | `table1_datasets` |
| Table 2 | Label-family mapping | `table2_label_mapping` |
| Table 3a | In-domain and cross-domain macro-F1, all models | `table3a_main_macro_f1` |
| Table 3b | Per-task mean macro-F1 (binary vs multi-class) | no file; computed from `table3a_main_macro_f1` |
| Table 4 | Adaptation ablation (MMD, CORAL, DANN, target standardisation) | `table4_da_ablation` |
| Table 5 | BBSE label-shift correction | `table10_bbse` |
| Table 6 | Synthesis | no file (text) |
| Table 7 | Recommendations | no file (text) |
| Figure 1 | In- vs cross-domain macro-F1 | `fig1_in_vs_cross_macro_f1` |
| Figure 2 | T1 confusion matrices, CIC-IDS2017 → CSE-CIC-IDS2018 | `fig5_t1_confusion_cic2017_to_cic2018` |
| Figure 3 | PR-AUC vs attack prevalence | `fig3_pr_auc_vs_prevalence` |
| Figure 4 | Most shifted features (KS D) | `fig6_top_shifted_features` |
| Figure 5 | T1 feature importance, in- vs cross-domain | `fig7_t1_importance_in_vs_cross` |

**Supplementary Materials**

| Manuscript | Content | File |
|---|---|---|
| Table S1 | Complete statistical tests | `table6_statistical_tests` |
| Table S2 | Friedman tests across models | Friedman rows of `table6_statistical_tests`; full output in `outputs/stats/stats_report.txt`, `trees_stats_report.txt`, `friedman_t1_t3_t4.txt`, `friedman_t1_t3_t4_t5.txt` |
| Table S3 | Scenario A vs Kilic & Sengul | `table7_scenario_a_vs_kilic_sengul` (input from `nidsx.compare`) |
| Table S4 | Efficiency | `table5_efficiency` |
| Table S5 | PR-AUC (binary task) | `table3b_main_pr_auc` |
| Table S6 | Literature comparison | no file (text) |
| Figure S1 | T1 source × target macro-F1 heatmap | `fig2_t1_source_target_heatmap` |
| Figure S2 | Efficiency vs cross-domain performance | `fig4_efficiency_vs_cross_domain` |

Supporting results: `outputs/stats/` (all test results), `outputs/shift/`, `outputs/posthoc/`, `outputs/linking/`,
`outputs/tables/`.

## Data

The datasets are **not redistributed** here. Original sources:

- CIC-IDS2017 and CSE-CIC-IDS2018 — Canadian Institute for Cybersecurity, University of New Brunswick
  (<https://www.unb.ca/cic/datasets/ids-2017.html>, <https://www.unb.ca/cic/datasets/ids-2018.html>).
- NF-UNSW-NB15-v3, NF-ToN-IoT-v3, NF-CSE-CIC-IDS2018-v3 — University of Queensland
  (<https://staff.itee.uq.edu.au/marius/NIDS_datasets/>).

The kernels read them as Kaggle datasets (`configs/datasets.yaml`): the public mirrors `dhoogla/cicids2017` and
`dhoogla/csecicids2018` (parquet), and the NetFlow v3 CSVs uploaded by the authors as a private Kaggle dataset. To
rerun, upload the UQ files to your own Kaggle dataset and change `dataset_sources` in `kaggle/eda` and `kaggle/clean`.

## Reproducing the results

Experiments run as Kaggle kernels (GPU T4 ×2 for neural models; CPU for cleaning, splits, trees, KS shift). Each
kernel attaches the outputs of earlier kernels. Kernel IDs in `kernel-metadata.json` belong to the authors' account
and must be changed to your own.

```bash
make setup        # venv in ~/.venvs/nids-transformer-xdomain + requirements.txt; needs ~/.kaggle/kaggle.json
```

Stage order (each `make <stage>` builds the kernel, pushes it, waits and downloads reports to `outputs/<stage>/`):

1. `eda` → `clean` → `splits` — profiling, cleaning/harmonisation, leakage-controlled splits
2. `pilot` — speed and convergence check
3. `grid` (week 1: tuning, T1, T2, MLP, CNN-LSTM) → `grid-w2` (T3 MMD, T4 CORAL, baselines) → `grid-dann` (T5 DANN)
4. `trees` (Random Forest, XGBoost; 4 CPU shards) → `trees-report`
5. `adapt` (target-statistics standardisation), `shift` (KS feature shift), `posthoc` (attribution, near-duplicates)
6. `bbse-nn`, `bbse-trees` (BBSE label-shift correction)

`e2` (λ sensitivity for MMD/CORAL, `outputs/e2/`, 73 of 180 runs) is an exploratory follow-up not reported in the paper.

Local analyses on the committed outputs (no data needed):

```bash
make stats-trees stats-dann   # statistical tests -> outputs/stats/
make paper                    # all tables and figures except BBSE -> outputs/paper/
make robust                   # BBSE statistics and table10_bbse -> outputs/paper/, outputs/stats/
```

Most stages have a `<stage>-smoke` target that runs the built kernel on CPU with small synthetic inputs
(e.g. `make clean-smoke`, `make grid-smoke`).

## Use of generative AI

Parts of the code were written with the help of Claude (Anthropic) according to the authors' specifications; such
commits are marked as co-authored. All experiments were run and all results were checked by the authors.

## License

Released for research and review purposes. Please cite the paper if you use this code.
