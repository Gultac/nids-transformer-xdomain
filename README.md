# Beyond In-Distribution Accuracy

A lightweight transformer framework for generalizable network intrusion detection under class imbalance.

Status: **cleaning baseline.** EDA and cleaning/harmonization are done; there is no model or training code yet. See [`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md).

## Datasets (Kaggle)

| Kaggle dataset | Contents | Format |
|---|---|---|
| `dhoogla/cicids2017` | CIC-IDS2017, cleaned (metadata columns removed), 8 day files | parquet |
| `dhoogla/csecicids2018` | CSE-CIC-IDS2018, cleaned, 10 day files | parquet |
| `gltaczeynalzade/nf-v3-nids` (private) | NF-UNSW-NB15-v3, NF-ToN-IoT-v3, NF-CSE-CIC-IDS2018-v3 (UQ), BagIt folders | CSV |

## Layout

```
configs/      dataset settings (datasets.yaml) and cleaning rules (harmonization.yaml)
docs/         project status and decisions (PROJECT_STATUS.md)
src/nidsx/    project package (empty for now)
kaggle/<k>/   one folder per Kaggle kernel: kernel-metadata.json + a self-contained script
scripts/      kaggle_run.sh (push, wait, download); make_fake_eda_input.py (smoke-test data)
outputs/<k>/  kernel outputs downloaded from Kaggle (not committed)
```

## Workflow

Code is written here, run on Kaggle as a committed version, and the outputs are downloaded back.

```bash
make setup        # venv in ~/.venvs/nids-transformer-xdomain; needs ~/.kaggle/kaggle.json (chmod 600)
make eda-smoke    # run the EDA kernel locally on synthetic files shaped like the real ones
make eda          # kaggle kernels push, check status every 60 s, kaggle kernels output -> outputs/eda/
make eda-status   # check status only
make eda-pull     # wait for the current run and download it, without pushing again
make clean-smoke  # cleaning kernel on synthetic data (builds kaggle/clean/build/ with the config embedded)
make clean        # build, push, wait, download cleaning_report.txt + cleaning_summary.json -> outputs/clean/
```

## EDA kernel (`kaggle/eda/eda.py`)

The kernel runs on CPU with internet off. It reads every csv/parquet file under `/kaggle/input`, and the
csv/parquet files inside zips. Files smaller than 256 KiB are documentation files: they are listed and
copied into the report, but not profiled. Reads use polars lazy scans. Each CSV is first streamed into a
temporary parquet file.

For each file it reports:
- size, rows, columns and dtypes;
- nulls, NaN and ±inf per column, constant columns and negative values;
- three duplicate counts, all hash-based:
  - exact duplicate rows;
  - duplicates on features only (labels and flow identifiers/timestamps excluded);
  - identical feature rows that carry different labels;
- every label column, with its full class distribution and a Label × Attack crosstab.

Per dataset, it repeats the duplicate counts across all files and gives the combined class
distribution. It also:
- groups files by schema and lists the columns of each group;
- shows the differences between groups, and a column-by-column alignment of the 2017 and 2018 CICFlowMeter schemas;
- identifies which NetFlow v3 dataset each file is, from its attack classes, IP prefixes and row count, and checks this against the filename.

Outputs: `eda_report.txt`, `eda_summary.json`, `label_distribution.csv`.
