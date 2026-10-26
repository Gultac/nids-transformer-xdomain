# The venv lives outside the repository. Keep the project out of iCloud-synced folders (~/Documents,
# ~/Desktop): "Optimize Mac Storage" offloads files there and imports then hang while they download.
VENV ?= $(HOME)/.venvs/nids-transformer-xdomain
PY ?= $(VENV)/bin/python
KAGGLE ?= $(VENV)/bin/kaggle

.PHONY: setup eda-smoke eda eda-status eda-pull

setup:
	python3 -m venv $(VENV)
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt

# Run the EDA kernel locally on small synthetic files shaped like the real datasets.
eda-smoke:
	rm -rf .smoke
	$(PY) scripts/make_fake_eda_input.py .smoke/input
	EDA_INPUT=.smoke/input EDA_OUT=.smoke/out EDA_TMP=.smoke/tmp $(PY) kaggle/eda/eda.py
	@echo "--> .smoke/out/eda_report.txt"

# Push, wait for the run, download into outputs/eda/.
eda:
	KAGGLE=$(KAGGLE) scripts/kaggle_run.sh kaggle/eda outputs/eda

eda-status:
	$(KAGGLE) kernels status gltaczeynalzade/nids-xdomain-eda

eda-pull:
	SKIP_PUSH=1 KAGGLE=$(KAGGLE) scripts/kaggle_run.sh kaggle/eda outputs/eda

# ---- cleaning + harmonisation kernel (rules: configs/harmonization.yaml)
.PHONY: clean-build clean-smoke clean clean-status clean-pull
CLEAN_FILES ?= cleaning_(report\.txt|summary\.json)$$

clean-build:
	$(PY) scripts/build_kernel.py kaggle/clean configs/harmonization.yaml

# Run the built kernel (config embedded, as on Kaggle) on synthetic files with the real schemas.
clean-smoke: clean-build
	rm -rf .smoke/clean
	$(PY) scripts/make_fake_clean_input.py .smoke/clean/input
	CLEAN_INPUT=.smoke/clean/input CLEAN_OUT=.smoke/clean/out CLEAN_TMP=.smoke/clean/tmp $(PY) kaggle/clean/build/clean.py
	@echo "--> .smoke/clean/out/cleaning_report.txt"

# Push, wait for the run, download only the report and summary into outputs/clean/ (parquet stays on Kaggle).
clean: clean-build
	FILE_PATTERN='$(CLEAN_FILES)' KAGGLE=$(KAGGLE) scripts/kaggle_run.sh kaggle/clean/build outputs/clean

clean-status:
	$(KAGGLE) kernels status gltaczeynalzade/nids-xdomain-clean

clean-pull:
	SKIP_PUSH=1 FILE_PATTERN='$(CLEAN_FILES)' KAGGLE=$(KAGGLE) scripts/kaggle_run.sh kaggle/clean/build outputs/clean

# ---- split + subsampling kernel (rules: configs/splits.yaml)
.PHONY: splits-build splits-smoke splits
SPLITS_FILES ?= split_(report\.txt|summary\.json)$$

splits-build:
	$(PY) scripts/build_kernel.py kaggle/splits configs/splits.yaml

# Label-only inputs with the exact cleaned per-class counts; results must match docs/SPLIT_PLAN.md.
splits-smoke: splits-build
	rm -rf .smoke/splits
	$(PY) scripts/make_fake_split_input.py outputs/clean/cleaning_summary.json .smoke/splits/input
	SPLITS_INPUT=.smoke/splits/input SPLITS_OUT=.smoke/splits/out SPLITS_SKIP_SHA=1 $(PY) kaggle/splits/build/splits.py

# Push, wait, download the report and summary into outputs/splits/ (split files stay on Kaggle).
splits: splits-build
	FILE_PATTERN='$(SPLITS_FILES)' KAGGLE=$(KAGGLE) scripts/kaggle_run.sh kaggle/splits/build outputs/splits

# ---- pilot (GPU T4 x2): speed, convergence and efficiency measurements (configs/train.yaml, package src/nidsx)
.PHONY: pilot-build pilot-smoke pilot
PILOT_FILES ?= (pilot_report\.txt|pilot_summary\.json)$$

pilot-build:
	$(PY) scripts/build_kernel.py kaggle/pilot configs/train.yaml src/nidsx

# CPU run of the built kernel on the cleaning/split smoke outputs (tiny epochs), after clean-smoke.
pilot-smoke: pilot-build
	rm -rf .smoke/pilot && mkdir -p .smoke/pilot/input/clean .smoke/pilot/input/splits
	cp .smoke/clean/out/*.parquet .smoke/pilot/input/clean/
	SPLITS_INPUT=.smoke/pilot/input/clean SPLITS_OUT=.smoke/pilot/input/splits SPLITS_SKIP_SHA=1 $(PY) kaggle/splits/build/splits.py
	NIDSX_INPUT=$(CURDIR)/.smoke/pilot/input NIDSX_SKIP_SHA=1 NIDSX_SMOKE=1 PILOT_OUT=$(CURDIR)/.smoke/pilot/out $(PY) kaggle/pilot/build/pilot.py

pilot: pilot-build
	FILE_PATTERN='$(PILOT_FILES)' KAGGLE=$(KAGGLE) scripts/kaggle_run.sh kaggle/pilot/build outputs/pilot

# ---- week-1 grid (GPU T4 x2): H1, H2 tuning, then T1, T2, B1, B2 (configs/train.yaml `grid`)
.PHONY: grid-build grid-smoke grid
GRID_FILES ?= (grid_report\.txt|grid_summary\.json|selection\.json|efficiency\.json)$$

grid-build:
	$(PY) scripts/build_kernel.py kaggle/grid_w1 configs/train.yaml src/nidsx

# CPU run of the built kernel on the pilot smoke inputs (600 rows per part, 2 epochs), then a second run that
# must skip every completed run (resume check). Needs pilot-smoke first.
grid-smoke: grid-build
	rm -rf .smoke/grid
	NIDSX_INPUT=$(CURDIR)/.smoke/pilot/input NIDSX_SKIP_SHA=1 NIDSX_SMOKE=1 NIDSX_SMOKE_ROWS=600 GRID_OUT=$(CURDIR)/.smoke/grid $(PY) kaggle/grid_w1/build/grid.py
	NIDSX_INPUT=$(CURDIR)/.smoke/pilot/input NIDSX_SKIP_SHA=1 NIDSX_SMOKE=1 NIDSX_SMOKE_ROWS=600 GRID_OUT=$(CURDIR)/.smoke/grid $(PY) kaggle/grid_w1/build/grid.py 2>&1 | grep -E "runs to do|already complete"

grid: grid-build
	FILE_PATTERN='$(GRID_FILES)' KAGGLE=$(KAGGLE) scripts/kaggle_run.sh kaggle/grid_w1/build outputs/grid_w1
