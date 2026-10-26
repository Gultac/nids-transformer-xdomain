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
