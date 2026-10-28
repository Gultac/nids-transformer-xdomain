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
	OUT_SUBDIR=grid FILE_PATTERN='$(GRID_FILES)' KAGGLE=$(KAGGLE) scripts/kaggle_run.sh kaggle/grid_w1/build outputs/grid_w1

# ---- week-2 grid (GPU T4 x2): B1c, B2c, T3, T4 (configs/train.yaml `grid.week2`); week-1 output attached
.PHONY: grid-w2-build grid-w2-smoke grid-w2
GRID_W2_FILES ?= (grid_report\.txt|grid_summary\.json|selection_w1\.json|loss_rule\.json)$$
W2_SMOKE_ENV = NIDSX_INPUT=$(CURDIR)/.smoke/w2_input NIDSX_SKIP_SHA=1 NIDSX_SMOKE=1 NIDSX_SMOKE_ROWS=600 GRID_OUT=$(CURDIR)/.smoke/grid_w2

grid-w2-build:
	$(PY) scripts/build_kernel.py kaggle/grid_w2 configs/train.yaml src/nidsx

# CPU run on the pilot smoke inputs plus the week-1 smoke output (as the attached week-1 kernel), then a resume
# check. Needs grid-smoke first. Week-1 runs must not be copied into the week-2 output.
grid-w2-smoke: grid-w2-build
	rm -rf .smoke/w2_input .smoke/grid_w2 && mkdir -p .smoke/w2_input/nids-xdomain-grid-w1
	cp -R .smoke/pilot/input/. .smoke/w2_input/
	cp -R .smoke/grid .smoke/w2_input/nids-xdomain-grid-w1/grid
	$(W2_SMOKE_ENV) $(PY) kaggle/grid_w2/build/grid.py
	$(W2_SMOKE_ENV) $(PY) kaggle/grid_w2/build/grid.py 2>&1 | grep -E "runs to do|already complete"
	@echo "week-2 run folders: $$(ls .smoke/grid_w2/runs | wc -l) (blocks: $$(ls .smoke/grid_w2/runs | cut -d_ -f1 | sort | uniq -c | tr -s ' ' | tr '\n' ' '))"

grid-w2: grid-w2-build
	OUT_SUBDIR=grid FILE_PATTERN='$(GRID_W2_FILES)' KAGGLE=$(KAGGLE) scripts/kaggle_run.sh kaggle/grid_w2/build outputs/grid_w2

# ---- T5 = transformer + CE + DANN (SPLIT_PLAN section 10.8, GPU T4 x2); week-1 output attached for the selection
.PHONY: grid-dann-build grid-dann-smoke grid-dann
GRID_DANN_FILES ?= (grid_report\.txt|grid_summary\.json|selection_w1\.json)$$
DANN_SMOKE_ENV = NIDSX_INPUT=$(CURDIR)/.smoke/w2_input NIDSX_SKIP_SHA=1 NIDSX_SMOKE=1 NIDSX_SMOKE_ROWS=600 GRID_OUT=$(CURDIR)/.smoke/grid_dann

grid-dann-build:
	$(PY) scripts/build_kernel.py kaggle/grid_dann configs/train.yaml src/nidsx

# CPU run on the week-2 smoke inputs (pilot inputs + week-1 smoke output), then a resume check. Needs grid-w2-smoke.
grid-dann-smoke: grid-dann-build
	rm -rf .smoke/grid_dann
	$(DANN_SMOKE_ENV) $(PY) kaggle/grid_dann/build/grid.py
	$(DANN_SMOKE_ENV) $(PY) kaggle/grid_dann/build/grid.py 2>&1 | grep -E "runs to do|already complete"
	@echo "DANN run folders: $$(ls .smoke/grid_dann/runs | wc -l) (blocks: $$(ls .smoke/grid_dann/runs | cut -d_ -f1 | sort | uniq -c | tr -s ' ' | tr '\n' ' '))"

grid-dann: grid-dann-build
	OUT_SUBDIR=grid FILE_PATTERN='$(GRID_DANN_FILES)' KAGGLE=$(KAGGLE) scripts/kaggle_run.sh kaggle/grid_dann/build outputs/grid_dann

# ---- Section 11 robustness experiments. E1: BBSE on the saved models (nn: GPU, trees: CPU); E2: lambda sensitivity
.PHONY: bbse-build bbse-nn-smoke bbse-trees-smoke bbse-nn bbse-trees e2-build e2-smoke e2 robust
BBSE_NN_FILES ?= bbse_nn_summary\.json$$
BBSE_TREES_FILES ?= bbse_trees_summary\.json$$
E2_FILES ?= (grid_report\.txt|grid_summary\.json|selection_w1\.json)$$
E2_SMOKE_ENV = NIDSX_INPUT=$(CURDIR)/.smoke/w2_input NIDSX_SKIP_SHA=1 NIDSX_SMOKE=1 NIDSX_SMOKE_ROWS=600 GRID_OUT=$(CURDIR)/.smoke/e2

bbse-build:
	$(PY) scripts/build_kernel.py kaggle/bbse_nn configs/train.yaml src/nidsx
	$(PY) scripts/build_kernel.py kaggle/bbse_trees configs/train.yaml src/nidsx

# Needs grid-smoke and grid-w2-smoke (saved smoke models), then a resume check (must skip every model).
bbse-nn-smoke: bbse-build
	rm -rf .smoke/bbse_nn_input .smoke/bbse_nn && mkdir -p .smoke/bbse_nn_input/nids-xdomain-grid-w1 .smoke/bbse_nn_input/nids-xdomain-grid-w2
	cp -R .smoke/pilot/input/. .smoke/bbse_nn_input/
	cp -R .smoke/grid .smoke/bbse_nn_input/nids-xdomain-grid-w1/grid
	cp -R .smoke/grid_w2 .smoke/bbse_nn_input/nids-xdomain-grid-w2/grid
	NIDSX_INPUT=$(CURDIR)/.smoke/bbse_nn_input NIDSX_SKIP_SHA=1 NIDSX_SMOKE=1 NIDSX_SMOKE_ROWS=600 BBSE_OUT=$(CURDIR)/.smoke/bbse_nn $(PY) kaggle/bbse_nn/build/bbse.py
	NIDSX_INPUT=$(CURDIR)/.smoke/bbse_nn_input NIDSX_SKIP_SHA=1 NIDSX_SMOKE=1 NIDSX_SMOKE_ROWS=600 BBSE_OUT=$(CURDIR)/.smoke/bbse_nn $(PY) kaggle/bbse_nn/build/bbse.py 2>&1 | grep -E "bbse nn:"

# Needs trees-smoke (smoke tree runs with model.ubj), on the same pilot smoke inputs.
bbse-trees-smoke: bbse-build
	rm -rf .smoke/bbse_trees_input .smoke/bbse_trees && mkdir -p .smoke/bbse_trees_input
	cp -R .smoke/pilot/input/. .smoke/bbse_trees_input/
	for i in 1 2 3 4; do mkdir -p .smoke/bbse_trees_input/nids-xdomain-trees-$$i && cp -R .smoke/trees/s$$i .smoke/bbse_trees_input/nids-xdomain-trees-$$i/trees; done
	NIDSX_INPUT=$(CURDIR)/.smoke/bbse_trees_input NIDSX_SKIP_SHA=1 NIDSX_SMOKE=1 BBSE_OUT=$(CURDIR)/.smoke/bbse_trees $(PY) kaggle/bbse_trees/build/bbse.py

bbse-nn: bbse-build
	OUT_SUBDIR=bbse FILE_PATTERN='$(BBSE_NN_FILES)' KAGGLE=$(KAGGLE) scripts/kaggle_run.sh kaggle/bbse_nn/build outputs/bbse

bbse-trees: bbse-build
	OUT_SUBDIR=bbse FILE_PATTERN='$(BBSE_TREES_FILES)' KAGGLE=$(KAGGLE) scripts/kaggle_run.sh kaggle/bbse_trees/build outputs/bbse

e2-build:
	$(PY) scripts/build_kernel.py kaggle/e2 configs/train.yaml src/nidsx

# CPU run on the week-2 smoke inputs, then a resume check. Needs grid-w2-smoke.
e2-smoke: e2-build
	rm -rf .smoke/e2
	$(E2_SMOKE_ENV) $(PY) kaggle/e2/build/grid.py
	$(E2_SMOKE_ENV) $(PY) kaggle/e2/build/grid.py 2>&1 | grep -E "runs to do|already complete"
	@echo "E2 run folders: $$(ls .smoke/e2/runs | wc -l)"

e2: e2-build
	OUT_SUBDIR=grid FILE_PATTERN='$(E2_FILES)' KAGGLE=$(KAGGLE) scripts/kaggle_run.sh kaggle/e2/build outputs/e2

# Local: E1/E2 statistics, Tables 10/11, Fig 8 (needs outputs/bbse and outputs/e2)
robust:
	PYTHONPATH=src $(PY) -m nidsx.robust --out outputs

# ---- target-statistics standardization (SPLIT_PLAN section 10.5): inference only, both grid outputs attached
.PHONY: adapt-build adapt-smoke adapt
ADAPT_FILES ?= (adapt_report\.txt|adapt_summary\.json)$$

adapt-build:
	$(PY) scripts/build_kernel.py kaggle/adapt configs/train.yaml src/nidsx

# CPU run on the pilot smoke inputs plus the week-1 and week-2 smoke outputs. Needs grid-smoke and grid-w2-smoke.
adapt-smoke: adapt-build
	rm -rf .smoke/adapt_input .smoke/adapt && mkdir -p .smoke/adapt_input/nids-xdomain-grid-w1 .smoke/adapt_input/nids-xdomain-grid-w2
	cp -R .smoke/pilot/input/. .smoke/adapt_input/
	cp -R .smoke/grid .smoke/adapt_input/nids-xdomain-grid-w1/grid
	cp -R .smoke/grid_w2 .smoke/adapt_input/nids-xdomain-grid-w2/grid
	NIDSX_INPUT=$(CURDIR)/.smoke/adapt_input NIDSX_SKIP_SHA=1 NIDSX_SMOKE=1 NIDSX_SMOKE_ROWS=600 ADAPT_OUT=$(CURDIR)/.smoke/adapt $(PY) kaggle/adapt/build/adapt.py

adapt: adapt-build
	OUT_SUBDIR=adapt FILE_PATTERN='$(ADAPT_FILES)' KAGGLE=$(KAGGLE) scripts/kaggle_run.sh kaggle/adapt/build outputs/adapt

# ---- tree baselines B3/B4 + TreeSHAP (SPLIT_PLAN 10.6): 4 CPU kernels, one shard each
.PHONY: trees-build trees-smoke trees trees-report
TREES_FILES ?= (trees_report\.txt|trees_summary\.json)$$

trees-build:
	for i in 1 2 3 4; do $(PY) scripts/build_kernel.py kaggle/trees_$$i configs/train.yaml src/nidsx; done

# CPU run of all 4 shards on the full pilot smoke inputs (20 trees), a resume check, then the merged report.
trees-smoke: trees-build
	rm -rf .smoke/trees
	for i in 1 2 3 4; do NIDSX_INPUT=$(CURDIR)/.smoke/pilot/input NIDSX_SKIP_SHA=1 NIDSX_SMOKE=1 TREES_OUT=$(CURDIR)/.smoke/trees/s$$i $(PY) kaggle/trees_$$i/build/trees.py > .smoke/trees_s$$i.log 2>&1 || exit 1; done
	NIDSX_INPUT=$(CURDIR)/.smoke/pilot/input NIDSX_SKIP_SHA=1 NIDSX_SMOKE=1 TREES_OUT=$(CURDIR)/.smoke/trees/s1 $(PY) kaggle/trees_1/build/trees.py 2>&1 | grep "already complete"
	NIDSX_SMOKE=1 NIDSX_CONFIG=configs/train.yaml PYTHONPATH=src $(PY) -m nidsx.trees report --summaries .smoke/trees/s*/trees_summary.json --out .smoke/trees/merged > /dev/null

# Push all 4 shards (they run in parallel on Kaggle), then wait for each and download into outputs/trees/s<i>.
trees: trees-build
	for i in 1 2 3 4; do $(KAGGLE) kernels push -p kaggle/trees_$$i/build || exit 1; done
	for i in 1 2 3 4; do SKIP_PUSH=1 OUT_SUBDIR=trees FILE_PATTERN='$(TREES_FILES)' KAGGLE=$(KAGGLE) scripts/kaggle_run.sh kaggle/trees_$$i/build outputs/trees/s$$i; done

trees-report:
	NIDSX_CONFIG=configs/train.yaml PYTHONPATH=src $(PY) -m nidsx.trees report --summaries outputs/trees/s*/trees_summary.json --out outputs/trees

# ---- P1 feature shift (CPU) and P2/P3 attribution + near-duplicates (GPU), SPLIT_PLAN 10.6
.PHONY: shift-build shift-smoke shift posthoc-build posthoc-smoke posthoc
SHIFT_FILES ?= (shift_report\.txt|shift_summary\.json)$$
POSTHOC_FILES ?= (posthoc_report\.txt|attrib_summary\.json|attrib_comparison\.json|neardup_summary\.json)$$

shift-build:
	$(PY) scripts/build_kernel.py kaggle/shift configs/train.yaml src/nidsx

shift-smoke: shift-build
	rm -rf .smoke/shift
	NIDSX_INPUT=$(CURDIR)/.smoke/pilot/input NIDSX_SKIP_SHA=1 NIDSX_SMOKE=1 SHIFT_OUT=$(CURDIR)/.smoke/shift $(PY) kaggle/shift/build/shift.py

shift: shift-build
	OUT_SUBDIR=shift FILE_PATTERN='$(SHIFT_FILES)' KAGGLE=$(KAGGLE) scripts/kaggle_run.sh kaggle/shift/build outputs/shift

posthoc-build:
	$(PY) scripts/build_kernel.py kaggle/posthoc configs/train.yaml src/nidsx

# CPU run on the pilot smoke inputs plus the week-1/week-2 smoke outputs (same input layout as adapt-smoke).
posthoc-smoke: posthoc-build
	rm -rf .smoke/posthoc
	NIDSX_INPUT=$(CURDIR)/.smoke/adapt_input NIDSX_SKIP_SHA=1 NIDSX_SMOKE=1 NIDSX_SMOKE_ROWS=600 POSTHOC_OUT=$(CURDIR)/.smoke/posthoc $(PY) kaggle/posthoc/build/posthoc.py

posthoc: posthoc-build
	OUT_SUBDIR=posthoc FILE_PATTERN='$(POSTHOC_FILES)' KAGGLE=$(KAGGLE) scripts/kaggle_run.sh kaggle/posthoc/build outputs/posthoc

# ---- Local analyses from committed outputs: tree test family (SPLIT_PLAN 8.2), paper tables and figures
.PHONY: stats-trees stats-dann paper
stats-trees:
	PYTHONPATH=src $(PY) -m nidsx.stats --summaries outputs/grid_w1/grid_summary.json outputs/grid_w2/grid_summary.json --trees outputs/trees/s1/trees_summary.json outputs/trees/s2/trees_summary.json outputs/trees/s3/trees_summary.json outputs/trees/s4/trees_summary.json --out outputs/stats

# SPLIT_PLAN 10.8: Friedman T1/T3/T4/T5 and T5 vs T1 (needs outputs/grid_dann/grid_summary.json)
stats-dann:
	PYTHONPATH=src $(PY) -m nidsx.stats --summaries outputs/grid_w1/grid_summary.json outputs/grid_w2/grid_summary.json --dann outputs/grid_dann/grid_summary.json --out outputs/stats

paper:
	PYTHONPATH=src $(PY) -m nidsx.paper --out outputs/paper
