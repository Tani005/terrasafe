# One entry point per step of the pipeline. `make help` lists them.
# Needs make and a POSIX shell (on Windows: Git Bash or WSL); every target is one or two plain python commands.
PY   ?= python3
# The dataset folder: $TERRASAFE_DATA if it is set, as for the scripts themselves, else ./ai4mars_data.
DATA ?= $(or $(TERRASAFE_DATA),ai4mars_data)
# Date stamped into the PDF (2026-12-04). It is fixed so that building the report twice gives the same bytes
# and the tracked PDF changes in git only when its content does.
REPORT_EPOCH ?= 1796342400

GROUPS   = histogram moments gradient lbp glcm
# The three cheapest feature groups (timings: results/compute/classical.json).
FAST     = histogram moments glcm
VARIANTS = --data $(DATA) --protocol cv --out results/ablations --n-boot 300
COMPACT  = --set n_estimators=100 --set max_depth=12 --set min_samples_leaf=50

.PHONY: help test data dataset verify audit classical cv forward variants sensitivity benchmark cnn cnn-sensitivity \
        hyperparameters test-set figures report all

help:
	@echo "make test         run the test suite (no dataset needed)"
	@echo "make data         download the Curiosity Navcam slice of AI4Mars (5.6 GB) into $(DATA)/"
	@echo "make dataset      rebuild artifacts/patch_dataset from the label masks (about 25 s)"
	@echo "make verify       check the saved patch dataset against the README counts and a rebuild"
	@echo "make audit        measure split boundaries, hazard per window and test-label variants"
	@echo "make classical    logistic regression and random forest: fit on train, score on validation"
	@echo "make cv           the same models under blocked cross-validation over the 40 time windows"
	@echo "make forward      fit on the earliest windows, score the latest"
	@echo "make variants     feature-group ablations, fast features, tier-level labels, per-image cap, compact forest"
	@echo "make sensitivity  repeat the cross-validation with the 10% / 20% / 30% hazard rule"
	@echo "make benchmark    time features and prediction on one thread (run on an idle machine)"
	@echo "make cnn          the CNN on pixels: validation split, cross-validation, forward check, a second seed, comparisons, timing"
	@echo "make cnn-sensitivity  the CNN under the 10% / 20% / 30% hazard rule (15 trainings)"
	@echo "make hyperparameters  one setting of each model changed at a time, under the same cross-validation (13 variants)"
	@echo "make test-set     the one evaluation on the expert test sets; refuses to run twice"
	@echo "make figures      build every figure whose inputs exist into report/figures/"
	@echo "make report       regenerate the report's numbers and tables and compile report/main.pdf (needs tectonic)"
	@echo "make all          everything from dataset to report, in order (about an hour on 10 cores)"

test:
	$(PY) -m pytest tests -q

data:
	$(PY) scripts/fetch_msl_ncam.py --dest $(DATA)

dataset:
	$(PY) scripts/build_patch_dataset.py --data $(DATA)

verify:
	$(PY) scripts/verify_patch_dataset.py --data $(DATA) --rebuild

audit:
	$(PY) scripts/audit_dataset.py --data $(DATA)

classical:
	$(PY) scripts/train_classical.py --data $(DATA) --protocol split

cv:
	$(PY) scripts/train_classical.py --data $(DATA) --protocol cv

forward:
	$(PY) scripts/train_classical.py --data $(DATA) --protocol forward

# Needs `make cv` first: the paired comparisons read its stored predictions.
variants:
	@for g in $(GROUPS); do \
	  rest=$$(echo $(GROUPS) | tr ' ' '\n' | grep -v "^$$g$$" | tr '\n' ' '); \
	  $(PY) scripts/train_classical.py $(VARIANTS) --models logreg --feature-groups $$g --tag only-$$g || exit 1; \
	  $(PY) scripts/train_classical.py $(VARIANTS) --models logreg --feature-groups $$rest --tag no-$$g || exit 1; \
	done
	$(PY) scripts/train_classical.py $(VARIANTS) --models logreg --feature-groups $(FAST) --tag fast
	$(PY) scripts/train_classical.py $(VARIANTS) --models logreg --level tier --tag tier
	$(PY) scripts/train_classical.py $(VARIANTS) --models logreg --cap-per-image 20 --tag cap20
	$(PY) scripts/train_classical.py $(VARIANTS) --models rf $(COMPACT) --tag compact
	@for pair in "rf rf-compact" "logreg rf-compact" "logreg logreg-fast" "logreg logreg-no-gradient" \
	            "logreg logreg-no-lbp" "logreg logreg-tier" "logreg logreg-cap20"; do \
	  $(PY) scripts/compare_models.py $$pair --out results/ablations || exit 1; \
	done

sensitivity:
	$(PY) scripts/run_sensitivity.py --data $(DATA) --protocol cv

benchmark:
	$(PY) scripts/benchmark_classical.py --data $(DATA)

# The CNN needs PyTorch (pip install torch) and about 10 GB of disk for the pixel file it trains from.
# On a laptop GPU one training takes about ten minutes; `make cnn` runs eight, `make cnn-sensitivity` fifteen.
# Needs `make cv` first: the comparisons read the classical models' stored predictions.
cnn:
	$(PY) scripts/train_cnn.py --data $(DATA) --protocol split
	$(PY) scripts/train_cnn.py --data $(DATA) --protocol cv
	$(PY) scripts/train_cnn.py --data $(DATA) --protocol forward
	$(PY) scripts/train_cnn.py --data $(DATA) --protocol split --seed 1 --tag seed1 --out results/ablations
	$(PY) scripts/compare_models.py rf cnn --out results/cnn
	$(PY) scripts/compare_models.py logreg cnn --out results/cnn
	$(PY) scripts/score_windows.py logreg rf cnn
	$(PY) scripts/benchmark_cnn.py --data $(DATA)

cnn-sensitivity:
	$(PY) scripts/run_cnn_sensitivity.py --data $(DATA)

# One setting of each model changed at a time: 11 classical variants (about an hour) and 2 of the CNN (10 trainings).
# Needs `make cv` and `make cnn` first: every variant is compared with its reference model's stored predictions.
# A variant whose result exists is skipped, so an interrupted run can be started again.
hyperparameters:
	$(PY) scripts/run_hyperparameters.py --data $(DATA)

# The expert test sets are looked at once, when everything else is final. Not part of `make all`,
# and the script refuses to run a second time.
test-set:
	$(PY) scripts/evaluate_test.py --data $(DATA)

figures:
	$(PY) scripts/make_figures.py --data $(DATA)

report:
	$(PY) scripts/make_report_inputs.py
	cd report && SOURCE_DATE_EPOCH=$(REPORT_EPOCH) tectonic main.tex

all: dataset audit classical cv forward variants sensitivity benchmark figures report
