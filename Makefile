.DEFAULT_GOAL := help

PYTHON ?= python
DVC ?= dvc
DOCKER_COMPOSE ?= docker compose
SERVING_ENV_FILE ?= .env
MONITOR_REFERENCE ?=
MONITOR_CURRENT ?=
MONITOR_OUTPUT ?= reports/monitoring

.PHONY: help install-dev lint format typecheck test check acquire eda prepare data train preflight validate report evidence serve monitor integration clean-checkout all

help:
	@echo "CreditGuard reproducibility commands"
	@echo "  install-dev  Install the documented Python 3.11 development environment"
	@echo "  check        Run Ruff, mypy and the full test suite with 80% src coverage"
	@echo "  data         Acquire UCI data, generate EDA and prepare split/sidecar evidence"
	@echo "  train        Train the three configured candidates and capture provenance"
	@echo "  preflight    Run the existing read-only, preflight-only validator"
	@echo "  validate    Run core, conceptual-challenge and candidate/fairness local validation stages"
	@echo "  report      Build the verified Markdown/PDF assessment and cross-layer evidence manifest"
	@echo "  serve        Build and run the Docker Compose serving service"
	@echo "  monitor      Run monitoring on explicit governed reference/current batches"
	@echo "  evidence    Verify and index source, split, training, validation and report provenance"
	@echo "  integration Run the networked data-to-assessment integration test"
	@echo "  clean-checkout Install dependencies and reproduce the complete pipeline from a clean checkout"
	@echo "  all          Run every stage; exits non-zero when validation or reporting is blocked"

install-dev:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements-dev.txt
	@if [ -f requirements-validation.txt ]; then $(PYTHON) -m pip install -r requirements-validation.txt; fi
	@if [ -f requirements-reporting.txt ]; then $(PYTHON) -m pip install -r requirements-reporting.txt; fi
	$(PYTHON) -m pip install -e .
	$(PYTHON) -m pip check

lint:
	ruff check .

format:
	ruff format .

typecheck:
	mypy --follow-imports=skip scripts/run_training_with_provenance.py scripts/run_validation_pipeline.py scripts/build_validation_report.py scripts/build_evidence_manifest.py tests/integration/test_clean_clone_pipeline.py tests/unit/test_training_config.py

test:
	$(PYTHON) -m pytest -q --cov=src --cov-report=term-missing --cov-report=xml --cov-fail-under=80

check:
	$(MAKE) lint
	$(MAKE) typecheck
	$(MAKE) test

acquire:
	$(DVC) repro acquire

eda:
	$(DVC) repro eda

prepare:
	$(DVC) repro prepare

data:
	$(DVC) repro acquire eda prepare

train:
	$(DVC) repro train

preflight:
	@PYTHONPATH=src $(PYTHON) scripts/run_validation.py

validate:
	$(PYTHON) scripts/run_validation_pipeline.py check
	$(DVC) repro validate-core validate-challenge validate-fairness

report:
	$(PYTHON) scripts/run_validation_pipeline.py report-check
	$(DVC) repro report evidence

evidence:
	$(DVC) repro evidence

serve:
	@test -f "$(SERVING_ENV_FILE)" || { echo "Create $(SERVING_ENV_FILE) from .env.example and configure the serving model/API settings."; exit 2; }
	SERVING_ENV_FILE="$(SERVING_ENV_FILE)" $(DOCKER_COMPOSE) --env-file "$(SERVING_ENV_FILE)" up --build

monitor:
	@test -n "$(MONITOR_REFERENCE)" || { echo "Set MONITOR_REFERENCE to a governed reference CSV/Parquet file."; exit 2; }
	@test -n "$(MONITOR_CURRENT)" || { echo "Set MONITOR_CURRENT to a governed current CSV/Parquet file."; exit 2; }
	PYTHONPATH=src $(PYTHON) src/monitoring/run_monitor.py --reference "$(MONITOR_REFERENCE)" --current "$(MONITOR_CURRENT)" --output-dir "$(MONITOR_OUTPUT)"

integration:
	CREDITGUARD_RUN_FULL_PIPELINE=1 $(PYTHON) -m pytest -s -q tests/integration/test_clean_clone_pipeline.py -m integration

clean-checkout:
	$(MAKE) install-dev
	$(MAKE) integration

all:
	$(MAKE) check
	$(MAKE) data
	$(MAKE) train
	$(MAKE) preflight
	@set +e; \
	$(MAKE) validate; validation_status=$$?; \
	$(MAKE) report; report_status=$$?; \
	if [ "$$validation_status" -ne 0 ] || [ "$$report_status" -ne 0 ]; then \
		echo "BLOCKED: the end-to-end lifecycle did not complete independent validation and governance reporting."; \
		exit 2; \
	fi
