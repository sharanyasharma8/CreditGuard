.DEFAULT_GOAL := help

PYTHON ?= python
DVC ?= dvc
DOCKER_COMPOSE ?= docker compose
SERVING_ENV_FILE ?= .env
MONITOR_REFERENCE ?=
MONITOR_CURRENT ?=
MONITOR_OUTPUT ?= reports/monitoring
REPORT_EVIDENCE ?= reports/validation_evidence_bundle.zip
REPORT_OUTPUT ?= .

.PHONY: help install-dev lint format typecheck test check acquire eda prepare data train preflight validate report serve monitor integration all

help:
	@echo "CreditGuard reproducibility commands"
	@echo "  install-dev  Install the documented Python 3.11 development environment"
	@echo "  check        Run Ruff, mypy and the full test suite with 80% src coverage"
	@echo "  data         Acquire UCI data, generate EDA and prepare split/sidecar evidence"
	@echo "  train        Train the three configured candidates and capture provenance"
	@echo "  preflight    Run the existing read-only, preflight-only validator"
	@echo "  validate    Run independent validation from local pipeline outputs when integrated"
	@echo "  report      Build the governance report from a verified evidence bundle"
	@echo "  serve        Build and run the Docker Compose serving service"
	@echo "  monitor      Run monitoring on explicit governed reference/current batches"
	@echo "  integration Run the opt-in clean-checkout end-to-end integration test"
	@echo "  all          Run every stage; exits non-zero when validation or reporting is blocked"

install-dev:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements-dev.txt
	$(PYTHON) -m pip install -e .
	$(PYTHON) -m pip check

lint:
	ruff check .

format:
	ruff format .

typecheck:
	mypy --follow-imports=skip scripts/run_training_with_provenance.py tests/integration/test_build_contracts.py tests/integration/test_clean_clone_pipeline.py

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
	$(DVC) repro eda prepare

train:
	$(DVC) repro train

preflight:
	@PYTHONPATH=src $(PYTHON) scripts/run_validation.py

validate:
	@echo "BLOCKED: no stable local-input independent-validation CLI is integrated."
	@echo "The existing preflight command checks inputs only; it is not independent model validation."
	@exit 2

report:
	@test -f scripts/build_validation_report.py || { echo "BLOCKED: the verified report-builder interface is not present in this checkout."; exit 2; }
	@test -f "$(REPORT_EVIDENCE)" || { echo "BLOCKED: manifest-verified report evidence bundle not found at $(REPORT_EVIDENCE)."; exit 2; }
	$(PYTHON) scripts/build_validation_report.py --evidence-root "$(REPORT_EVIDENCE)" --output-root "$(REPORT_OUTPUT)"

serve:
	@test -f "$(SERVING_ENV_FILE)" || { echo "Create $(SERVING_ENV_FILE) from .env.example and configure the serving model/API settings."; exit 2; }
	SERVING_ENV_FILE="$(SERVING_ENV_FILE)" $(DOCKER_COMPOSE) --env-file "$(SERVING_ENV_FILE)" up --build

monitor:
	@test -n "$(MONITOR_REFERENCE)" || { echo "Set MONITOR_REFERENCE to a governed reference CSV/Parquet file."; exit 2; }
	@test -n "$(MONITOR_CURRENT)" || { echo "Set MONITOR_CURRENT to a governed current CSV/Parquet file."; exit 2; }
	PYTHONPATH=src $(PYTHON) src/monitoring/run_monitor.py --reference "$(MONITOR_REFERENCE)" --current "$(MONITOR_CURRENT)" --output-dir "$(MONITOR_OUTPUT)"

integration:
	CREDITGUARD_RUN_FULL_PIPELINE=1 $(PYTHON) -m pytest -q tests/integration/test_clean_clone_pipeline.py -m integration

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
