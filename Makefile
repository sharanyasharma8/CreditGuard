.PHONY: help install-dev lint format typecheck test check data train validate report serve monitor all

PYTHON ?= python

help:
	@echo "CreditGuard development commands"
	@echo "install-dev, lint, format, typecheck, test, check"
	@echo "Pipeline targets are reserved until their implementations exist."

install-dev:
	$(PYTHON) -m pip install -r requirements-dev.txt

lint:
	ruff check .

format:
	ruff format .

typecheck:
	mypy src/

test:
	pytest

check: lint typecheck test

data train validate report serve monitor all:
	@echo "This CreditGuard stage is not implemented yet."
	@exit 2
