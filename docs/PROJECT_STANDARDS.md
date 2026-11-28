# CreditGuard — Project Standards and Development Guide

Before modifying this repository, read this guide and inspect the current implementation, configuration and relevant project decisions.

## Objective

CreditGuard is an educational, reproducible credit-risk model development and independent assessment framework using the UCI Default of Credit Card Clients dataset (Taiwan, historical 2005). It develops Logistic Regression, Random Forest and XGBoost candidates; independently assesses performance, calibration, explainability, subgroup disparities, sensitivity and stability; documents findings and limitations; and provides a versioned FastAPI service with simulated monitoring.

This is not American Express data, an American Express model, a commercial credit decision system or a regulatory validation.

## Authoritative references

1. The CreditGuard Production Build Specification supplied by the project owner.
2. This repository's configuration and documentation.
3. Decisions in `docs/DECISIONS.md`.

If sources conflict, stop and explain the conflict. Do not silently replace a requirement with generic advice.

## Technology

Python 3.11; pandas, NumPy, SciPy, PyArrow; scikit-learn and XGBoost; statsmodels; SHAP; Fairlearn; Evidently and a separately tested PSI implementation; Pandera; MLflow; DVC; FastAPI and Pydantic v2; pytest, pytest-cov and Hypothesis; Ruff, mypy and pre-commit; Docker and GitHub Actions.

Do not invent exact dependency pins. Pin and lock dependencies after a clean Python 3.11 installation and successful checks.

## Architecture and independence

- `src/development` owns data preparation, feature pipelines, training and calibration.
- `src/validation` owns independent checks and must not import from `src/development`.
- Validation may read documented data and load serialized model artefacts through stable interfaces.
- `src/common` contains genuinely shared configuration, logging, constants and I/O. Do not move developer-specific transformations into common to bypass independence.
- `src/serving` loads a saved, versioned pipeline and validates requests.
- `src/monitoring` evaluates governed prediction batches and reference data, including explicitly simulated batches.
- Notebooks are thin exploration layers; reusable logic belongs in `src/`.
- Serving must use the same fitted pipeline used during training, not reimplement preprocessing.

## Data and modelling rules

- Use UCI Default of Credit Card Clients; cite Yeh and Lien (2009).
- Drop ID before predictive modelling.
- Preserve raw data unchanged; raw and processed generated data are not committed.
- Investigate missingness, duplicates, code values, invalid values, distributions and leakage.
- Source repayment naming includes PAY_0 and PAY_2 through PAY_6; any standardised mapping must be explicit.
- Do not silently reinterpret undocumented PAY codes.
- Investigate EDUCATION 0, 5, 6 and MARRIAGE 0.
- Preserve negative bill amounts unless a documented, tested decision says otherwise.
- Exclude SEX and MARRIAGE from model features but retain separately for subgroup analysis.
- Retain AGE and EDUCATION as features, with the specified ablation.
- No suitable observation timestamp exists for an out-of-time test; state this limitation.
- Default seed is 42, read from `params.yaml`.
- Use stratified 60/20/20 train/validation/test splits; persist indices and hashes.
- Fit preprocessing only on train. Never use test for tuning, calibration, threshold selection or champion selection.
- Tune on training-only cross-validation; use negative log loss as primary search score and report ROC-AUC.
- Fit calibration and select thresholds using validation only.
- Register champion-selection criteria before inspecting final test results.

## Engineering rules

- Inspect existing code before changing a file.
- Do not create duplicate modules, alternate versions or another repository.
- Do not rewrite unrelated files.
- Keep each change within its assigned scope and preserve existing functionality unless a demonstrated defect requires a change.
- No absolute local paths. Read parameters from YAML/configuration and secrets from environment variables.
- Every stochastic operation uses a configured seed.
- Add type hints, concise docstrings and appropriate error handling to public functions.
- Use logging in package code; avoid print in `src/`.
- Tests verify behaviour and edge cases.
- Never claim code ran, tests passed, CI passed, a deployment works or a PR was merged without evidence.
- Do not fabricate metrics, findings, screenshots, coverage or performance results.
- Keep secrets and `.env` files out of Git; never log raw personal identifiers.
- Generated metrics and report tables must come from code, not manually typed values.
- Prefer the simplest correct implementation. Avoid speculative features, unnecessary abstractions and dependencies.

## Project ownership and change control

CreditGuard is an individually maintained portfolio project. Keep its requirements, technical decisions, implementation status and handoffs consistent with the repository.

Before making a change:

1. Read this guide, `PROJECT_ARCHITECTURE.md`, `DEVELOPMENT_LOG.md` and the relevant code/configuration.
2. Identify the exact files affected and any files that must remain unchanged.
3. Confirm dependencies and expected interfaces before editing.
4. Work only within the requested scope.
5. Run targeted tests and record exact commands and outputs.
6. Update `DEVELOPMENT_LOG.md` and, when relevant, `DECISIONS.md`.
7. Provide a handoff listing changed files, tests, limitations and next steps.

Treat only committed, repository-visible changes as completed. Do not rely on uncommitted local work.

## Git workflow

Use small commits with conventional prefixes (feat, fix, test, docs, build). Use task branches when instructed. Review diffs. Never force-push or overwrite existing work. Do not merge or push without the project owner's approval when approval is requested.

## Regulatory discipline

Verify primary regulatory sources before citing them. Do not imply compliance or regulatory approval. Distinguish evidence, assumptions, limitations and recommendations.
