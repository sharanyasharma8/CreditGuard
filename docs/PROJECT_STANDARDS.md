# CreditGuard — Project Standards and Development Guide

Before modifying this repository, inspect the current implementation, configuration and project decisions.

## Objective

CreditGuard is an educational, reproducible credit-risk model development and independent assessment framework using the UCI Default of Credit Card Clients dataset (Taiwan, historical 2005). The workstreams develop Logistic Regression, Random Forest and XGBoost candidates; independently assess performance, calibration, explainability, subgroup diagnostics, sensitivity and stability; document findings and limitations; and provide a versioned FastAPI prototype with simulated monitoring.

CreditGuard is not affiliated with American Express, does not use AmEx customer data, is not an AmEx model, and is not a production credit-decision system or regulatory validation.

## Authoritative references

1. Repository configuration and documentation.
2. Decisions in `docs/DECISIONS.md`.
3. Component contracts and evidence linked from `README.md`.

If sources conflict, record the conflict and evidence before changing the implementation. Do not silently replace a project requirement with generic advice.

## Runtime and dependencies

Python 3.11 is the target runtime. The intended stack includes pandas, NumPy, SciPy, PyArrow, scikit-learn, XGBoost, statsmodels, SHAP, Fairlearn, Evidently, Pandera, MLflow, DVC, FastAPI, Pydantic, pytest, Hypothesis, Ruff, mypy, Docker and GitHub Actions.

The dependency manifests describe requested dependencies; they are not themselves proof of a fully hermetic lock. CI records the resolved environment. Do not invent exact package versions or claim reproducibility beyond the recorded environment.

## Architecture and independence

- `src/development` owns data preparation, feature pipelines, model training and calibration.
- `src/validation` owns independent checks and must not import from `src/development`.
- Validation reads documented data sidecars and serialized artifacts through explicit interfaces.
- `src/common` contains genuinely shared configuration, logging, constants and I/O. Do not move developer-specific transformations into common to bypass independence.
- `src/serving` loads a saved, versioned pipeline, validates requests and exposes the API contract.
- `src/monitoring` evaluates separately governed reference/current feature-and-score batches, including explicitly simulated batches.
- Notebooks are exploration and presentation layers; reusable logic belongs in `src/`.
- Serving must use the same fitted feature pipeline used during training, not a second implementation of preprocessing.

## Data and modelling rules

- Use UCI Default of Credit Card Clients; cite Yeh and Lien (2009).
- Drop ID before predictive modelling.
- Preserve the raw dataset unchanged; raw and generated processed data are not committed.
- Investigate missingness, duplicates, code values, invalid values, distributions and leakage.
- Source repayment naming includes PAY_0 and PAY_2 through PAY_6; any standardised mapping must be explicit.
- Do not silently reinterpret undocumented PAY codes.
- Investigate EDUCATION 0, 5, 6 and MARRIAGE 0.
- Preserve negative bill amounts unless a documented, tested decision says otherwise.
- Exclude SEX and MARRIAGE from model features but retain them separately for descriptive subgroup assessment.
- Retain AGE and EDUCATION as features and record the specified ablation.
- The dataset has no suitable observation timestamp for a true out-of-time test; state this limitation.
- Default random seed is 42 and comes from configuration.
- Use stratified 60/20/20 train/validation/test splits and persist split indices and hashes.
- Fit preprocessing only on training data. Never use test outcomes for tuning, calibration, threshold selection or champion selection.
- Tune on training-only cross-validation; use negative log loss as the primary search score and report ROC-AUC.
- Fit calibration and select thresholds using validation only, subject to the signed authorization gate.
- Register champion-selection criteria and final-test acceptance thresholds before any authorized final-test evaluation.

## Engineering rules

- Inspect existing code before changing a file.
- Do not create duplicate modules, alternate versions or another repository.
- Keep changes within the requested scope and preserve existing behavior unless a demonstrated defect requires a change.
- Use configured paths and YAML/configuration; read secrets from the environment.
- Seed stochastic operations.
- Add type hints, concise docstrings and appropriate error handling to public functions.
- Use logging in package code; avoid `print` in `src/`.
- Tests verify behavior, boundary conditions and failure modes.
- Never claim code ran, tests passed, CI passed, a deployment works or a PR merged without evidence from the relevant commit.
- Do not fabricate metrics, findings, screenshots, coverage or performance results.
- Keep secrets and `.env` files out of Git; do not log raw personal identifiers.
- Generated metrics and report tables must come from code.
- Prefer the simplest correct implementation; avoid speculative features and dependencies.

## Project ownership and change control

CreditGuard is an individually maintained portfolio project. Keep requirements, technical decisions, implementation status and handoffs consistent with the repository.

Before a change:

1. Read this guide, `docs/PROJECT_ARCHITECTURE.md`, `docs/DEVELOPMENT_LOG.md` and relevant code/configuration.
2. Identify the exact files affected and the interfaces that must remain stable.
3. Confirm dependent components and their current revisions.
4. Run targeted checks and record exact commands and outputs.
5. Update the development log and, where appropriate, the decisions log.
6. Treat only committed, repository-visible changes as complete.

## Git workflow

Use focused commits with conventional prefixes (`feat`, `fix`, `test`, `docs`, `build`). Review diffs. Do not force-push, rewrite historical author metadata or merge without project-owner approval where approval is requested.

## Regulatory discipline

Verify primary sources before citing regulation. Do not imply legal compliance, regulatory approval or fitness for real credit decisions. Distinguish evidence, assumptions, limitations and unresolved decisions.
