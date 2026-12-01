# CreditGuard — Project Standards and Development Guide

## Project objective

CreditGuard is an individually maintained educational project for credit-default model development and independent assessment using the historical UCI Default of Credit Card Clients dataset (Taiwan, 2005). It includes Logistic Regression, Random Forest and XGBoost workstreams, independent diagnostics, gated calibration and serving prototypes, and simulated monitoring.

CreditGuard is an independently maintained educational project using public historical data. It does not use private customer records or represent an institution-specific model or lending policy. It is not a production credit-decision system or formal regulatory validation.

## Runtime and dependencies

Python 3.11 is the target runtime. Dependency manifests are direct dependency specifications, not a fully hash-locked environment. CI should install the documented manifest, run `python -m pip check`, and retain the resolved package set and Python/platform metadata.

## Architecture boundaries

- `src/common` contains shared configuration, schemas, logging and I/O only.
- `src/development` owns preparation, model features, fitting and calibration.
- `src/validation` independently assesses documented sidecars and serialized artifacts; it must not import `src/development`.
- `src/serving` owns request validation, integrity-checked loading and prediction routes.
- `src/monitoring` consumes the separate governed reference/current feature-and-score batch contract. It must not infer model inputs from metadata-only API logs.
- Serving uses the fitted preprocessing pipeline serialized with the model; it does not duplicate training transformations.
- Notebooks remain thin exploration/presentation layers; reusable functions belong in `src/`.

Component code on separate branches is not the same as an integrated release. Describe the exact branch/commit and test run when referring to behavior.

## Data and modelling rules

- Attribute the dataset to Yeh and Lien (2009), UCI Machine Learning Repository, dataset 350.
- Preserve the downloaded raw source. Do not commit raw or generated processed data.
- Remove ID from predictive features. Keep SEX and MARRIAGE outside the model matrix but aligned for descriptive subgroup checks.
- Keep the canonical 21-feature order and make the PAY_0 to PAY_1 mapping explicit.
- Do not silently reinterpret repayment/category codes. Document EDUCATION recoding and preserve negative bill values unless a reviewed decision says otherwise.
- Split 60/20/20 with the configured seed and keep duplicate-feature groups within one partition.
- Fit preprocessors on training data only. Do not use test outcomes for model fitting, search, calibration, candidate selection or performance evaluation.
- Training CV and validation diagnostics are not final-test metrics. No final-test evaluation occurs without the registered criteria and owner authorization.
- The dataset has no suitable observation timestamp for a genuine out-of-time test; state this limitation.

## Engineering and change control

- Inspect current code, tests, interfaces and decisions before editing.
- Keep changes within the requested scope; avoid duplicate modules, speculative abstractions and unrelated rewrites.
- Read configurable values from project configuration and secrets from environment variables; never commit credentials or `.env`.
- Seed stochastic operations; add type hints and concise docstrings to public functions.
- Use package logging rather than `print` in `src/`.
- Test success claims against the exact commit. A successful workflow on a parent/older SHA is historical evidence, not current-head verification.
- Do not fabricate metrics, coverage, artifacts, screenshots, PR merges or deployment claims.
- Require expected report/artifact outputs in workflows with `if-no-files-found: error`.
- Record unresolved limitations and owner-controlled approval dependencies explicitly.

## Workflow

Before a change, read this guide, `docs/PROJECT_ARCHITECTURE.md`, `docs/DEVELOPMENT_LOG.md`, `docs/DECISIONS.md` and relevant source/config. Identify dependencies and interface contracts; implement the smallest required change; run targeted tests; update relevant documentation; record the exact commit, commands, result and remaining limitations.

Use focused conventional commits (`feat`, `fix`, `test`, `docs`, `build`). Do not force-push, rewrite historical author metadata or merge an unapproved PR.

## Regulatory discipline

Verify primary sources before citing legal or regulatory requirements. Distinguish evidence, assumptions, limitations and recommendations. Do not imply legal compliance, regulatory approval or suitability for real lending decisions.


## Branch and pull-request presentation

Use branch names that describe the technical responsibility and intended change, not people, task allocations or private coordination labels.

Preferred patterns:
- feat/<area>-<purpose>
- fix/<area>-<purpose>
- docs/<area>-<purpose>
- test/<area>-<purpose>
- review/<area>-<purpose>

Use a short, lowercase, hyphenated purpose. Examples include:
- feat/independent-validation
- feat/model-risk-reporting
- fix/serving-input-validation
- docs/model-inventory-and-risk-register

Pull-request titles should use a conventional prefix and a specific technical scope. A pull-request description should state the problem, implementation scope, exact source revision, relevant test/workflow evidence, limitations, integration status and any approval boundary. Do not use role labels that imply separate contributors where the work is maintained by one project owner.

## Public presentation

Public project material should explain the architecture and evidence, not internal planning mechanics. Keep responsibility labels aligned to genuine engineering/model-risk disciplines. Do not imply external reviews, customer engagements, regulatory approval or production use unless those events occurred.
