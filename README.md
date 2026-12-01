# CreditGuard

**Evidence-led credit-risk modelling, independent challenge and model governance.**

[Explore the integrated implementation](https://github.com/sharanyasharma8/CreditGuard/tree/release/creditguard-integrated) · [Read the validation report](https://github.com/sharanyasharma8/CreditGuard/blob/release/creditguard-integrated/reports/validation_report.md) · [View release readiness](https://github.com/sharanyasharma8/CreditGuard/blob/release/creditguard-integrated/docs/RELEASE_READINESS_SCORECARD.md)

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-UCI%20%7C%2030%2C000%20observations-4B5563)
![Candidates](https://img.shields.io/badge/Models-3%20candidate%20families-0F766E)
![Project](https://img.shields.io/badge/Focus-Validation%20%26%20Governance-6D28D9)

CreditGuard is a single-maintainer research and engineering project built around the UCI *Default of Credit Card Clients* dataset. It examines the full model-assessment problem: from source-data quality and controlled development through quantitative validation, conceptual challenge, subgroup diagnostics, findings management and restricted model use.

The emphasis is not on producing the highest possible score from a classifier. It is on making model behaviour, evidence quality, uncertainty and limitations inspectable.

> **Project boundary:** CreditGuard is a portfolio case study using public historical data. It is not a deployed lending system, a formal institutional validation or an external second-line review. Validation code is separated from model-development code, but that methodological separation does not constitute review by an independent institution.

## At a glance

| Area | Implementation |
|---|---|
| Dataset | 30,000 historical observations from Taiwan (2005) |
| Predictive inputs | 21 ordered model features; source ID retained for lineage only |
| Candidate models | Logistic Regression, Random Forest and XGBoost |
| Data partitions | 18,000 train / 6,000 validation / 6,000 reserved test |
| Split controls | Deterministic duplicate-aware grouping and fold-local preprocessing |
| Validation | ROC-AUC, PR-AUC, Brier score, log loss, uncertainty intervals and integrity checks |
| Challenge methods | Feature ablation, repayment-direction probes, grouped permutation, partial dependence and bounded sensitivity |
| Governance | Model card, inventory, findings register, risk register and use restrictions |
| Serving and monitoring | Typed API, artifact-integrity checks, fail-closed readiness and governed monitoring diagnostics |

## Assessment workflow

The repository is organised around a traceable assessment lifecycle rather than a single training notebook.

```mermaid
flowchart TD
    A["UCI source data"] --> B["Data audit and quality controls"]
    B --> C["Canonical 21-feature contract"]
    C --> D["Duplicate-aware train / validation / test split"]
    D --> E["Candidate model development"]
    E --> F["Versioned model artifacts and manifests"]
    D --> G["Train / validation evidence sidecars"]
    F --> H["Separate validation implementation"]
    G --> H
    H --> I["Performance and uncertainty assessment"]
    I --> J["Conceptual and subgroup challenge"]
    J --> K["Findings, risk register and model-use decision"]
    K --> L["Approval-gated serving and monitoring"]
```

The diagram describes the implemented assessment components and intended control flow. The complete clean-checkout data-to-report orchestration is still under review; see [reproducibility status](#reproducibility-and-current-status).

## What the project covers

- **Data quality and lineage:** source audit, feature contract, duplicate-aware partitioning, row-keyed sidecars and hash-based provenance.
- **Model development:** three candidate pipelines, group-aware cross-validation, training-fold preprocessing and portable fitted artifacts.
- **Independent assessment methods:** separately implemented validation routines, frozen validation predictions, performance metrics and uncertainty analysis.
- **Effective challenge:** a training-only statsmodels comparator, repayment-direction probes, feature ablation, grouped permutation, partial-dependence analysis and bounded input sensitivity.
- **Subgroup diagnostics:** descriptive analysis across SEX, MARRIAGE and age bands, with small-sample limitations made explicit.
- **Governance and operational controls:** model inventory, findings and risk registers, calibration authorization controls, typed serving interfaces and simulated monitoring scenarios.

## Frozen validation snapshot

The table reports the raw, uncalibrated results from the controlled candidate artifacts on the 6,000-row validation partition. The group-bootstrap intervals use 1,000 duplicate-group resamples with seed 42.

| Candidate | ROC-AUC | Group-bootstrap 95% CI | PR-AUC | Brier |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.7162 | 0.6979–0.7342 | 0.4976 | 0.1457 |
| Random Forest | 0.7836 | 0.7681–0.7982 | 0.5504 | 0.1345 |
| XGBoost | 0.7884 | 0.7732–0.8027 | 0.5567 | 0.1332 |

These figures are historical frozen validation calculations. A later artifact refresh verified prediction, label and split lineage; it did not claim to recalculate the original raw metrics. The values are descriptive, not a production ranking or approval decision.

### Findings that matter

- XGBoost has the highest raw validation ROC-AUC and PR-AUC in this snapshot, but the candidate confidence intervals overlap.
- A registered comparison identifies Random Forest as a **development candidate** under a documented simplicity rule. This is not a production champion decision.
- The Random Forest training-versus-held-out-CV ROC-AUC gap is 0.1422 across five folds. It is a material generalisation signal; its cause has not been established.
- Removing the repayment-status group `PAY_1`–`PAY_6` in the separate ablation challenge reduced validation AUC by approximately 0.043–0.063 across the three candidates. This demonstrates predictive dependence on those variables in this dataset and split; it does not establish causality or prove the variables are appropriate in every scoring context.
- Subgroup results are descriptive. The smallest MARRIAGE category has 91 validation observations, limiting the strength of conclusions.
- Missingness stress remains blocked pending a defined serving-side missing-value policy.

## Model-use decision

**NOT APPROVED FOR REAL LENDING USE.**

There is no approved calibrator, operating threshold, production champion or risk band. The final-test partition remains reserved and has not been evaluated; no row-level final-test records or final-test performance metrics were used.

The upstream data exporters have been remediated and a newly generated real-data evidence artifact passed the documented boundary scan. Strict untouched-test attestation remains withheld pending separate reviewer sign-off and disposition of historical downstream copies. The dataset is historical and geographically specific, with no suitable observation timestamp for out-of-time validation; it cannot establish present-day performance or suitability for another population.

## Documentation and evidence

| Start here | What it contains |
|---|---|
| [System architecture](https://github.com/sharanyasharma8/CreditGuard/blob/release/creditguard-integrated/docs/PROJECT_ARCHITECTURE.md) | Components, interfaces and integration boundaries |
| [Model-risk capability map](https://github.com/sharanyasharma8/CreditGuard/blob/release/creditguard-integrated/docs/MODEL_RISK_CAPABILITY_MAP.md) | Capabilities demonstrated and the limits of the evidence |
| [Validation report](https://github.com/sharanyasharma8/CreditGuard/blob/release/creditguard-integrated/reports/validation_report.md) | Quantitative results, diagnostics and conclusions |
| [Conceptual challenge evidence](https://github.com/sharanyasharma8/CreditGuard/blob/release/creditguard-integrated/reports/conceptual_challenge_integration.md) | Challenger protocol, feature probes and ablation results |
| [Validation methodology](https://github.com/sharanyasharma8/CreditGuard/blob/release/creditguard-integrated/docs/VALIDATION_METHODOLOGY.md) | Assessment design and test rationale |
| [Model card](https://github.com/sharanyasharma8/CreditGuard/blob/release/creditguard-integrated/docs/model_card.md) | Purpose, population, intended use and limitations |
| [Model inventory](https://github.com/sharanyasharma8/CreditGuard/blob/release/creditguard-integrated/docs/model_inventory.yaml) | Candidate model records and status |
| [Findings register](https://github.com/sharanyasharma8/CreditGuard/blob/release/creditguard-integrated/docs/findings_register.csv) · [Risk register](https://github.com/sharanyasharma8/CreditGuard/blob/release/creditguard-integrated/docs/risk_register.csv) | Evidence-linked issues and risk tracking |
| [Assumptions and limitations](https://github.com/sharanyasharma8/CreditGuard/blob/release/creditguard-integrated/docs/assumptions_and_limitations.md) | Dataset definitions, assumptions and unresolved questions |
| [Release readiness scorecard](https://github.com/sharanyasharma8/CreditGuard/blob/release/creditguard-integrated/docs/RELEASE_READINESS_SCORECARD.md) | Verified, integrated, in-review and blocked work |

## Engineering stack

Python 3.11, pandas, NumPy, SciPy, scikit-learn, XGBoost, statsmodels, SHAP, MLflow, FastAPI, Pydantic, SQLite, Prometheus client, Docker, Pytest, Hypothesis, Ruff, mypy and GitHub Actions.

## Reproducibility and current status

The `release/creditguard-integrated` branch is the fuller implementation baseline. The default `main` branch and this release branch are not identical snapshots; use the integrated release link at the top of this page to inspect the implementation.

Component-specific data, model-artifact, validation, conceptual-challenge, subgroup and monitoring workflows provide evidence for substantial parts of the project. The full DVC/Make clean-checkout lifecycle and consolidated report-generation workflow are being integrated in [PR #63](https://github.com/sharanyasharma8/CreditGuard/pull/63). As of 1 December 2026, that PR remains open; the complete fresh-checkout data-to-report workflow must pass on its exact current revision before it can be described as integrated and verified. No shared DVC remote or cross-machine cache is claimed.

For local development on a Python 3.11 environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
make check
```

The `make check` target runs linting, type checking and the test suite. It is a development check, not a substitute for the full data-to-report integration workflow.

---

CreditGuard is designed to make its evidence easy to inspect and its limitations difficult to overlook. A passing test, a high validation score or a completed report does not by itself establish that a model is suitable for lending use.
