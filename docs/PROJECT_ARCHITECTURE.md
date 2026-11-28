# CreditGuard architecture

This document describes the repository's package boundaries and intended data flow. Source modules exist for the major components, but this branch has not been verified as one integrated release.

## Data flow

```mermaid
flowchart TD
    A[UCI source workbook] --> B[Acquisition and checksum manifest]
    B --> C[Data audit and EDA]
    C --> D[Prepared data and persisted splits]
    D --> E[Model development]
    E --> F[Candidate model artefacts]
    F --> G[Independent assessment]
    F --> H[Prediction API]
    H --> I[Prediction metadata]
    I --> J[Monitoring and simulated drift checks]
```

## Package boundaries

| Area | Location | Responsibility |
|---|---|---|
| Shared utilities | `src/common/` | Configuration, constants, logging, I/O and data-audit helpers |
| Model development | `src/development/` | Data preparation, feature pipelines, training and calibration |
| Independent assessment | `src/validation/` | Data checks, performance, calibration, explainability, subgroup diagnostics, sensitivity and findings |
| API serving | `src/serving/` | FastAPI application, request schemas, model loading, integrity checks and prediction logging |
| Monitoring | `src/monitoring/` | Reference/current batch checks and explicitly simulated scenarios |
| Entry points | `scripts/` | Dataset acquisition, EDA and monitoring commands |
| Tests | `tests/` | Unit, API and validation-gate checks |

The validation package should consume documented artefacts and stable interfaces; it should not import model-development code. Serving should load the fitted preprocessing and estimator artefacts rather than reimplement transformations.

## Data and evaluation rules

- Use the UCI Default of Credit Card Clients dataset and cite Yeh and Lien (2009).
- Exclude ID from predictive features.
- Keep SEX and MARRIAGE outside the predictive feature matrix; preserve aligned values separately for subgroup assessment.
- Retain AGE and EDUCATION subject to the documented ablation.
- Fit preprocessing on training data only.
- Use training-only cross-validation for tuning; reserve validation for calibration and operating-point analysis.
- Do not use the final test set for tuning, calibration, threshold selection or champion selection.
- Preserve source columns and document any explicit mapping of PAY fields or category values.

## Current verification boundary

The data acquisition and EDA path has a recorded CI run and measured outputs; see [the data audit](data_audit.md). The presence of code under a package is not evidence that all packages interoperate. A release claim requires tests against the same integrated commit, an API smoke test using the actual artefact contract, monitoring integration checks and a clean-environment run.

This project has no genuine production traffic. Monitoring examples must remain labelled simulated. The repository does not represent an approved credit-decision system or a regulatory validation.
