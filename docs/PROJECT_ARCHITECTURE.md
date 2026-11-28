# CreditGuard Project Architecture

Status: data acquisition, EDA and the development data/feature foundation are implemented. Candidate training, independent validation, serving and monitoring remain planned.

## System objective
Demonstrate reproducible credit-default model development and a separately implemented independent assessment workflow using a public historical dataset.

## High-level flow

```mermaid
flowchart TD
    A[Official UCI dataset] --> B[Acquisition and checksum]
    B --> C[Data audit and preprocessing]
    C --> D[Persisted train / validation / test splits]
    D --> E[Model development]
    E --> F[Logistic Regression]
    E --> G[Random Forest]
    E --> H[XGBoost]
    F --> I[Calibration and threshold selection]
    G --> I
    H --> I
    I --> J[Versioned model artefacts and manifest]
    J --> K[Independent validation]
    C --> K
    K --> L[Findings and validation report]
    J --> M[FastAPI serving]
    M --> N[Prediction log]
    N --> O[Monitoring on observed or simulated batches]
```

## Package responsibilities
- src/common/: shared config, logging, constants and I/O helpers.
- src/development/: data preparation, feature pipelines, model training and calibration.
- src/validation/: independent data/model assessment, performance, calibration, explainability, fairness, sensitivity, effective challenge, drift and findings. It must not import src/development.
- src/serving/: FastAPI app, schemas, model loading/integrity checks, request logging and metrics. Reuse the saved fitted training pipeline.
- src/monitoring/: compare reference data with current or explicitly simulated batches; generate reports and alerts.
- scripts/: CLI entry points; reusable logic belongs in src/.
- notebooks/: exploration only; notebooks call reusable package functions.
- reports/ and docs/: generated evidence and governance documentation.
- tests/: unit, validation-gate and API tests.

## Data and modelling
Use the UCI Default of Credit Card Clients dataset, historical Taiwan 2005. Drop ID from features. Exclude SEX and MARRIAGE from model features but retain separately for subgroup assessment. Retain AGE and EDUCATION and perform the specified ablation. Use stratified 60/20/20 train/validation/test splits with seed 42 and persisted indices/hashes. Fit transforms on training data only. Tune on training CV; use validation for calibration, threshold choice and champion selection. Evaluate the selected champion on test once after criteria are registered.

## Artefacts and interfaces
Development will produce serialized fitted pipelines and manifests with model identity/version, training metadata, source commit, data and split hashes, library versions and measured metrics. Agree the manifest schema before implementation and test it. Validation reads persisted data and artefacts through documented interfaces; it does not call developer training functions.

## Planned API
GET /health; GET /ready; GET /v1/model/info; POST /v1/predict; POST /v1/predict/batch; GET /metrics.

There is no genuine production traffic. Monitoring demonstrations must be labelled simulated.

## Reproducibility
Use Python 3.11, central YAML config and environment variables, configured seeds, relative/configured paths, tested dependencies and CI. Docker and deployment are later phases.
