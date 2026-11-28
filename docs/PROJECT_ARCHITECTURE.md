# CreditGuard Architecture

## Overview

CreditGuard is organised as a reproducible workflow from source-data acquisition through model development and assessment to controlled scoring. The components exchange documented data and artifact contracts so that preparation, training, validation, calibration, serving and monitoring can be tested independently.

The integrated release foundation contains data preparation, validation sidecars, DQ-01 review and simulated monitoring. This model-development branch adds candidate training and portable inference artifacts. Independent validation, signed calibration authorization and API serving remain separate components until their current implementations and interfaces are integrated and verified together.

## Workflow

```mermaid
flowchart TD
    A[UCI source workbook] --> B[Checksum and source audit]
    B --> C[Exploratory analysis]
    C --> D[21-feature preparation]
    D --> E[Duplicate-aware stratified splits]
    E --> F[Group-aware candidate training]
    F --> G[Portable model artifacts and manifests]
    G --> H[Independent train/validation assessment]
    G --> I[Signed training handoff]
    I --> J[Validation-only calibration]
    H --> J
    J --> K[Integrity-checked FastAPI scoring]
    K --> L[Governed feature-and-score batches]
    L --> M[Monitoring checks and simulations]
```

This diagram describes the intended component contracts. It is not evidence that the full path has completed in one release checkout. Monitoring scenarios currently run on deterministic synthetic batches, not live API telemetry.

## Data contract

The original workbook contains 30,000 rows and 25 columns, including the identifier and target. The predictive matrix uses 21 features in a fixed order: credit limit, education and age; six repayment-status fields; six bill-amount fields; and six payment-amount fields.

The source `PAY_0` field is explicitly mapped to model feature `PAY_1`. `ID` is used for lineage, not prediction. `SEX` and `MARRIAGE` are excluded from the predictive matrix and preserved in row-aligned sidecars for subgroup analysis.

The configured split is stratified 60/20/20 with seed 42. Identical processed feature groups remain within one partition, including groups with conflicting target labels. Preprocessing is fitted on training data only. The split construction uses target values for stratification; test outcomes are not used for fitting, tuning, calibration, candidate selection or performance reporting. No final-test evaluation has been authorised or reported. The source has no suitable timestamp for an out-of-time split.

## Candidate training and artifact portability

The model-development package trains Logistic Regression, Random Forest and XGBoost candidates using group-aware cross-validation. Preprocessing remains inside the fitted pipeline. XGBoost uses an inner group-isolated early-stopping partition within the outer training fold; the outer validation fold is not used for early stopping.

The exported XGBoost inference artifact is a standard scikit-learn pipeline containing the exact already-fitted preprocessor and classifier, rather than the development-only training wrapper. All three candidate artifacts use the same two-step `preprocessor` / `model` interface. Their manifests bind the model file SHA256 to the model version, canonical feature order and data/training provenance.

Controlled evidence:
- Training run [46134589735](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46134589735), artifact 15260620104.
- Clean-process verifier [46135028121](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46135028121), artifact 15260038480.

The verifier loaded all three artifacts in fresh scoring processes with `src/development` imports blocked and reproduced 6,000 validation predictions per candidate. This verifies standalone model-file portability and prediction parity in the recorded environment; it does not establish full MLflow tracking-store replay, calibration, champion selection or serving approval.

## Component boundaries

| Package | Responsibility |
|---|---|
| `src/common/` | Shared configuration, schemas, source-data audit and I/O |
| `src/development/` | Preparation, feature pipelines, candidate fitting and calibration |
| `src/validation/` | Independent checks against documented sidecars and serialized artifacts; it must not import development code |
| `src/serving/` | Request validation, model integrity checks, scoring routes and metadata-only prediction logs |
| `src/monitoring/` | Reference/current governed batches, data-quality/drift checks and delayed-label handling |
| `scripts/` | Reproducible workflow entry points |
| `notebooks/` | Exploration and presentation; reusable logic belongs in packages |

Serving is designed to load the fitted preprocessing pipeline with the estimator instead of reimplementing transformations. Artifact manifests bind model files to hashes, versions and feature order.

## Verification status

| Area | Verified capability | Boundary |
|---|---|---|
| Acquisition and EDA | UCI workbook download, local checksums, source audit and reproducible EDA | Historical source population; generated data remains outside Git |
| Data preparation | 21-feature contract, grouped splits, row-keyed sidecars and DQ-01 review on the integrated release foundation | Larger repeated-feature groups are concentrated in training; impact is unmeasured |
| Model development | Three controlled real-data candidates; group-aware CV; fitted pipeline export; clean-process load and 6,000-row prediction parity | Model branch tests must pass on the current release base before integration is complete; no champion selected |
| Independent validation | Separate validation modules and synthetic checks exist | Corrected-artifact real-data assessment and report refresh remain outstanding |
| Calibration | Signed-handoff and trusted-key authorization checks are implemented as a guarded workflow | The trust store is empty and no signed real handoff exists; real calibration is blocked |
| Serving | FastAPI tests, corrected training-artifact parity and synthetic Docker Compose smoke have passed on a development branch | No approved real calibrator or serving manifest; API code is not yet integrated into the release foundation |
| Monitoring | Six deterministic scenarios and governed-batch input contract | Scenarios are simulated; no live feed or production alerts |

## Calibration and serving safety

Real calibration requires a verified training handoff, an independently trusted Ed25519 key and a protected trust-store digest. Public raw-data calibration and persistence paths must not bypass that verification. The trust store remains empty until an owner-controlled key and protected environment are configured.

The model loader checks artifact hashes, manifest metadata and feature order. Readiness must fail closed unless explicit serving approval is present. Synthetic test fixtures do not grant real approval. Owner-controlled trust-root provisioning, handoff signature, real calibration and serving approval remain separate decisions.

## Reproducibility

Python 3.11 is the target runtime. Use the repository's development manifest, run `python -m pip check`, Ruff and pytest before executing the data-acquisition/EDA scripts. The [local runbook](docs/LOCAL_DEMO_RUNBOOK.md) describes branch-specific commands and distinguishes real model artifacts from synthetic Docker fixtures.

## Intended use

The data is historical and geographically specific. CreditGuard is an educational portfolio project, not a production credit-decision system, lending policy, regulatory validation or recommendation for real-world lending. No performance claim should be generalised beyond the partition and evidence from which it was calculated.
