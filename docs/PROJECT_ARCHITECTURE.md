# CreditGuard Architecture

## Overview

CreditGuard is organised as a reproducible workflow from source-data acquisition through model development and assessment to controlled scoring. Components exchange documented data and artifact contracts so that preparation, training, validation, calibration, serving and monitoring can be tested independently.

The integrated release foundation contains source acquisition, data preparation, validation sidecars, DQ-01 review, model development, portable model artifacts and simulated monitoring. The calibration implementation is also present as a guarded validation-only workflow. Independent validation and the FastAPI serving implementation remain separate components until their current interfaces and verification are integrated on one release head.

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

## Calibration security boundary

The calibration workflow is designed to read real model scores and validation labels only after a signed handoff has passed verification. Before payload access, the runner checks the fixed project-relative handoff and trust-store paths, source-controlled trust-store digest, GitHub-issued OIDC identity, Ed25519 handoff signature, five declared producer artifact checksums, candidate model/manifest hashes, feature order and provenance. Public calibration entry points reject caller-supplied raw data, and public persistence rejects direct writes; internal work requires a verifier-issued capability bound to the signed artifacts.

The checked-in supervisor trust store is intentionally empty and the current handoff is unsigned. Consequently, real calibration cannot run. No real calibration method, operating threshold, champion or serving approval is present. The owner must separately provision an approved trusted public key and protected environment, and sign the reviewed handoff. Synthetic security tests are not real-data approval.

## Component boundaries

| Package | Responsibility |
|---|---|
| `src/common/` | Shared configuration, schemas, source-data audit and I/O |
| `src/development/` | Preparation, feature pipelines, candidate fitting and guarded calibration |
| `src/validation/` | Independent checks against documented sidecars and serialized artifacts; it must not import development code |
| `src/serving/` | Request validation, model integrity checks, scoring routes and metadata-only prediction logs |
| `src/monitoring/` | Reference/current governed batches, data-quality/drift checks and delayed-label handling |
| `scripts/` | Reproducible workflow entry points |
| `notebooks/` | Exploration and presentation; reusable logic belongs in packages |

Serving is designed to load the fitted preprocessing pipeline with the estimator instead of reimplementing transformations. Artifact manifests bind model files to hashes, versions and feature order. Readiness must fail closed unless explicit serving approval is present.

## Verification status

| Area | Verified capability | Boundary |
|---|---|---|
| Acquisition and EDA | UCI workbook download, local checksums, source audit and reproducible EDA | Historical source population; generated data remains outside Git |
| Data preparation | 21-feature contract, grouped splits, row-keyed sidecars and DQ-01 review on the integrated release foundation | Larger repeated-feature groups are concentrated in training; impact is unmeasured |
| Model development | Three controlled real-data candidates; group-aware CV; fitted pipeline export; clean-process load and 6,000-row prediction parity | No champion selected; full MLflow tracking-store replay remains unverified |
| Calibration | Public API bypasses closed; verifier-issued capability, signed-handoff, OIDC and trust-store checks tested synthetically | Trust store empty; no signed real handoff, real calibration, selected threshold or approved champion |
| Independent validation | Separate validation modules, synthetic suite and corrected-artifact real-data sidecar diagnostics available | Final integration review and current release-head report reconciliation remain outstanding |
| Serving | FastAPI tests, corrected training-artifact parity and synthetic Docker Compose smoke have passed on a development branch | API code is not yet integrated into the release; no approved real calibrator or serving manifest |
| Monitoring | Six deterministic scenarios and governed-batch input contract | Scenarios are simulated; no live feed or production alerts |

## Reproducibility

Python 3.11 is the target runtime. Use the repository's development manifest, run `python -m pip check`, Ruff and pytest before executing the data-acquisition/EDA scripts. The [local runbook](docs/LOCAL_DEMO_RUNBOOK.md) describes branch-specific commands and distinguishes real model artifacts from synthetic Docker fixtures.

## Intended use

The data is historical and geographically specific. CreditGuard is an educational portfolio project, not a production credit-decision system, lending policy, regulatory validation or recommendation for real-world lending. No performance claim should be generalised beyond the partition and evidence from which it was calculated.
