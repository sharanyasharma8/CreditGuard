# CreditGuard Architecture

## Release scope

The current integrated release branch contains the data-acquisition, data-preparation and simulated-monitoring foundations. Model training and portable inference, independent validation, secure real calibration and model-backed serving are still being integrated and reviewed; source-package presence alone is not treated as evidence that those components are release-ready.

## Data and model flow

```mermaid
flowchart TD
    A[UCI 2005 source workbook] --> B[Acquisition and checksums]
    B --> C[Data audit and EDA]
    C --> D[21-feature preparation]
    D --> E[Duplicate-aware grouped splits]
    E --> F[Training and validation sidecars]
    F --> G[Candidate training - under review]
    G --> H[Portable model artefacts - under review]
    H --> I[Independent validation - under review]
    I --> J[Calibration authorization - not approved]
    J --> K[Model-backed API and Docker - under review]
    K --> L[Prediction metadata]
    L --> M[Governed monitoring batches]
    M --> N[Deterministic simulated scenarios]
```

The monitoring prototype can also be exercised with generated synthetic batches. That route does not imply a live API-to-monitoring deployment.

## Package boundaries

| Area | Location | Responsibility and current boundary |
|---|---|---|
| Shared utilities | `src/common/` | Source-data audit, schemas, configuration and shared helpers |
| Data preparation | `src/development/data.py`, `features.py` | Source mapping, 21 model inputs, separate sensitive attributes, duplicate-feature group IDs and persisted split evidence |
| Model development | `src/development/train.py`, `calibrate.py` | Candidate training/calibration work is not yet release-verified |
| Independent assessment | `src/validation/` | Separate assessment code; the current validation implementation remains under review and must not import development code |
| API serving | `src/serving/` | Request schemas, model-loading and prediction-log interfaces; model-backed release integration remains under review |
| Monitoring | `src/monitoring/` | Governed reference/current batch checks and deterministic simulations; no live production feed |
| Entry points | `scripts/` | Dataset acquisition, EDA, validation-sidecar export and simulation setup |
| Evidence | `data/processed/`, `reports/`, `docs/` | Generated lineage, review outputs, technical contracts and limitations |

## Data contract and leakage controls

The model matrix has 21 ordered features. `ID` is excluded from the matrix and used only to form stable row keys. `SEX` and `MARRIAGE` are retained in separately aligned sidecars for subgroup analysis. Source `PAY_0` is explicitly mapped to model feature `PAY_1`; undocumented status values are preserved rather than interpreted as literal month counts.

Duplicate-group identity is calculated from the 21 processed model features and excludes ID, target and sensitive attributes. Identical feature groups remain within one split, including groups whose target labels conflict. The configured split is stratified 60/20/20 with seed 42; exact realised counts and hashes are persisted.

The dataset has no appropriate observation timestamp for an out-of-time split. The split process uses target labels for stratification and structural split evidence, but test outcomes are not made available to training or used for fitting, tuning, calibration or candidate selection.

## Monitoring boundary

Monitoring consumes governed feature-and-score reference/current batches. Raw API prediction logs are not accepted as monitoring input. Optional outcome measures require labels and explicit label-availability timestamps. The six checked scenarios are synthetic and deterministic. All thresholds remain provisional conventions; they are not statistically validated or approved production limits.

## Reproducibility

Python 3.11 is the target runtime. The documented environment is installed from `requirements-dev.txt`. The integrated CI workflow runs Ruff, the applicable pytest suite, official dataset acquisition, EDA generation, validation-sidecar/DQ-01 export and EDA notebook execution. The complete command sequence is in the [README](../README.md).
