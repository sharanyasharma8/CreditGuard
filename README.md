# CreditGuard

CreditGuard is an educational credit-default modelling and assessment project using the UCI *Default of Credit Card Clients* dataset. The records describe credit-card customers in Taiwan during 2005.

The engineering focus is reproducible data preparation, leakage control, duplicate-feature groups, portable model artifacts, independent assessment and carefully governed scoring. It is not a production lending system, regulatory validation or recommendation for real credit decisions.

## Current implementation

The integrated foundation provides UCI source acquisition and audit, exploratory analysis, a canonical 21-feature preparation pipeline, deterministic duplicate-aware splits, row-keyed train/validation sidecars, DQ-01 evidence and a deterministic monitoring prototype.

Candidate development covers Logistic Regression, Random Forest and XGBoost. Training uses group-aware cross-validation and fold-local preprocessing. The exported inference artifacts are standard scikit-learn pipelines containing the already-fitted preprocessor and estimator; the custom XGBoost training wrapper is not serialized. Controlled training run **46134589735** (artifact **15260620104**) and paired clean-process verification **46135028121** confirmed that all three pipelines load without importing the development package and reproduce 6,000 validation predictions per candidate. This is artifact-portability evidence, not a champion selection or final-test result.

The codebase also contains a verifier-gated validation-only calibration workflow. It checks the signed training handoff, trusted Ed25519 key, OIDC runtime identity and artifact/model digests before any real score or label payload is used. The trust store is intentionally empty and no real signed handoff exists, so real calibration remains blocked; no calibrator, threshold or champion has been produced.

Independent validation and the model-backed FastAPI/Docker service are developed as separate components and are still being reconciled with the integrated release. The serving branch has passed corrected-artifact parity and a synthetic Docker/Compose smoke, but no owner-approved calibration or serving manifest exists. Monitoring scenarios are simulations, not live telemetry.

See the [model artifact contract](docs/MODEL_ARTIFACT_PORTABILITY.md), [calibration security and handoff](docs/CALIBRATION_HANDOFF.md), [architecture](docs/PROJECT_ARCHITECTURE.md), [data-pipeline contract](docs/DATA_PIPELINE_HANDOFF.md), [project standards](docs/PROJECT_STANDARDS.md), [local runbook](docs/LOCAL_DEMO_RUNBOOK.md) and [verified release scorecard](docs/RELEASE_READINESS_SCORECARD.md).

## Reproduce the data workflow

Use Python 3.11 from the repository root:

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install -r requirements-dev.txt
python -m pip check
ruff check .
pytest -q
python scripts/download_data.py
python scripts/run_eda.py
PYTHONPATH=src python scripts/export_validation_sidecars.py
```

The original workbook and generated evidence are written under `data/` and `reports/`; raw and processed data are not committed. The controlled model-training workflow is retained as frozen evidence and should not be rerun merely to reproduce this documentation or increase a metric.

## Data safeguards

The predictive matrix contains 21 features. `ID` is used only for row lineage; `SEX` and `MARRIAGE` are retained separately for subgroup assessment and are not model inputs. The source field `PAY_0` is explicitly mapped to `PAY_1`. Identical processed feature groups remain within one data partition, including groups with conflicting target labels.

The source has no suitable timestamp for out-of-time validation. The stratified split construction uses target labels; test outcomes are not used for model fitting, tuning, calibration, candidate selection or performance reporting. No final-test evaluation is authorised or claimed.

## Dataset

Yeh and Lien's *Default of Credit Card Clients* dataset is available from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/350/default%2Bof%2Bcredit%2Bcard%2Bclients), DOI [10.24432/C55S3H](https://doi.org/10.24432/C55S3H). Findings from this historical dataset should not be assumed to generalise to current applicants, other markets or other financial institutions.

## Project structure

| Location | Purpose |
|---|---|
| `src/common/` | Shared schemas, configuration, source-data checks and utilities |
| `src/development/` | Data preparation, feature processing, candidate training and calibration |
| `src/validation/` | Independent assessment routines |
| `src/serving/` | API schemas, model loading and prediction logging |
| `src/monitoring/` | Governed-batch checks and simulated monitoring |
| `scripts/` | Acquisition, EDA, sidecar export, training and calibration entry points |
| `notebooks/` | Exploratory analysis and model-development entry point |
| `docs/` | Architecture, data contracts, decisions and operating guidance |
| `reports/` | Evidence, limitations and review outputs |

## Scope

CreditGuard is an educational project. It is not affiliated with, endorsed by or sponsored by American Express; it does not use American Express customer data. No production deployment, lending decision, regulatory approval or institution-specific suitability is claimed.
