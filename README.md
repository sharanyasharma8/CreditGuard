# CreditGuard

CreditGuard is a credit-default modelling and model-assessment project built around the UCI Default of Credit Card Clients dataset. The data describes credit-card customers in Taiwan during 2005.

The project looks beyond fitting a classifier. Its focus is reproducible data preparation, leakage control, duplicate-feature groups, independent model assessment and the checks needed before a model could be served.

## Current state

The `release/creditguard-integrated` branch currently includes:

- Reproducible acquisition of the original UCI workbook, checksum recording, data-quality audits and exploratory analysis.
- A preparation pipeline with a canonical 21-feature input contract, deterministic grouped train/validation/test splits, stable row keys and separate sensitive-attribute sidecars.
- A training-only review of larger repeated-feature groups (DQ-01), with the findings recorded separately from model-performance claims.
- A monitoring prototype with six deterministic scenarios: stable data, mild shift, strong shift, prior shift, pipeline break and delayed labels. These are simulations, not live monitoring.

The candidate-training and portable-artifact work, independent model-validation work, calibration authorization and model-backed API/Docker integration are still being reviewed on separate branches. They are not treated as completed parts of this release branch. In particular, there is no approved real calibration, champion model, production scoring service or live monitoring connection.

## Data safeguards

The predictive input contains 21 features. `ID` is used only for row lineage; `SEX` and `MARRIAGE` are kept separately for later subgroup assessment and are not model inputs. Repeated rows with identical processed feature values are kept together when the data is split.

The source data has no suitable observation timestamp for an out-of-time split. The test partition is reserved for a later, separately governed final evaluation; test outcomes are not used for model fitting, tuning, calibration or candidate selection.

## Run the integrated data workflow

Use Python 3.11 from the repository root:

```bash
python -m pip install -r requirements-dev.txt
python scripts/download_data.py
python scripts/run_eda.py
PYTHONPATH=src python scripts/export_validation_sidecars.py
pytest -q
ruff check .
```

The original workbook and generated evidence are written under `data/` and `reports/`; raw and processed data are not committed.

## Monitoring prototype

The monitor accepts governed reference/current batch files rather than raw API prediction logs. Its thresholds are explicitly provisional. See [the monitoring input contract](docs/monitoring_input_contract.md) and [the monitoring plan](docs/monitoring_plan.md) for the schema, six scenarios and reproduction commands.

## Project structure

| Path | Purpose |
|---|---|
| `src/common/` | Shared schemas, source-data audit and utilities |
| `src/development/` | Data preparation, feature processing and training interfaces |
| `src/validation/` | Independent assessment modules |
| `src/monitoring/` | Governed-batch checks and simulated monitoring |
| `src/serving/` | API schemas, model-loading and prediction-log interfaces |
| `scripts/` | Dataset acquisition, EDA and sidecar-export entry points |
| `notebooks/` | Exploratory work that calls reusable package code |
| `docs/` | Architecture, data contracts, decisions and limitations |

See [the architecture overview](docs/PROJECT_ARCHITECTURE.md), [data-pipeline contract](docs/DATA_PIPELINE_HANDOFF.md), [verified completion scorecard](docs/RELEASE_READINESS_SCORECARD.md) and [recorded decisions](docs/DECISIONS.md) for implementation detail.

## Scope

CreditGuard is an educational portfolio project using a historical public dataset. It is not a production lending system, a regulatory validation or an assessment of any particular financial institution. It is not affiliated with American Express and does not use American Express customer data.
