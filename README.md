# CreditGuard

An educational credit-risk modelling and model-assessment project using the UCI Default of Credit Card Clients dataset (Taiwan, historical 2005).

**Maintainer:** Sharanya Sharma

## Project status

This repository contains reproducible UCI data acquisition and exploratory data analysis, along with development modules for modelling, validation, API serving and monitoring. The components in this branch have not been verified together as a single integrated release. CreditGuard is a learning and portfolio project, not a production lending system or a regulatory validation.

## What is included

- **Data acquisition:** downloads the original UCI workbook and records archive and workbook SHA256 checksums.
- **Data audit and EDA:** checks data quality, code frequencies, duplicate rows, target balance and negative bill amounts; generates tables and figures.
- **Development:** initial feature-processing, training and calibration modules.
- **Assessment:** separate validation modules for data checks, performance, calibration, explainability, subgroup analysis and sensitivity.
- **Serving and monitoring:** initial FastAPI and prediction-logging modules, plus monitoring utilities and simulated drift scenarios.

The current measured data snapshot and its limitations are documented in [the data audit](docs/data_audit.md). The package boundaries are described in [the architecture overview](docs/PROJECT_ARCHITECTURE.md).

## Run the data workflow

Use Python 3.11 from the repository root:

```bash
python -m pip install -r requirements-dev.txt
python scripts/download_data.py
python scripts/run_eda.py
pytest -q
ruff check .
```

The original XLS workbook is written to `data/raw/` and is not committed. EDA tables and figures are written to `reports/tables/` and `reports/figures/`.

To execute the EDA notebook:

```bash
jupyter nbconvert --to notebook --execute notebooks/01_eda.ipynb --output /tmp/01_eda.executed.ipynb --ExecutePreprocessor.timeout=300
```

## Data and evaluation boundaries

The source describes a historical Taiwanese customer population and repayment periods in 2005. It does not establish performance for present-day customers, other markets or any particular financial institution. Sensitive attributes are not predictive inputs. Undocumented source codes are investigated rather than silently reinterpreted, and the raw workbook is preserved.

No production use, lending decision, regulatory approval, champion model or institution-specific suitability is claimed. This project is not affiliated with or endorsed by American Express and does not use its customer data.
