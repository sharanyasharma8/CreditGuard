# CreditGuard

Independent Credit-Risk Model Assessment and Monitoring Framework.

Status: data acquisition, exploratory analysis and the prepared-data interface are in place. The three candidate models have been trained on the frozen development split and their artifacts passed clean-environment load/prediction-parity verification on the model-development branch (open PR #5). The artifacts are approved for independent validation only; calibration, serving approval, independent validation, serving integration and monitoring remain in progress.

CreditGuard is an educational project using the UCI Default of Credit Card Clients dataset to develop Logistic Regression, Random Forest and XGBoost candidates, then independently assess model performance, calibration, explainability, subgroup disparities, sensitivity and monitoring requirements.

This project does not use American Express customer data, represent an American Express model, constitute a regulatory validation, or support real credit decisions.

## Planned workflow
1. Acquire and audit the public dataset.
2. Prepare leakage-aware training, validation and test splits.
3. Develop and calibrate candidate models.
4. Independently challenge models using separate validation code.
5. Document findings, limitations and a reasoned model-use verdict.
6. Provide a versioned prediction API and simulated monitoring.

Python 3.11 is the target runtime. Read docs/PROJECT_CONTEXT.md and docs/PROJECT_ARCHITECTURE.md before implementing a component. See docs/DATA_HANDOFF.md for measured source-data findings and docs/DATA_PIPELINE_HANDOFF.md for the prepared-data interface. See [docs/MODEL_ARTIFACT_PORTABILITY.md](docs/MODEL_ARTIFACT_PORTABILITY.md) for the portable model artifact format, checksums, clean-verifier evidence and the remaining serving-runtime version-alignment gate.

Dataset source: UCI Machine Learning Repository, Default of Credit Card Clients. See data/README.md. Do not commit raw or processed data.

No performance results, findings, coverage figures or deployment claims are published until generated and verified.

## Development setup

Use Python 3.11. From the repository root, create and activate a virtual environment, then install the complete development requirements:

```bash
python -m venv .venv
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

The development requirements include the model and serving dependencies (scikit-learn, XGBoost, joblib and pyarrow), data-preparation dependencies, MLflow, and test tools. Use this installation before running `pytest -q` or `python scripts/train_models.py`. MLflow run metadata is stored locally in `mlflow.db`; run artifacts are stored in `mlartifacts/`.
