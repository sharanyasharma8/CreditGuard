# CreditGuard

Independent Credit-Risk Model Assessment and Monitoring Framework.

Status: data acquisition, exploratory analysis and the development-side data/feature foundation are in place. Candidate model training, independent validation, serving and monitoring remain in progress.

CreditGuard is an educational project using the UCI Default of Credit Card Clients dataset to develop Logistic Regression, Random Forest and XGBoost candidates, then independently assess model performance, calibration, explainability, subgroup disparities, sensitivity and monitoring requirements.

This project does not use American Express customer data, represent an American Express model, constitute a regulatory validation, or support real credit decisions.

## Planned workflow
1. Acquire and audit the public dataset.
2. Prepare leakage-aware training, validation and test splits.
3. Develop and calibrate candidate models.
4. Independently challenge models using separate validation code.
5. Document findings, limitations and a reasoned model-use verdict.
6. Provide a versioned prediction API and simulated monitoring.

Python 3.11 is the target runtime. Read docs/PROJECT_CONTEXT.md and docs/PROJECT_ARCHITECTURE.md before implementing a component. See docs/DATA_HANDOFF.md for measured source-data findings and docs/DATA_PIPELINE_HANDOFF.md for the prepared-data interface.

Dataset source: UCI Machine Learning Repository, Default of Credit Card Clients. See data/README.md. Do not commit raw or processed data.

No performance results, findings, coverage figures or deployment claims are published until generated and verified.
