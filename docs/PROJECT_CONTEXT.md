# CreditGuard Project Scope and Engineering Constraints

## Purpose

CreditGuard is an educational credit-default modelling and model-assessment project built around the UCI Default of Credit Card Clients dataset. The source describes credit-card customers in Taiwan and repayment outcomes from 2005.

The technical focus is on reproducible data preparation, prevention of train/validation leakage, independent assessment, model-artifact integrity and cautious monitoring. The repository does not represent a production lending system or a regulatory validation.

## Data and feature policy

- Preserve the original UCI workbook; generated raw and processed datasets are not committed.
- Use the source row identifier only for lineage. It is not a predictive feature.
- The model matrix has 21 ordered features: credit limit, education, age, six repayment-status fields, six bill-amount fields and six payment-amount fields.
- Keep SEX and MARRIAGE outside the predictive matrix. Preserve them as aligned, separately governed attributes for subgroup analysis.
- Map source PAY_0 to the model's PAY_1 name explicitly. Preserve undocumented repayment codes rather than interpreting them as literal month counts.
- Retain all source rows. Keep records with identical processed model-feature vectors in the same split, including groups whose target labels differ.
- Record source, split and artifact hashes so downstream analyses can verify row membership and lineage.

## Evaluation boundaries

Use a stratified 60/20/20 train/validation/test split with the configured random seed. Fit preprocessing only on training data. Use training-only cross-validation for model fitting and tuning. Reserve validation data for calibration and operating-point analysis under the registered criteria.

The test partition is reserved for one separately governed final evaluation after the assessment criteria are fixed. Test outcomes must not be used for fitting, tuning, calibration, threshold selection or candidate selection. Because the source does not provide a suitable observation timestamp, it cannot support an out-of-time test; this limitation must be stated in any interpretation.

## Architecture

- `src/common/` contains shared schemas, configuration, logging and source-data utilities.
- `src/development/` contains preparation, feature processing, model training and calibration code.
- `src/validation/` contains independently implemented assessment routines and must not import `src/development/`.
- `src/serving/` contains request schemas, model loading, API and prediction-log code.
- `src/monitoring/` evaluates governed reference/current batches. Simulated scenarios must be labelled as simulations.
- `scripts/` contains runnable entry points; reusable functionality belongs in the packages.
- `notebooks/` are for exploration and should call reusable package code.

Serving must load the fitted preprocessing and estimator artifacts rather than reproduce transformations independently. Model, validation, calibration and serving interfaces should be defined by documented schemas and verified with tests.

## Reproducibility and quality

Python 3.11 is the target runtime. Keep parameters and seeds in configuration, use project-relative paths, and keep credentials outside the repository. Public functions should have clear interfaces, useful error handling and tests for normal and failure cases.

Generated metrics, summaries and evidence tables must be produced by code. A successful build, test, workflow or demo should be reported only for the exact commit on which it ran. Synthetic fixtures and monitoring simulations must never be presented as real-data or production evidence.

## Intended-use limits

The dataset is historical and geographically specific. Its patterns do not establish performance for present-day populations, other markets or any particular lender. CreditGuard must not be used to make real credit decisions or presented as an approved model.
