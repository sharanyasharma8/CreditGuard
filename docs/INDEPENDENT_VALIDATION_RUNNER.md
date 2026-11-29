# Independent validation runner

## Purpose and boundaries

This CLI independently assesses frozen development candidates using the supplied validation partition. It accepts local artifacts and datasets; it is not tied to workflow run or artifact IDs and imports nothing from `src/development`.

Only six row-keyed train/validation sidecars are read: features, labels and duplicate-group IDs for each partition. Sensitive-attribute sidecars, test data, split-index files and saved prediction files are not read. The sidecar manifest must explicitly declare train/validation only and affirm that no test data were exported.

This is an educational public/synthetic-data case study, not an institutional engagement. The runner does not fit/apply a calibrator, change registered criteria or operating thresholds, select a champion, approve a model or authorize deployment. Fairness and explainability are separate assessment scopes. Results do not establish regulatory/model approval or production readiness.

## Input contract

See `docs/schemas/independent_validation_manifest.schema.json` (version 1). The run manifest pins:

- Validation source revision (40-character Git SHA) and target definition (binary target column, positive/negative labels and human-readable meaning).
- Sidecar manifest path and SHA256; its six CSVs carry their own hashes, row counts, column schemas, row-key membership and source-index membership hashes.
- Registered criteria YAML path and SHA256 (recorded, not applied to select a candidate or evaluate acceptance gates).
- One or more candidate IDs, serialized artifact paths/hashes and model-manifest paths/hashes.
- Optional diagnostic cut, confidence level, bootstrap count/seed and calibration-bin count.

All paths are absolute or relative to the run-manifest directory. Candidate manifests must provide model identity/version, training time and source commit, dataset/train/validation hashes, feature order, artifact hash, sensitive-feature exclusion, test/search-boundary flags, Python/dependency versions, search configuration, hyperparameters and CV metrics. The runner verifies the lineage and rejects serialization-version mismatches before joblib deserialization.

Input validation checks hashes, schema and column order, row counts, unique row keys, file alignment, membership hashes, missing/non-finite features, binary labels, train/validation key separation, duplicate-group leakage and processed-feature identity/group consistency. `ID`, `SEX` and `MARRIAGE` are prohibited as model features. Invalid or unverifiable inputs fail closed.

## Runtime

Candidate manifests record their training runtime. Recreate the compatible Python 3.11 environment before loading the supplied candidates:

```bash
python3.11 -m venv .venv-validation
. .venv-validation/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-validation.txt
```

The runner checks Python major/minor and NumPy, pandas, scikit-learn and joblib versions (plus XGBoost for XGBoost candidates). A mismatch blocks deserialization. SHA256 verifies the supplied file bytes, not the identity or trustworthiness of the publisher; use trusted artifacts.

## Build and run

After the existing pipeline has emitted the sidecars and candidate artifacts, run:

```bash
PYTHONPATH=src python scripts/create_validation_manifest.py \
  --source-revision "$(git rev-parse HEAD)" \
  --target-description "Default payment next month; 1 means default and 0 means no default." \
  --sidecar-manifest data/processed/validation_sidecars/validation_sidecar_manifest.json \
  --criteria config/validation_criteria.yaml \
  --candidate logistic_regression models/logistic_regression.joblib models/logistic_regression.manifest.json \
  --candidate random_forest models/random_forest.joblib models/random_forest.manifest.json \
  --candidate xgboost models/xgboost.joblib models/xgboost.manifest.json \
  --output reports/independent_validation_manifest.json

PYTHONPATH=src python scripts/run_independent_validation.py \
  --manifest reports/independent_validation_manifest.json \
  --output-dir reports/independent_validation
```

The manifest creator checks file presence, candidate identity and artifact hashes; it does not load models or read data rows. The output directory must be new or empty. Exit 0 means diagnostics completed, not that acceptance criteria passed. Exit 2 means inputs or diagnostics are blocked/incomplete. A non-converged raw calibration regression blocks completion.

## Evidence outputs

`validation_summary.json`; `candidate_metrics.csv` (ROC-AUC, Gini, KS, PR-AUC, Brier, log-loss and diagnostic-cut confusion metrics); `calibration_diagnostics.csv` (raw calibration intercept/slope, optimizer convergence, ECE); `candidate_comparisons.csv`; `data_quality_checks.json`; `validation_checks.json`; and `provenance.json` with input/output hashes and runtime metadata.

Uncertainty uses paired duplicate-group cluster bootstrap CIs; candidate deltas share the same draws. The 0.5 cut is a reporting-only diagnostic, not an operating threshold. Calibration intercept/slope come from a diagnostic regression of outcomes on raw-probability logits; no fitted calibration model is applied or persisted.

## Approved artifact interface trial (29 November 2026)

The sidecar archive SHA256 was `16d5becb2cd61f3465dab719b6f45b59d2d775a78df8a990660045aa615b33ca`; the candidate-model archive SHA256 was `8c55a6120edb20ba06135f20638a72c38d00097556d7d33601daa3e2d4074449`. Only permitted train/validation sidecars and candidate artifacts/manifests were opened. No test-side input, sensitive attribute or saved validation-prediction file was opened.

The real-artifact run stopped before deserialization: this execution container is Python 3.13.5 / scikit-learn 1.8.0, while supplied model manifests record Python 3.11.18 / scikit-learn 1.9.1 and different NumPy, pandas and joblib versions. No real-data metrics are reported. Re-run under the compatible pinned runtime. Synthetic clean-fixture and failure-case regressions are in `tests/unit/test_independent_validation_runner.py`.
