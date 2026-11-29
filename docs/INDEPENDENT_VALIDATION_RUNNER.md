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

## Verified real-data execution (29 November 2026)

The frozen training artifact was retrieved from successful workflow run `46134589735`, artifact `15260620104` (`creditguard-real-data-model-training`; archive SHA256 `8c55a6120edb20ba06135f20638a72c38d00097556d7d33601daa3e2d4074449`). The approved data package was retrieved from successful workflow run `46147611839`, artifact `15264840781` (`creditguard-data-eda`; archive SHA256 `16d5becb2cd61f3465dab719b6f45b59d2d775a78df8a990660045aa615b33ca`). The CI job verified both run identities, branch/revision, artifact names, SHA256 digests and expiry state before download.

Only 13 allow-listed files were extracted: three frozen model artifacts, their three model manifests, six row-keyed train/validation sidecars and the sidecar manifest. Sensitive-attribute sidecars, saved validation predictions, split-index files and any final-test inputs were not extracted or read. The model and dataset archive hashes and per-file hashes are preserved in `approved_input_archives.json`.

The actual independent runner completed in the recorded runtime: Python 3.11.18, NumPy 2.4.6, pandas 3.1.1, scikit-learn 1.9.1, SciPy 1.17.1, statsmodels 0.15.0 and joblib 1.6.0. The source dataset SHA256 was `e0950b3b66ead082139f09b01deddf92900bcd0486562bfe01f06cf9a88162f2`. The run covered 18,000 training rows and 6,000 validation rows with 21 features; no feature/target missingness or non-finite feature values were found. The validation default rate was 22.12%.

| Candidate | ROC-AUC (95% cluster-bootstrap CI) | PR-AUC | Brier | Log loss | Raw calibration slope | ECE |
|---|---:|---:|---:|---:|---:|---:|
| Logistic regression | 0.7162 (0.6979–0.7342) | 0.4976 | 0.1457 | 0.4681 | 0.9697 | 0.0603 |
| Random forest | 0.7836 (0.7681–0.7982) | 0.5504 | 0.1345 | 0.4282 | 1.0094 | 0.0129 |
| XGBoost | 0.7884 (0.7732–0.8027) | 0.5567 | 0.1332 | 0.4249 | 1.0157 | 0.0123 |

All three raw calibration regressions converged. Candidate comparisons used paired duplicate-group cluster bootstrap with 1,000 valid draws and 95% intervals. The random-forest minus XGBoost ROC-AUC difference is 0.00484 in favour of XGBoost, with the corresponding paired interval for random forest minus XGBoost of -0.00997 to 0.00062; the interval includes zero. These are descriptive validation results, not a candidate-selection conclusion. The 0.5 classification cut is a reporting-only diagnostic and is not an operating-threshold recommendation.

All 13 validation checks passed (12 PASS plus final-test access recorded as NOT_ACCESSED). The run explicitly records `test_data_loaded=false`, `sensitive_attribute_files_read=false`, `candidate_selection_performed=false`, `production_champion_selected=false`, `calibrator_fitted=false`, `operating_threshold_changed=false` and `acceptance_checks_evaluated=false`. Registered criteria remain status `draft`; no acceptance gate or champion rule was applied.

Exact-head CI run [46263129020](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46263129020) completed successfully on commit `e2da4982452cead08ae35115f00a2f9e5047bdf8`. Ruff and compile checks passed, 14 focused independent-validation/archive-safety tests passed, the full repository suite passed (48 tests), UCI data acquisition and EDA generation/notebook execution passed, and the real-data diagnostics and governance assertions passed. The uploaded real-data evidence artifact is `15310144402` (`creditguard-independent-validation-real-data-46263129020`; ZIP SHA256 `8bc927d3bce27aaf97fe29ee44c69b3d5dadbea70fc103c05ef2c1b4e49351c4`; 30-day retention from 29 November 2026).

Synthetic clean-fixture and failure-case regressions remain in `tests/unit/test_independent_validation_runner.py`; archive allow-list and checksum-failure regressions are in `tests/unit/test_validation_input_archive.py`.
