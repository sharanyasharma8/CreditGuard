# Portable model artifact contract

## Status and design

The XGBoost training estimator is `development.train.GroupAwareXGBClassifier`. It exists only to execute nested, group-isolated early stopping and the final training-split refit. Serializing that wrapper with joblib would record the import path `development.train.GroupAwareXGBClassifier`; a serving image that intentionally excludes `src/development` could not unpickle it.

The training exporter avoids that dependency without changing the fitted model:

1. Fit the group-aware wrapper, including its inner early-stopping split, fitted preprocessor and final XGBoost classifier.
2. Extract the already-fitted `preprocessor_` and `model_` components.
3. Place those exact fitted objects into a standard `sklearn.pipeline.Pipeline` with steps `preprocessor` and `model`.
4. Serialize that inference-only pipeline. The wrapper is not part of the serialized XGBoost artifact.

Logistic Regression and Random Forest already use the same two-step fitted pipeline structure. All three stored candidate artifacts therefore expose the same `predict_proba` interface, retain fitted preprocessing, and use the same canonical input column order. The transformation and fitted estimator are preserved; no preprocessing is refit for export.

## Manifest contract

Each `models/{model_name}.manifest.json` is checksum-bound to `models/{model_name}.joblib`. The portable inference contract fields are:

| Field | Required meaning |
|---|---|
| `model_name` | Exact candidate identifier: `logistic_regression`, `random_forest` or `xgboost` |
| `model_version` | Project model version; frozen run uses `0.1.0` |
| `artifact_filename` | Exact candidate joblib filename |
| `artifact_sha256` | SHA256 of the serialized artifact bytes |
| `artifact_format` | `sklearn.pipeline.Pipeline` |
| `artifact_steps` | Exactly `["preprocessor", "model"]` |
| `feature_names_and_order` | Exact canonical 21-feature list below |
| `excluded_columns` | Explicit exclusion of `ID`, `SEX`, `MARRIAGE` |
| `sensitive_attributes_excluded` | Explicit exclusion of `SEX` and `MARRIAGE` from model inputs |
| `source_git_commit` | Local integration commit used by the model/data workflow |
| `dependency_versions` | Training package versions needed to reproduce the joblib environment |
| `dataset_sha256`, `training_split_sha256`, `validation_split_sha256` | Source and split provenance |
| `test_data_accessed` | Must be exactly `false` |
| `validation_used_for_search` | Must be exactly `false` |

The canonical feature order is:

`LIMIT_BAL, EDUCATION, AGE, PAY_1, PAY_2, PAY_3, PAY_4, PAY_5, PAY_6, BILL_AMT1, BILL_AMT2, BILL_AMT3, BILL_AMT4, BILL_AMT5, BILL_AMT6, PAY_AMT1, PAY_AMT2, PAY_AMT3, PAY_AMT4, PAY_AMT5, PAY_AMT6`.

The API must pass observations in this order. The persisted pipeline includes preprocessing fitted only on training rows. Validation features are used for the raw prediction export and parity checks, not model search or fitting. No test labels or metrics are part of this artifact contract.

## Frozen real-data artifact evidence

The controlled model evidence is not a new training run:

- Training workflow: [46134589735](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46134589735)
- Training artifact: `15260620104`, `creditguard-real-data-model-training`
- Training archive SHA256: `8c55a6120edb20ba06135f20638a72c38d00097556d7d33601daa3e2d4074449`
- Model source branch revision: `db0e12a2dc0d18d7a3befe2028992bbcc001ecd5`
- Data-preparation branch revision: `28c066294de346c32a53f8ac425fa7f2159f3d7d`
- Local integration revision recorded in all candidate manifests: `c79791388979f8f40d2722ea1ceb697cca012278`

The manifest and model artifact hashes in that frozen archive are:

| Candidate | Model artifact SHA256 | Manifest SHA256 |
|---|---|---|
| `logistic_regression` | `aeed79ba3d1c6683494fcab68e4b83781b1669d13f194eaed6000205c0b6d9cd` | `f08e8af804b1b5b7750f69dabe8a81eaa645c99f71e49a9332d4526affbf2538` |
| `random_forest` | `cc480384984b7ae739e1763260eeea3056bbdcf7a61a7dac45ff97eaff0eff82` | `38f465197395fd74ea65bc96fc11062eda90175a9ca1c1efff92c35f961912f8` |
| `xgboost` | `448033486bc968cd60498acad9002e3db6be9ba30c6efa771734fed65f3e0b7e` | `79437d2c3be214879b28454f599b2a142c109aec02dd539cde38fa24d533d0dc` |

The paired clean verifier is [run 46135028121](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46135028121), artifact `15260038480`, archive SHA256 `0a85e55c22e656149c997f83fb572b0d88a5d3ec374316d1b7704cebe9c5d52e`. It recreated the data split, checked the three model and manifest hashes, and loaded each candidate in a separate clean Python process with `development` imports explicitly blocked. It reproduced all 6,000 frozen validation predictions for each candidate. The verifier used Python 3.11.18 with NumPy 2.4.6, pandas 3.1.1, scikit-learn 1.9.1, XGBoost 3.2.0, joblib 1.6.0 and PyArrow 26.0.1. The verifier did not train, calibrate, select a champion, or access test labels or metrics.

## Producer-to-serving integration evidence

PR #5 now tests the producer side of the contract for all three candidates: the bytes written by `train_models()` are a standard two-step sklearn Pipeline with the exact manifest bindings, and an isolated subprocess loads the XGBoost export with development imports blocked. The frozen real-data artifact has a separate clean verifier with the same development-import prohibition and 6,000-row validation prediction parity for each candidate.

The serving consumer side is covered by the existing synthetic file-backed API integration test on [PR #15](https://github.com/sharanyasharma8/CreditGuard/pull/15). That test uses a standard sklearn Pipeline, the serving `load_model_bundle()`, portable calibration JSON and the single/batch FastAPI routes, with checksum/manifest/approval failures. It is intentionally a serving-side fixture and does not invoke PR #5's `_portable_inference_estimator()`. Consequently these are complementary producer and consumer tests, **not yet one combined producer-helper-to-serving-loader test in a single workflow**. PR #5, PR #10 and PR #15 remain separate, open workstreams; cross-PR compatibility is not considered integrated until the serving dependency versions are aligned and a combined CI check runs on the merged release tree. Do not count the separate synthetic tests as evidence that the frozen real-data artifact has run under PR #10's current dependency pins.

## Serving runtime compatibility gate

The stored joblib format is pickle-based. scikit-learn documents that loading models with a different scikit-learn version is unsupported and recommends using the same dependency versions in training and production: [model persistence and version compatibility](https://scikit-learn.org/stable/model_persistence).

At the time of this handoff, PR #10's `requirements-serve.txt` pins scikit-learn 1.5.2, XGBoost 2.1.3, NumPy 1.26.4, pandas 2.2.3 and joblib 1.4.2, whereas the frozen training manifests record scikit-learn 1.9.1, XGBoost 3.2.0, NumPy 2.4.6, pandas 3.1.1 and joblib 1.6.0. This is a real version skew. The clean verifier proves loading and parity in the training runtime; it does **not** prove supported joblib compatibility in PR #10's currently pinned serving runtime.

Before declaring the frozen real artifacts ready for serving, Account 4 must align the serving runtime with the recorded model dependency versions (or the project must adopt a new, version-independent export and re-verify it). Do not suppress version warnings or claim compatibility based solely on a load that happens to work. The serving loader must continue to fail closed when the calibration manifest is missing or not separately approved.

## Reproduction commands

Fast, non-training model checks:

```bash
python -m pip install -r requirements-dev.txt
ruff check src/development/train.py scripts/train_models.py tests/unit/test_training.py tests/unit/test_experiment_tracking.py
pytest -q tests/unit/test_training.py tests/unit/test_experiment_tracking.py
```

The controlled full-data training and clean-artifact verifier are GitHub Actions workflows. Full real-data training is manual (`workflow_dispatch`) and must not be re-run just to repeat portability checks. Use the exact frozen run and artifact above. The model unit tests use synthetic grouped data; the clean verifier uses the frozen training/validation split and explicitly avoids the test outcomes.

## Release and approval boundary

The artifact portability fix is an engineering property, not a champion or release approval. All three candidate manifests preserve `test_data_accessed: false` and `validation_used_for_search: false`. No candidate is selected here. Calibration, calibration method, threshold, risk bands, model serving approval and production use remain separate decisions. The current supervisor approval is limited to independent validation, not calibration, threshold, champion or serving approval.
