# Independent Validation Artifact Interface

## Status

The validation package is deliberately independent of `src/development/`, `src/serving/` and `src/monitoring/`. Validation functions accept DataFrames, Series, arrays and explicitly supplied persisted artifact paths. They do not import developer-side preprocessing, training or calibration utilities.

The integrated implementation baseline is `release/creditguard-integrated`. The default branch `main` is the public landing page and is not identical to the integrated release. Always identify the exact release commit and workflow evidence when describing an implementation; neither branch represents an approved model for institutional lending use.

## Current verified upstream interfaces

### Split manifest

The data-preparation implementation proposes:

- `data/processed/split_manifest.json`
- `data/processed/split_indices.csv`
- `data/processed/split_summary.csv`

The shareable JSON manifest contains the source-dataframe SHA256, seed, requested split shares, duplicate-group policy and overlap assertions. Train/validation entries carry row-level lineage and membership hashes; the final-test entry is limited to row count, requested/actual share, an opaque membership SHA256 and an outcome-summary-withheld flag. The shareable split-index CSV contains train/validation rows only; it does not export final-test row indices, row keys or duplicate-group identifiers.

`validation.data_checks.validate_split_manifest` independently recomputes each split membership hash and checks the manifest's split and duplicate-group declarations. `validate_split_memberships` can also independently check actual in-memory row indices and group IDs supplied by a caller.

### Model training

The controlled training artifact exports fitted estimators as `models/{model_name}.joblib`, with `models/{model_name}.manifest.json` alongside them. Logistic Regression and Random Forest are fitted sklearn pipelines. XGBoost uses `GroupAwareXGBClassifier` only during training; `_portable_inference_estimator` exports its already-fitted preprocessor and XGBClassifier as a standard sklearn `Pipeline` with steps `preprocessor` and `model`. The serialized XGBoost artifact therefore does not require importing `development.train`. This was verified against controlled training run 46134589735 / artifact 15260620104 and paired clean-process verification run 46135028121 / artifact 15260038480. The model manifest records fitted-artifact SHA256, model identity, dependency versions, split hashes, training configuration, CV metrics and `test_data_accessed: false`. The current model branch still requires its own exact-head CI and release review; see the dated update in `reports/model_development_audit.md`.

The controlled training implementation writes `reports/tables/model_cv_comparison.csv` and `data/processed/validation_predictions.parquet`. The frozen training artifact and clean-process verifier are documented in the model inventory and validation report. The prediction export is validation-only and is bound to the controlled data/split provenance.

The current training implementation's manifest and prediction schema must be reconciled with the calibration reader before integration. The validator does not assume those proposed files are already present on `main`.

### Calibration

The calibration branch proposes persisted calibration objects and manifests under `models/calibrated/`. The calibration manifest is expected to identify the original model and checksum, the fitted calibrator, validation split hash, validation-prediction checksum, selected threshold and cost weights.

The calibration workflow reads validation predictions and split evidence. It must not read test rows or labels. Calibration artefacts and thresholds must be frozen before any final test run.

### Historical frozen training artifact snapshot (run 46069817208)

This is an earlier, superseded snapshot retained for audit traceability: training run 46069817208 (artifact ID 15234114129) and Data Engineering artifact 15258679325. Do not treat its files or downstream metrics as the current controlled handoff. The current controlled training and data-sidecar artifact identities are recorded below. The canonical model safety field remains `test_data_accessed: false`.

The persisted training comparison CSV uses `model_name`, `status`, `cv_log_loss_mean` and `cv_roc_auc_mean` (plus fold counts, standard deviations, and provenance columns). The validation prediction Parquet contains exactly:

- `model_name`
- `row_key` — canonical UCI row key copied from `row_keys_validation`
- `target_label`
- `validation_position` — zero-based frozen validation position
- `raw_probability`
- `dataset_sha256`
- `training_split_sha256`
- `validation_split_sha256`

The canonical validation label file contains exactly `row_key,target`. The Data Engineering split-index CSV contains `source_row_index,row_key,split,duplicate_group_id`. The validation review joins by `row_key`, checks every prediction's `target_label` against canonical `target`, and checks row-key/position order against the split manifest. The split-index source-index mapping is an independent membership check; it is not used to translate prediction keys.

The completed follow-on group bootstrap used only the frozen validation predictions, validation labels and validation duplicate-group IDs from those two artifacts. It did not deserialize fitted model objects, repeat the raw performance review or open test outcomes.

## Required persisted data contract for independent analysis

The data-preparation implementation exposes features, labels, sensitive attributes and duplicate-group IDs in its in-memory `DataSplits` interface. Independent validation cannot import or rely on that Python object. For each of the **training** and **validation** splits, Data Engineering should persist these four row-keyed sidecars:

| Sidecar | Exact columns | Notes |
|---|---|---|
| Predictive features | `row_key` followed by the 21 model features in canonical order | Keep AGE here; exclude ID, SEX and MARRIAGE |
| Target labels | `row_key,target` | Both train and validation labels are persisted as row-keyed sidecars |
| Sensitive attributes | `row_key,SEX,MARRIAGE` | Do not join these fields into the predictive feature matrix |
| Duplicate groups | `row_key,duplicate_group_id` | Values must match split-index group membership |

The 21 feature columns, in order, are:

```text
LIMIT_BAL, EDUCATION, AGE,
PAY_1, PAY_2, PAY_3, PAY_4, PAY_5, PAY_6,
BILL_AMT1, BILL_AMT2, BILL_AMT3, BILL_AMT4, BILL_AMT5, BILL_AMT6,
PAY_AMT1, PAY_AMT2, PAY_AMT3, PAY_AMT4, PAY_AMT5, PAY_AMT6
```

The feature, label, sensitive and group files may be shuffled independently, but every file must contain exactly the canonical row-key membership for its split. Validation aligns by key into the frozen split-manifest order; it rejects missing, extra, duplicate or non-canonical row keys. Predictive feature column order is exact and is not inferred. Target labels must be complete binary values; SEX/MARRIAGE values and features must be finite and non-missing; duplicate-group IDs must be complete and non-blank.

A per-split sidecar manifest must bind the exact four project-relative file paths to their SHA256 digests and repeat all three provenance digests: `dataset_sha256`, `training_split_sha256` and `validation_split_sha256`. Validation checks file hashes before parsing, then compares the provenance digests with the reviewed dataset/split manifest and model/prediction provenance. The independent implementation is `validation.sidecars.verify_sidecar_artifact_hashes` plus `validation.sidecars.validate_split_sidecars`; it does not import `src/development`.

**Current delivery state (verified 2026-11-28):** Data Engineering run 46147611839 / artifact 15264840781 (archive SHA256 `16d5becb2cd61f3465dab719b6f45b59d2d775a78df8a990660045aa615b33ca`) supplies all eight train/validation sidecars: feature matrix, target labels, SEX/MARRIAGE attributes and duplicate-group IDs for both partitions. Training exports contain 18,000 rows; validation exports contain 6,000 rows. The sidecar manifest binds every file digest to dataset SHA256 `e0950b3b66ead082139f09b01deddf92900bcd0486562bfe01f06cf9a88162f2`, training membership SHA256 `cd6ce7af97867230e4e6754a2f422ceaa44785642c867deb66911056fb61d5b8` and validation membership SHA256 `c45be8fe273c8d300d2d454a888b8a53cd285302b464ef3eb7bc7b1be2116b1b`. All eight file hashes and row-key alignments were independently recomputed and matched the manifest. The sidecar artifact does not export test features, test labels, test-sensitive attributes or test predictions; it records `test_data_exported: false`. The training artifact separately records `test_data_accessed: false`. Fairness, sensitivity and explainability can now be calculated on frozen validation predictions and fitted candidate artifacts. The core independent no-refit assessment did not fit a challenger. A separately scoped, training-only statsmodels Logistic Regression comparator was fitted and evaluated on validation rows in the conceptual-challenge workstream; its provenance is documented in `reports/conceptual_challenge_integration.md`.

The split manifest and split-index artifacts must still preserve train/validation/test membership and group isolation. Test feature, label and prediction sidecars must not be supplied to this pre-test validation runner.

## Required persisted data contract for independent analysis

The current Data Engineering artifact implements this export independently of the in-memory `DataSplits` object. It supplies train and validation sidecars under `data/processed/validation_sidecars/`: `train_features.csv`, `train_labels.csv`, `train_sensitive_attributes.csv`, `train_duplicate_groups.csv`, and their four `validation_*` counterparts, bound by `validation_sidecar_manifest.json`. Each file is row-keyed and is independently hash-checked and aligned to the split-manifest order by `validation.sidecars.validate_split_sidecars`. Test-side sidecars are intentionally absent. This satisfies the persisted input contract for training-side integrity checks and validation-only diagnostics; it does not authorize final-test access.

## Champion freeze manifest required by the test gate

The fail-closed gate in `validation.gates.authorize_final_test_evaluation` expects a JSON freeze manifest with these fields:

```json
{
  "champion_name": "registered model identifier",
  "champion_frozen": true,
  "test_evaluation_consumed": false,
  "threshold": 0.42,
  "criteria_sha256": "sha256 of config/validation_criteria.yaml",
  "champion_artifact": {
    "path": "models/champion.joblib",
    "sha256": "sha256 of the champion artifact"
  },
  "calibrator_artifact": {
    "path": "models/calibrated/champion_calibrator.joblib",
    "sha256": "sha256 of the calibrator artifact"
  },
  "model_manifest": {
    "path": "models/champion.manifest.json",
    "sha256": "sha256 of the champion model manifest"
  }
}
```

This is a proposed validation-owned gate interface, not a claim that the model-development or calibration branches already emit it. The supervisor must issue a separate HMAC-signed authorization JSON record; a caller-supplied boolean or an unsigned field in the freeze manifest is not accepted. The record contains project (`creditguard`), unique authorization ID, approver label, approval and expiry timestamps, frozen champion name and threshold, criteria SHA256 and freeze-manifest SHA256. The gate verifies the signature with `CREDITGUARD_SUPERVISOR_AUTH_KEY`, a secret provisioned outside Git and configuration in a supervisor-controlled environment. The key must be at least 32 bytes. The supervisor, not the validation workstream, owns key issuance and storage.

The gate checks registered criteria, requires non-null acceptance thresholds, verifies every frozen artifact checksum and binds the supervisor authorization to the exact freeze and criteria content. Its default mode creates an exclusive `<freeze-manifest>.consumed` marker before returning authorization; a second consuming call is blocked. Read-only preflight is available with `consume_authorization=False` and does not create the marker. The gate never opens test data.

The local marker is not a tamper-proof central ledger and can be removed by an operator with write access. Before final evaluation, the supervisor must control the evaluator and preserve authorization/consumption evidence in a durable append-only or otherwise access-controlled record. This operational control remains outside the validation package.

## Current command

Run the current preflight from the repository root:

```bash
PYTHONPATH=src python scripts/run_validation.py
```

This checks split-manifest and available model-artifact integrity only. It does not load source data, model predictions or test observations. If upstream artefacts are absent it reports them as unavailable rather than claiming validation is complete.

The current CLI can perform a **read-only eligibility preflight** after the supervisor has supplied the required authorization evidence:

```bash
PYTHONPATH=src python scripts/run_validation.py \
  --check-final-test-gate \
  --freeze-manifest models/freeze_manifest.json \
  --authorization-record models/supervisor_authorization.json
```

This command calls the gate with `consume_authorization=False`. It neither consumes the one-time marker nor loads or scores test data. It is not the final evaluation command.

The eventual approved final evaluator must call `authorize_final_test_evaluation(..., consume_authorization=True)` immediately before opening any test-set file, then execute the sole permitted final scoring pass. That evaluator/command has not been connected. The persisted train/validation sidecars are now available, but the champion/calibrator interface, supervisor-signed authorization, frozen criteria and approved evaluator remain external dependencies.

## Known blockers

1. The data and model artifacts remain branch/workflow artifacts; PR #7 and PR #5 still require their own review/integration before those producer interfaces are available from `main`.
2. The train/validation feature, label, sensitive-attribute and duplicate-group sidecars are delivered in Data Engineering artifact 15264840781 and their hashes/keys match the controlled split.
3. The XGBoost portable-pipeline export is verified for the controlled frozen artifact; the serving dependency-version compatibility gap still requires the serving owner to verify the exact runtime.
4. The serving missing-value policy has not been established. Missingness stress tests remain blocked rather than assuming an imputation rule.
5. The calibration/model branches must agree and integrate the final frozen champion/calibrator artifact and signed-handoff schema.
6. `config/validation_criteria.yaml` still contains unresolved acceptance thresholds. The final-test gate remains closed until all required values are registered and supervisor authorization is supplied.
7. Prediction, label, split-index and model-manifest provenance is checked by the independent verifier; the controlled validation-label file is independently joined by `row_key`.
8. The independent validation pass does not fit a challenger or change candidate models. Calibration, threshold selection, champion selection, serving approval and final-test evaluation remain unperformed.


## Supplemental conceptual-challenge fit boundary

The statement above that the independent validation pass does not fit a challenger describes the core no-refit artifact-validation/diagnostic path. It must not be generalized to the separate task-scoped conceptual-challenge conceptual-challenge execution. PR #45 explicitly included an independently preprocessed statsmodels Logistic Regression challenger, which was fitted on the 18,000-row training sidecar and scored on the 6,000-row validation sidecar; the exact execution is documented in [the conceptual-challenge integration report](../reports/conceptual_challenge_integration.md).

This supplemental fit used only training rows to derive preprocessing and coefficients; validation data were used only for scoring. It did not modify the frozen development candidates and did not authorize tuning, calibration, threshold selection, champion selection, final-test access or serving approval. The core no-refit refresh remains a separate run and its no-fit statement remains accurate. **Model use remains NOT APPROVED FOR REAL LENDING USE.**
