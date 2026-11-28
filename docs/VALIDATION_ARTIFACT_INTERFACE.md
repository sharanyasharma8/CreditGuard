# Independent Validation Artifact Interface

## Status

The validation package is deliberately independent of `src/development/`, `src/serving/` and `src/monitoring/`. Validation functions accept DataFrames, Series, arrays and explicitly supplied persisted artifact paths. They do not import developer-side preprocessing, training or calibration utilities.

The data, training and calibration implementations are currently available through open upstream pull requests rather than the `main` branch. The files inspected on those branches are interfaces under review, not integrated production contracts.

## Current verified upstream interfaces

### Split manifest

The data-preparation implementation proposes:

- `data/processed/split_manifest.json`
- `data/processed/split_indices.csv`
- `data/processed/split_summary.csv`

The JSON manifest contains a source-dataframe SHA256, seed, requested split shares, source-row membership and membership SHA256 for train, validation and test, duplicate-group policy and duplicate-group overlap assertions. The CSV contains source row index, split name and duplicate group ID.

`validation.data_checks.validate_split_manifest` independently recomputes each split membership hash and checks the manifest's split and duplicate-group declarations. `validate_split_memberships` can also independently check actual in-memory row indices and group IDs supplied by a caller.

### Model training

The model-development branch proposes serialized fitted estimators named `models/{model_name}.joblib`, with `models/{model_name}.manifest.json` alongside them. Logistic-regression and random-forest estimators are preprocessing pipelines; XGBoost is wrapped in a custom `GroupAwareXGBClassifier`. The model manifest includes the fitted-artifact SHA256, model identity, dependency versions, split hashes, training configuration, recorded CV metrics and an explicit `test_data_accessed: false` declaration. The custom XGBoost wrapper creates a portability dependency on the development module; see `reports/model_development_audit.md`.

The training branch also proposes `reports/tables/model_cv_comparison.csv` and `data/processed/validation_predictions.parquet`. Its current prediction writer emits `model_name`, `row_key`, `target_label`, `validation_position`, `raw_probability` and data/split hashes.

The current training implementation's manifest and prediction schema must be reconciled with the calibration reader before integration. The validator does not assume those proposed files are already present on `main`.

### Calibration

The calibration branch proposes persisted calibration objects and manifests under `models/calibrated/`. The calibration manifest is expected to identify the original model and checksum, the fitted calibrator, validation split hash, validation-prediction checksum, selected threshold and cost weights.

The calibration workflow reads validation predictions and split evidence. It must not read test rows or labels. Calibration artefacts and thresholds must be frozen before any final test run.

### Frozen training artifact snapshot (run 46069817208)

The independent review consumed the frozen training artifact from run 46069817208 (artifact ID 15234114129) and the Data Engineering split artifact from run 46134112503 (artifact ID 15258679325). The training manifest and prediction columns were inspected directly. The training manifest uses the canonical safety attestation `test_data_accessed: false`; validation does not expect an alternate field name.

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
| Target labels | `row_key,target` | Training labels are not yet persisted; validation labels already exist |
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

**Current delivery state:** the latest Data Engineering artifact (run 46134112503) contains the split manifest, split indices, validation labels, split summary, duplicate-group audit and seed diagnostics. Its split-index file already provides validation group IDs, which supports the group bootstrap. It does not contain either feature matrix, a row-level training-label file or separately keyed SEX/MARRIAGE sidecars. AGE is in the absent feature matrix. Consequently, fairness, the independent Logistic Regression challenger and feature-based explainability remain blocked until the owner supplies and approves these sidecars. The validation package does not synthesize missing data or read test-split contents to fill the gap.

The split manifest and split-index artifacts must still preserve train/validation/test membership and group isolation. Test feature, label and prediction sidecars must not be supplied to this pre-test validation runner.

## Required persisted data contract for independent analysis

The current data-preparation handoff exposes a `DataSplits` Python object on its development branch, but the validation package must not import that object or its implementation. Before full model validation can run independently, persist a stable validation data export containing:

- Ordered predictive feature columns, using the documented model input names.
- Target labels.
- Sensitive attributes in separate columns or a separate aligned file.
- Original source-row index for every observation.
- Duplicate feature-group ID for every observation.
- A SHA256 that ties the export to the split manifest.

The export must include train and validation data for development-side challenge and sensitivity tests. Test observations must remain inaccessible to the validation runner until the final gate is satisfied. The export interface and serialization format must be agreed with the data owner before implementation; this document does not assert that those files already exist.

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

The eventual approved final evaluator must call `authorize_final_test_evaluation(..., consume_authorization=True)` immediately before opening any test-set file, then execute the sole permitted final scoring pass. That evaluator/command has not yet been connected because the independent persisted feature/label/sensitive-attribute export and the final champion/calibrator artifact interface still require integration and review.

## Known blockers

1. PR #7 (data preparation), PR #5 (model development) and PR #4 (calibration) must be reviewed and integrated before their interfaces can be consumed from `main`.
2. Persisted train/validation feature sidecars, training labels and separately keyed SEX/MARRIAGE values must be made available without importing the development package. Validation duplicate-group membership is already available in `split_indices.csv`; a row-keyed training group export is still needed for any training-side analysis.
3. The serving missing-value policy has not been established. Missingness stress tests remain blocked rather than assuming an imputation rule.
4. The calibration/model branches must agree the final frozen champion and calibrator manifest schema.
5. `config/validation_criteria.yaml` currently contains unresolved acceptance thresholds. The final test gate remains closed until all required values are registered.
6. The prediction/comparison field names and model-manifest safety attestation now match the frozen training output (`model_name`, `cv_log_loss_mean`, `row_key`, `target_label`, `test_data_accessed: false`). The calibration owner still controls the separate signed-handoff approval gate.
7. The canonical validation label artifact is now present and each prediction label is checked by row key. A separate row-keyed training-label export is still needed for the independent Logistic Regression challenger.
8. No final test-set metrics, findings or model-use verdict are generated by this foundation.
