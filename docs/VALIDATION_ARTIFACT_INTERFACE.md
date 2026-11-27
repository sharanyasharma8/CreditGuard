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

### Current PR #4 / PR #5 handoff mismatch

The current PR #4 calibration branch now expects a **signed training-handoff bundle**, not merely a prediction Parquet and split manifest. The required artifact set is exact:

- `predictions`
- `validation_labels`
- `split_manifest`
- `split_indices`
- `cv_metrics`

The supervisor signature and trusted-key store bind the handoff to the exact files, source revision and candidate model/manifest checksums. The validator then compares row-key-aligned prediction labels against a separate canonical validation-label file.

The current PR #5 training writer does not yet produce this entire handoff contract. The remaining mismatches are:

| Contract item | PR #5 training writer | PR #4 calibration reader |
|---|---|---|
| Candidate name in comparison CSV | `model_name` | `model` |
| Mean CV log-loss field | `cv_log_loss_mean` | `cv_neg_log_loss_mean` |
| Prediction provenance hashes | dataset, training split, validation split | additionally requires validation-label, split-manifest and model-manifest SHA256 |
| Canonical row-level validation labels | labels are embedded in prediction rows as `target_label` | separate `validation_labels` artifact with `row_key`, `target_label`, `validation_position` |
| Training handoff | no signed handoff writer found in the PR #5 branch snapshot | requires signed handoff with path/checksum entries for all five artifacts plus signed candidate records |
| Test-unaccessed model-manifest attestation | `test_data_accessed: false` | requires `test_split_accessed: false` |

The prediction key and label field names `row_key` and `target_label` now align with PR #4; they are not currently mismatched. Both branches use `raw_probability`.

The current PR #4 reader expects `model`/ `cv_neg_log_loss_mean` in the summary file and a distinct validation-label artifact. PR #7's split membership file carries source-row index, row key, split and duplicate-group ID, but not the canonical row-level validation labels. Therefore, membership and target-distribution checks alone do not prove each predicted label belongs to its source row.

This is a confirmed source-level integration gap, not a real-data failure. The validation audit records it as MDA-07. The model and calibration owners have been notified; they should agree one canonical producer/consumer contract before real calibration artifacts are generated.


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
2. Persisted feature, target, sensitive-attribute and duplicate-group datasets must be made available without importing the development package.
3. The serving missing-value policy has not been established. Missingness stress tests remain blocked rather than assuming an imputation rule.
4. The calibration/model branches must agree the final frozen champion and calibrator manifest schema.
5. `config/validation_criteria.yaml` currently contains unresolved acceptance thresholds. The final test gate remains closed until all required values are registered.
6. PR #4 / PR #5 field-name mismatch must be reconciled and covered by a synthetic integration contract test.
7. Rowwise persisted validation labels are needed to independently verify every prediction label; a matching target distribution alone is insufficient.
8. No final test-set metrics, findings or model-use verdict are generated by this foundation.
