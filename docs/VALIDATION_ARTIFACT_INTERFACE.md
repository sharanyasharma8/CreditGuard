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

The model-development branch proposes one serialized fitted scikit-learn pipeline per model, named `models/{model_name}.joblib`, with `models/{model_name}.manifest.json` alongside it. The model manifest includes the fitted-artifact SHA256, model identity, dependency versions, split hashes, training configuration, recorded CV metrics and an explicit `test_data_accessed: false` declaration.

The training branch also proposes `reports/tables/model_cv_comparison.csv` and `data/processed/validation_predictions.parquet`. The prediction file records model name, validation row key, target label, validation position, raw probability and data/split hashes.

The current training implementation's manifest and prediction schema must be rechecked after its PR is merged. The validator does not assume those proposed files are already present on `main`.

### Calibration

The calibration branch proposes persisted calibration objects and manifests under `models/calibrated/`. The calibration manifest is expected to identify the original model and checksum, the fitted calibrator, validation split hash, validation-prediction checksum, selected threshold and cost weights.

The calibration workflow reads validation predictions and split evidence. It must not read test rows or labels. Calibration artefacts and thresholds must be frozen before any final test run.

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
  "supervisor_authorized": true,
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

This is a proposed validation-owned gate interface, not a claim that the model-development or calibration branches already emit it. The supervisor must record explicit authorization in the freeze manifest and pass the explicit authorization flag to the gate. The gate checks the registered criteria, requires non-null acceptance thresholds and verifies all artifact hashes. Its default mode creates an exclusive `<freeze-manifest>.consumed` marker before returning authorization; a second consuming call is blocked. Read-only preflight is available with `consume_authorization=False` and does not create the marker.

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
  --supervisor-authorized \
  --freeze-manifest models/freeze_manifest.json
```

This command calls the gate with `consume_authorization=False`. It neither consumes the one-time marker nor loads or scores test data. It is not the final evaluation command.

The eventual approved final evaluator must call `authorize_final_test_evaluation(..., consume_authorization=True)` immediately before opening any test-set file, then execute the sole permitted final scoring pass. That evaluator/command has not yet been connected because the independent persisted feature/label/sensitive-attribute export and the final champion/calibrator artifact interface still require integration and review.

## Known blockers

1. PR #7 (data preparation), PR #5 (model development) and PR #4 (calibration) must be reviewed and integrated before their interfaces can be consumed from `main`.
2. Persisted feature, target, sensitive-attribute and duplicate-group datasets must be made available without importing the development package.
3. The serving missing-value policy has not been established. Missingness stress tests remain blocked rather than assuming an imputation rule.
4. The calibration/model branches must agree the final frozen champion and calibrator manifest schema.
5. `config/validation_criteria.yaml` currently contains unresolved acceptance thresholds. The final test gate remains closed until all required values are registered.
6. No final test-set metrics, findings or model-use verdict are generated by this foundation.
