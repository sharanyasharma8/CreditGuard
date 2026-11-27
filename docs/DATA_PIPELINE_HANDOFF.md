# CreditGuard Data Pipeline Handoff

**Branch:** `phase1/data-engineering`
**Pull request:** [#7](https://github.com/sharanyasharma8/CreditGuard/pull/7)

## Entry point and model-development contract

Use the repository-root command (after the official data acquisition step):

```python
from development.data import load_and_split_data

splits = load_and_split_data()
```

This loads and validates the official source workbook, applies the documented transformations, allocates complete feature groups to the configured splits and persists the evidence under `data/processed/`.

The 21 model columns are fixed in this order:

```text
LIMIT_BAL, EDUCATION, AGE,
PAY_1, PAY_2, PAY_3, PAY_4, PAY_5, PAY_6,
BILL_AMT1, BILL_AMT2, BILL_AMT3, BILL_AMT4, BILL_AMT5, BILL_AMT6,
PAY_AMT1, PAY_AMT2, PAY_AMT3, PAY_AMT4, PAY_AMT5, PAY_AMT6
```

The downstream `DataSplits` contract exposes:
- `X_train`, `X_validation`, `X_test`
- `y_train`, `y_validation` (there is deliberately no `y_test` attribute)
- `sensitive_train`, `sensitive_validation`, `sensitive_test`
- `row_keys_train`, `row_keys_validation`, `row_keys_test`
- `duplicate_group_ids_train`, `duplicate_group_ids_validation`, `duplicate_group_ids_test`
- `indices`, `hashes`, `summary`, `duplicate_summary`
- paths to the split manifest, split indices, validation labels, duplicate-group audit and seed diagnostics

All metadata series preserve the same source-row index as their corresponding features. Use the supplied group IDs and row keys; downstream code should not recompute either.

`PreparedDataset` is an intermediate used by `create_data_splits`; it holds the full target series in memory so the allocator can stratify all three partitions. It is not the model-development interface. Use `load_and_split_data()` and pass only the returned train/validation fields to model fitting and calibration.

## Stable row keys and validation labels

The canonical row key is `uci-` followed by the source ID zero-padded to five digits (for example, `uci-00001`). It is metadata only and is never included in `X`.

`data/processed/validation_labels.csv` contains exactly:
- `row_key`
- `target`

It has one row for every validation observation, sorted by `row_key`. The SHA256, row count and column names are recorded in `split_manifest.json`. Join candidate predictions on `row_key`, not row order:

```python
import pandas as pd

labels = pd.read_csv(splits.validation_labels_path)
scored = predictions.merge(
    labels, on="row_key", how="left", validate="one_to_one"
)
if scored["target"].isna().any():
    raise ValueError("Prediction rows do not match the validation-label evidence")
```

No test-label file is written or uploaded, and `DataSplits` does not expose `y_test`. Test row keys, feature rows and non-label metadata are available for controlled future work. Aggregate test counts/rates remain in the split summary only to evidence stratification; they are not row-level test-label evidence. A separately approved release mechanism is required before a final test-label evaluation.

## Preprocessing and source lineage

- ID is excluded from model features; SEX and MARRIAGE are kept in separate aligned subgroup frames.
- AGE and EDUCATION remain model features.
- PAY_0 is renamed to PAY_1 on a working copy only. The raw workbook is not modified.
- EDUCATION values 0, 5 and 6 are mapped to 4; MARRIAGE value 0 is mapped to 3. Original counts are in the manifest.
- PAY status codes -2, -1 and 0 are preserved. Their undocumented meanings remain assumptions; they are not treated as literal month counts.
- Negative BILL_AMT and PAY_AMT values are preserved. Negative bill row counts are recorded by column.
- No observation-date variable is present, so there is no out-of-time split.
- No rows are removed. Duplicate groups are hashed from all 21 final processed model features after recoding and column mapping. ID, target, SEX and MARRIAGE are excluded. Groups with mixed target labels are retained and kept intact.

## Duplicate-group allocation and diagnostics

The allocator processes conflicting-label groups first, then repeated single-label groups, then singleton rows. It assigns each complete feature group to exactly one partition and minimizes per-class count deviation from the requested 60/20/20 proportions. The score uses a common scale for each class across all three partitions; it does not normalize by the smaller validation/test target counts. No separate group-count balancing objective is imposed.

The configured seed from `params.yaml` (42) determines the production split. A diagnostic run also evaluates seeds 0, 1, 7, 21, 42, 84 and 123 without changing the configured split. The per-seed output is evidence of sensitivity, not a search for a more attractive split.

`duplicate_group_audit.csv` lists each repeated feature group, its split, size and allocation shares. For test groups, the row-level target-conflict flag is withheld. `split_summary.csv` and the manifest provide aggregate per-split row counts, default rates, repeated-group counts, group-size distributions and conflict counts.

## Persisted artifacts

All outputs are regenerated by the CI workflow and saved in the `creditguard-data-eda` artifact:

| File | Purpose |
|---|---|
| `split_manifest.json` | Source-data hash, row-key hash, feature key definition, transformation counts, split seed, membership hashes, label-file hash, per-split target distributions and allocation flags |
| `split_indices.csv` | Source-row index, `row_key`, split name and processed-feature `duplicate_group_id` for every row |
| `split_summary.csv` | Split counts, class proportions, deviations, repeated-group allocation, size distribution and conflicts |
| `validation_labels.csv` | Canonical row-keyed validation targets only |
| `duplicate_group_audit.csv` | One row per repeated feature group; no target counts for test groups |
| `seed_split_diagnostics.csv` | Same group and stratification measures across diagnostic seeds |

The raw workbook is not included in the artifact or Git. The workflow acquires it, verifies its published checksum through the existing acquisition step, then generates the evidence.

## Feature preprocessing

The factories in `development.features` return unfitted scikit-learn objects. Fit only on `X_train` and `y_train`, then reuse the fitted pipeline for validation:

```python
from development.features import build_model_pipeline
from sklearn.linear_model import LogisticRegression

pipeline = build_model_pipeline(
    "logistic_regression",
    LogisticRegression(max_iter=1000, random_state=42),
)
pipeline.fit(splits.X_train, splits.y_train)
validation_scores = pipeline.predict_proba(splits.X_validation)[:, 1]
```

| Factory | Behaviour |
|---|---|
| `build_preprocessor("logistic_regression")` | Scales numeric features and one-hot encodes EDUCATION with unseen-category handling |
| `build_preprocessor("random_forest")` | Passes all 21 columns through without scaling |
| `build_preprocessor("xgboost")` | Passes all 21 columns through without scaling |
| `build_feature_pipeline(name)` | Preprocessing-only pipeline |
| `build_model_pipeline(name, estimator)` | Preprocessing plus estimator |
| `transformed_feature_names(fitted_pipeline)` | Names transformed columns from a fitted pipeline |

## Verification and known limitations

The CI workflow runs Ruff, the full offline test suite, official UCI acquisition, EDA generation, the real-data preparation and multi-seed diagnostics, notebook execution, then uploads the evidence artifact. Current results are recorded in the development log and PR after the corrected workflow completes.

The group allocator is a deterministic greedy heuristic, not a proof of globally optimal stratification. Whole-group constraints can make exact split shares or class counts impossible for some datasets. The pipeline reports deviations and seed sensitivity rather than splitting duplicate groups or dropping conflicting rows.

Model fitting, tuning, calibration, independent validation, serving and deployment remain outside this data workstream. Independent validation must retain its separate implementation and must not import the development package.
