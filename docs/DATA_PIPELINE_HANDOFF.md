# CreditGuard Data Pipeline Handoff

**Feature branch:** `phase1/data-engineering`

## Entry points

The end-to-end interface is:

```python
from development.data import load_and_split_data

splits = load_and_split_data()
```

It reads paths, split fractions and the random seed from `params.yaml`, calls the existing shared XLS loader, prepares a working copy and persists split evidence.

For callers that already hold a DataFrame:

```python
from development.data import prepare_dataset, create_data_splits

prepared = prepare_dataset(raw_dataframe)
splits = create_data_splits(prepared)
```

Preparation does not mutate its input or write to the raw-data path.

## Model input contract

The 21 predictive features are always in this order:

```text
LIMIT_BAL, EDUCATION, AGE,
PAY_1, PAY_2, PAY_3, PAY_4, PAY_5, PAY_6,
BILL_AMT1, BILL_AMT2, BILL_AMT3, BILL_AMT4, BILL_AMT5, BILL_AMT6,
PAY_AMT1, PAY_AMT2, PAY_AMT3, PAY_AMT4, PAY_AMT5, PAY_AMT6
```

The target is `default payment next month`, exposed as `y_train`, `y_validation` and `y_test`.

Sensitive fields remain separate and index-aligned:
- `sensitive_train`
- `sensitive_validation`
- `sensitive_test`

Each contains SEX and MARRIAGE. Neither is included in X. ID is also excluded. Preserve the source-row index when joining subgroup fields to predictions.

## Transformations and lineage

- PAY_0 is renamed to PAY_1 on the working copy only. The raw workbook retains PAY_0. The source mapping is recorded in `PreparedDataset.source_column_mapping` and `split_manifest.json`.
- EDUCATION values 0, 5 and 6 map to 4; each original count is recorded.
- MARRIAGE value 0 maps to 3; its count is recorded. MARRIAGE remains in the separate sensitive frame, not X.
- PAY values are kept unchanged as ordinal status codes. Values -2, -1 and 0 are not silently reinterpreted as literal month counts.
- Negative bill and payment amounts are preserved. Negative BILL_AMT counts are recorded by column.
- A feature group is defined by a SHA256 digest of the final processed 21-column model matrix after EDUCATION/MARRIAGE recoding and PAY_0 → PAY_1 mapping. ID, target, SEX and MARRIAGE are excluded from the grouping key because they are not model inputs.
- Every feature group is assigned wholly to exactly one outer split, whether its target labels agree or conflict. Conflicting-label groups and their row counts are measured separately. No rows are dropped and no conflicting labels are collapsed.
- Split allocation keeps whole groups together and targets the requested 60/20/20 row shares and per-class proportions. Actual row/default-count deviations and default-rate differences from the full dataset are recorded in `summary` and `split_manifest.json`. Any unavoidable deviation is reported, not hidden.

## Split interface and files

`DataSplits` exposes:
- `X_train`, `X_validation`, `X_test`
- `y_train`, `y_validation`, `y_test`
- `sensitive_train`, `sensitive_validation`, `sensitive_test`
- `duplicate_group_ids_train`, `duplicate_group_ids_validation`, `duplicate_group_ids_test`: index-aligned Series of processed-feature group hashes; use these directly for downstream grouping and evaluation without recomputing hashes.
- `duplicate_summary`: counts of feature-duplicate groups/rows and conflicting-target groups/rows.
- `indices`: original source-row indices by split
- `hashes`: SHA256 membership hashes
- `summary`: counts, actual shares, target counts/rates and hashes
- `split_manifest_path`, `split_indices_path` and `strategy`

The default output directory is `data/processed/`:
- `split_manifest.json`: source-data hash, seed, requested/actual shares, target distributions, source mapping, category counts, duplicate policy/counts, negative bill counts and per-split membership hashes.
- `split_indices.csv`: each source index, split and processed-feature `duplicate_group_id`; this is the persisted row-level source for all three group-ID Series.
- `split_summary.csv`: requested versus actual row/default counts, deviations, default-rate deviation in percentage points, duplicate-group counts, conflict-group counts and membership hashes.

The code checks complete row assignment, no overlap, duplicate-group isolation and X/y/sensitive/group index alignment. No resampling is performed on the test set.

## Preprocessing factories

The factories in `development.features` return unfitted scikit-learn objects:

```python
from development.features import build_model_pipeline
from sklearn.linear_model import LogisticRegression

pipeline = build_model_pipeline(
    "logistic_regression",
    LogisticRegression(max_iter=1000, random_state=42),
)
pipeline.fit(splits.X_train, splits.y_train)
```

Pass `"random_forest"` or `"xgboost"` and the corresponding estimator for the other candidates.

| Factory | Behaviour |
|---|---|
| `build_preprocessor("logistic_regression")` | StandardScaler for numeric columns except EDUCATION; one-hot EDUCATION with `handle_unknown="ignore"` |
| `build_preprocessor("random_forest")` | Pass all 21 columns through; no scaling |
| `build_preprocessor("xgboost")` | Pass all 21 columns through; no scaling |
| `build_feature_pipeline(name)` | Preprocessing-only Pipeline |
| `build_model_pipeline(name, estimator)` | Preprocessing plus estimator; final step named `model` |
| `transformed_feature_names(fitted_pipeline)` | Output feature names from a fitted preprocessor |

Fit only on the training split. Reuse the same fitted end-to-end pipeline for validation, test and later serving. Optional engineered features are not added automatically.

## Schemas

`common.data_schemas` provides Pandera DataFrameSchema definitions and validation functions for raw data, model inputs, the target and sensitive attributes. All schemas use strict columns and do not coerce source values.

## Measured source findings

The official workbook was acquired and processed in CI run [46038312163](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46038312163). The measured source snapshot is also recorded in `docs/DATA_HANDOFF.md`.

- 30,000 source rows and 25 columns, including ID and target.
- Target: 6,636 defaults (22.12%) and 23,364 non-defaults (77.88%).
- No missing values.
- 35 duplicate rows after the first occurrence (70 rows in duplicate groups).
- EDUCATION recoding counts: 0 = 14, 5 = 280, 6 = 51.
- MARRIAGE recoding count: 0 = 54.
- Negative bill rows: BILL_AMT1 = 590, BILL_AMT2 = 669, BILL_AMT3 = 655, BILL_AMT4 = 675, BILL_AMT5 = 655, BILL_AMT6 = 688.
- No observation-date field is available for an out-of-time split.

## Corrected feature-group and split results

These results are refreshed from the full official UCI workflow after the processed-feature grouping correction. The latest run and measured values are recorded in the development log and PR description.

- Feature duplicate groups: pending corrected CI run.
- Rows in feature duplicate groups: pending corrected CI run.
- Conflicting-target feature groups: pending corrected CI run.
- Rows in conflicting-target groups: pending corrected CI run.

The corrected CI artifact contains the row-level `duplicate_group_id` for every split member in `data/processed/split_indices.csv`, plus the requested/actual split and target deviations in `split_summary.csv` and `split_manifest.json`.

## Downstream boundary

Candidate model training, tuning, MLflow tracking, calibration and champion selection use the `DataSplits` and unfitted feature-pipeline factories above. Fit the chosen full pipeline on training data only and reuse that fitted object for validation, test and eventual serving. Independent validation must not import from `development`.
