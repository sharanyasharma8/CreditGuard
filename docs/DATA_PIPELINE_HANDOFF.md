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
- Exact duplicates are defined as rows matching on all source fields except ID, including target. Rows are retained, but every duplicate group is assigned to one split to prevent exact duplicate leakage. The allocator preserves each group within a partition and records measured shares.

## Split interface and files

`DataSplits` exposes:
- `X_train`, `X_validation`, `X_test`
- `y_train`, `y_validation`, `y_test`
- `sensitive_train`, `sensitive_validation`, `sensitive_test`
- `indices`: original source-row indices by split
- `hashes`: SHA256 membership hashes
- `summary`: counts, actual shares, target counts/rates and hashes
- `split_manifest_path`, `split_indices_path` and `strategy`

The default output directory is `data/processed/`:
- `split_manifest.json`: source-data hash, seed, requested/actual shares, target distributions, source mapping, category counts, duplicate policy/counts, negative bill counts and per-split membership hashes.
- `split_indices.csv`: each source index, split and duplicate-group hash.
- `split_summary.csv`: compact count/rate/hash table.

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

## Measured split results

The reproducible pipeline ran against the official 30,000-row workbook using seed 42 and the requested stratified 60/20/20 proportions. The duplicate-aware allocator kept all exact duplicate groups within individual splits.

| Split | Rows | Share | Defaults | Non-defaults | Default rate |
|---|---:|---:|---:|---:|---:|
| Training | 18,000 | 60% | 3,982 | 14,018 | 22.1222% |
| Validation | 6,000 | 20% | 1,327 | 4,673 | 22.1167% |
| Test | 6,000 | 20% | 1,327 | 4,673 | 22.1167% |

Source dataframe SHA256:

```text
e0950b3b66ead082139f09b01deddf92900bcd0486562bfe01f06cf9a88162f2
```

Split membership SHA256 values:

| Split | SHA256 |
|---|---|
| Training | `aa14d38ce5a3c28b6877826d473dcd556dbb7efd3c08b66c59fc5590527e3941` |
| Validation | `d5a7230f9444a6eb38cf3aa94f8297b873016568e05db5c2b7a39224234ee654` |
| Test | `dd7fa586d5748d28f35d5dca1257b58443a411958f69f1a17b332c9506c4ab4d` |

The full manifest and row membership index are included in the CI artifact `creditguard-data-eda`. The raw workbook remains excluded from Git.

## Verification

GitHub Actions run [46038312163](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46038312163) completed successfully:

- Ruff: all checks passed.
- Pytest: 34 passed.
- Official UCI workbook acquisition: passed.
- Audit tables and figures: generated.
- Data preparation and split manifest against the official workbook: passed.
- EDA notebook execution: passed.
- Artifact upload: passed; `creditguard-data-eda` contains the EDA outputs, source manifest and split evidence.

The branch CI verifies the installed Pandera schemas and the feature-pipeline tests. Model fitting, tuning, calibration, independent validation, API serving and deployment are not part of this handoff.

## Downstream boundary

Candidate model training, tuning, MLflow tracking, calibration and champion selection use the `DataSplits` and unfitted feature-pipeline factories above. Fit the chosen full pipeline on training data only and reuse that fitted object for validation, test and eventual serving. Independent validation must not import from `development`.
