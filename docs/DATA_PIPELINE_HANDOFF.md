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
- Exact duplicates are defined as rows matching on all source fields except ID, including target. Rows are retained, but every duplicate group is assigned to one split to prevent exact duplicate leakage. This can produce small deviations from exact 60/20/20 row counts; actual shares and target rates are persisted.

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

`common.data_schemas` provides raw, model-input, target and sensitive-attribute schemas plus validation functions. Pandera is used when installed; a pandas validation fallback supports the minimal CI environment. The Pandera-native path still requires verification in a full development environment.

## Measured source findings

See `docs/DATA_HANDOFF.md` for the verified 30,000-row source snapshot, target rate, duplicate counts, category counts, negative-bill counts and acquisition evidence.

The actual data-preparation split has not yet run in this execution environment. Do not report real split counts or membership hashes until the preparation pipeline has produced them from the official workbook.

## Verification status and next checks

An earlier isolated synthetic run reported 21 passing tests and successful Python compilation. Later test additions and the final feature branch require their CI result before being marked as verified. Ruff and the installed-Pandera implementation have not yet been run in a full development environment.

After installing approved development requirements and acquiring the raw workbook:

```bash
python -m pip install -r requirements-dev.txt
PYTHONPATH=src pytest -q tests/unit/test_data_pipeline.py tests/unit/test_features.py
ruff check src/common/data_schemas.py src/development/data.py src/development/features.py tests/unit/test_data_pipeline.py tests/unit/test_features.py
python scripts/download_data.py
PYTHONPATH=src python -c "from development.data import load_and_split_data; s = load_and_split_data(); print(s.summary.to_string(index=False))"
```

Candidate model training, tuning, MLflow tracking, calibration and champion selection are downstream responsibilities. Independent validation must not import from `development`.
