# Account 2 handoff — data engineering and feature pipelines

**Branch:** `phase1/account2-data-pipeline`  
**Base:** `main`  
**Status:** implementation pushed for review. Do not consume from `main` until reviewed and merged.

## Downstream entry points

Primary entry point:

```python
from development.data import load_and_split_data

splits = load_and_split_data()
```

It reads `data.raw_path`, split fractions and `reproducibility.random_seed` from `params.yaml`, calls Account 1's `common.data_audit.load_uci_excel`, prepares a working copy, persists the split evidence and returns `DataSplits`.

For callers that already hold a DataFrame:

```python
from development.data import prepare_dataset, create_data_splits

prepared = prepare_dataset(raw_dataframe)
splits = create_data_splits(prepared)
```

`prepare_dataset` does not mutate the input or write to the raw-data path.

## Model input contract

The 21 model features are always in this order:

```text
LIMIT_BAL, EDUCATION, AGE,
PAY_1, PAY_2, PAY_3, PAY_4, PAY_5, PAY_6,
BILL_AMT1, BILL_AMT2, BILL_AMT3, BILL_AMT4, BILL_AMT5, BILL_AMT6,
PAY_AMT1, PAY_AMT2, PAY_AMT3, PAY_AMT4, PAY_AMT5, PAY_AMT6
```

The target is `default payment next month`, exposed as `y_train`, `y_validation`, `y_test`.

Sensitive fields remain separate and index-aligned:
- `sensitive_train`
- `sensitive_validation`
- `sensitive_test`

Each contains `SEX` and `MARRIAGE`. Neither field enters X. `ID` is also excluded from model inputs. Do not independently reset/reorder these indices before joining fairness data.

## Transformations and lineage

- `PAY_0` → `PAY_1` on the working copy only. The raw workbook keeps its original name. The mapping is recorded in `PreparedDataset.source_column_mapping` and `split_manifest.json`.
- `EDUCATION` 0, 5, 6 → 4; individual counts are recorded.
- `MARRIAGE` 0 → 3; count is recorded. Recoded MARRIAGE remains in the sensitive frame, not X.
- PAY codes are retained unchanged as ordinal status codes. -2, -1 and 0 are not silently reinterpreted as literal month counts.
- Negative bill and payment amounts are preserved. Negative BILL_AMT counts are recorded by column.
- Exact duplicate records are defined as matching on all columns except ID, including target (same definition as Account 1 audit). No rows are automatically dropped. Each duplicate group is placed entirely in one split to prevent exact duplicate leakage. This may create a small deviation from exact 60/20/20 row counts; actual shares are recorded.

## `DataSplits` interface

| Attribute | Contents |
|---|---|
| `X_train`, `X_validation`, `X_test` | Model features in canonical order |
| `y_train`, `y_validation`, `y_test` | Binary target |
| `sensitive_train`, `sensitive_validation`, `sensitive_test` | Separate SEX/MARRIAGE data |
| `indices` | Original source-row indices for each split |
| `hashes` | SHA256 membership hashes for each split |
| `summary` | Actual row counts, shares, class counts/rates and hashes |
| `split_manifest_path` | Path to `split_manifest.json` |
| `split_indices_path` | Path to `split_indices.csv` |
| `strategy` | Per-class or duplicate-group stratification |

Default outputs under `data/processed/`:
- `split_manifest.json`: source dataframe hash, seed, requested and actual split shares, target distributions, source mapping, recoding counts, duplicate policy/counts, negative bill counts, source row indices and split membership hashes.
- `split_indices.csv`: one row per source index with split name and duplicate-group hash.
- `split_summary.csv`: compact count/rate/hash table.

The code checks all rows are assigned once, no indices overlap, duplicate groups do not cross splits, and X/y/sensitive/group indices align. No resampling or oversampling is performed on test.

## Feature pipeline factories

All factories return **unfitted** scikit-learn objects:

```python
from development.features import build_model_pipeline
from sklearn.linear_model import LogisticRegression

pipeline = build_model_pipeline(
    "logistic_regression",
    LogisticRegression(max_iter=1000, random_state=42),
)
pipeline.fit(splits.X_train, splits.y_train)
```

Pass `"random_forest"` or `"xgboost"` plus the corresponding estimator for the challengers.

| Factory | Behaviour |
|---|---|
| `build_preprocessor("logistic_regression")` | StandardScaler for numeric columns except EDUCATION; one-hot EDUCATION with `handle_unknown="ignore"` |
| `build_preprocessor("random_forest")` | All 21 columns pass through; no scaling |
| `build_preprocessor("xgboost")` | All 21 columns pass through; no scaling |
| `build_feature_pipeline(name)` | Preprocessing-only Pipeline |
| `build_model_pipeline(name, estimator)` | Preprocessing + estimator; final step named `model` |
| `transformed_feature_names(fitted_pipeline)` | Names emitted by a fitted preprocessor |

**Fit only on X_train/y_train.** Reuse the same fitted full pipeline for validation, test and later API serving. Do not fit a transformer on validation/test. Optional engineered features have not been added.

## Schema module

`common.data_schemas` provides:
- `RAW_DATA_SCHEMA` / `validate_raw_dataset`
- `MODEL_INPUT_SCHEMA` / `validate_model_input`
- `TARGET_SCHEMA` / `validate_target`
- `SENSITIVE_ATTRIBUTE_SCHEMA` / `validate_sensitive_attributes`

Pandera schemas are used when Pandera is installed. A pandas validation fallback supports the minimal scaffold CI environment. The installed-Pandera path still needs execution in a full development environment.

## Account 1 measured handoff

Account 1's GitHub Actions run `46032876965` succeeded on acquisition, audit table generation, EDA figure generation, notebook execution and artifact upload. I downloaded and inspected its EDA artifact; it contained audit CSV/PNG outputs and a data manifest, but not the raw XLS workbook.

Measured from the artifact:
- 30,000 observations, 25 columns including ID and target, 23 predictor features.
- No missing values.
- Default next month: 6,636 positives (22.12%), 23,364 negatives (77.88%).
- 35 duplicate rows after the first occurrence when ID is excluded; 70 rows belong to duplicate groups.
- EDUCATION values: 0 = 14, 5 = 280, 6 = 51. MARRIAGE value 0 = 54.
- Negative bills: BILL_AMT1 = 590; BILL_AMT2 = 669; BILL_AMT3 = 655; BILL_AMT4 = 675; BILL_AMT5 = 655; BILL_AMT6 = 688.
- No observation date column.
- Account 1 manifest workbook SHA256: `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933`. UCI does not publish an authoritative SHA256; this identifies the retrieved bytes for integrity checks, not source authenticity.

Account 2 has **not** yet generated real-data split sizes or membership hashes in this execution environment. The real-data audit above is from Account 1's successful CI artifact, not a local Account 2 split.

## Checks and remaining work

An earlier isolated synthetic run of this implementation passed 21 tests and Python compilation. After that run, a raw-schema missing/unexpected-column test was added and feature tests were strengthened to transform both validation and test partitions. The final branch state still needs its pull-request CI result before those latest additions can be called passing.

Ruff and Pandera were unavailable locally; package installation could not reach the package index. The pandas fallback was exercised, not the installed Pandera implementation.

After obtaining the branch and installing the approved development requirements, run:

```bash
python -m pip install -r requirements-dev.txt
PYTHONPATH=src pytest -q tests/unit/test_data_pipeline.py tests/unit/test_features.py
ruff check src/common/data_schemas.py src/development/data.py src/development/features.py tests/unit/test_data_pipeline.py tests/unit/test_features.py
python scripts/download_data.py
PYTHONPATH=src python -c "from development.data import load_and_split_data; s = load_and_split_data(); print(s.summary.to_string(index=False))"
```

Do not claim real-data split counts/hashes or an installed-Pandera run until actually executed.

## Handoff boundary

Account 2 owns schemas, data preparation, feature engineering and split evidence. Account 3 owns model fitting, tuning, MLflow, calibration and champion selection. Independent validation must not import from `development`.

The pre-registered champion proposal in `config/validation_criteria.yaml` is: negative log loss primary, ROC-AUC secondary, within 0.005 of best validation ROC-AUC, validation calibration slope 0.9–1.1, simplicity order Logistic Regression → Random Forest → XGBoost. Minimum AUC and other empirical acceptance thresholds remain unresolved. The test set must not be used to set or change those criteria.
