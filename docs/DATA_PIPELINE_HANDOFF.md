# CreditGuard Data Pipeline Contract

> **MR-11 historical-evidence notice:** The original measured split tables and file descriptions in this handoff are retained as pre-remediation provenance. They include aggregate final-test outcome fields and historical test row/group lineage. Do not treat those historical tables or referenced artifacts as sanitized current outputs, and do not combine their test aggregates with train/validation summaries. The current exporter contract is documented in [Final-test evidence export contract](TEST_BOUNDARY_EXPORT_CONTRACT.md); newly generated shareable split/DQ/EDA artifacts follow that boundary. Historical content is intentionally not deleted or silently rewritten.


This document defines the current interface between data preparation and the downstream modelling, assessment and serving components. The function and artifact contracts below are the reference for consumers of the prepared dataset.

## 1. Entry point and responsibilities

After acquiring the official source workbook, use the repository-root entry point:

```python
from development.data import load_and_split_data

splits = load_and_split_data()
```

This reads `params.yaml`, loads and validates the source workbook through the shared audit loader, prepares aligned model inputs and metadata, creates deterministic grouped splits, and writes split evidence under `data/processed/`.

The lower-level functions `prepare_dataset(raw_dataframe)` and `create_data_splits(prepared)` are available for controlled data-engineering work and synthetic tests. `PreparedDataset` is an intermediate object and retains the complete target series in memory. It is not the downstream model-development contract. Model-development callers should use `load_and_split_data()` and the returned `DataSplits`, rather than retaining or inspecting `PreparedDataset.y`.

Component responsibilities:
- **Data engineering:** source acquisition/audit, schema validation, documented transformations, feature construction, grouped split creation and immutable split evidence.
- **Model development:** training-only fitting and cross-validation, candidate tuning, validation-based model selection and calibration. Consume the documented `DataSplits` contract; do not recompute row keys or duplicate-group IDs.
- **Independent validation:** retain a separate implementation and do not import the `development` package. Use the agreed validation evidence contract rather than relying on development-only objects.

Downstream components should consume the documented `DataSplits` interface and persisted evidence. They should not independently reconstruct row keys, duplicate-group identifiers, split membership or feature order.

## 2. Model input and DataSplits contract

The canonical model matrix contains these 21 columns, in this order:

```text
LIMIT_BAL, EDUCATION, AGE,
PAY_1, PAY_2, PAY_3, PAY_4, PAY_5, PAY_6,
BILL_AMT1, BILL_AMT2, BILL_AMT3, BILL_AMT4, BILL_AMT5, BILL_AMT6,
PAY_AMT1, PAY_AMT2, PAY_AMT3, PAY_AMT4, PAY_AMT5, PAY_AMT6
```

`DataSplits` exposes:

| Contract | Attributes |
|---|---|
| Features | `X_train`, `X_validation`, `X_test` |
| Row-level targets | `y_train`, `y_validation`; deliberately no `y_test` |
| Sensitive attributes | `sensitive_train`, `sensitive_validation`, `sensitive_test` (SEX and MARRIAGE, separately from X) |
| Stable row keys | `row_keys_train`, `row_keys_validation`, `row_keys_test` |
| Duplicate group IDs | `duplicate_group_ids_train`, `duplicate_group_ids_validation`, `duplicate_group_ids_test` |
| Split evidence | `indices`, `hashes`, `summary`, `duplicate_summary`, `strategy` |
| Evidence paths | split manifest, split indices, validation labels, duplicate-group audit and seed diagnostics |

Each metadata Series is copied from the same source-row positions as its matching feature frame and retains the matching index. In particular, `duplicate_group_ids_train` is aligned with `X_train` and `y_train`; use it for group-aware training folds (for example, `StratifiedGroupKFold`) so repeated processed-feature groups are not divided across CV folds. Keep the complete preprocessing-plus-estimator pipeline inside cross-validation so each fold fits its transformations only on that fold's training rows.

The canonical row key is `uci-` plus the source ID zero-padded to at least five digits (for example, `uci-00001`). It is metadata only and never enters X. Use the supplied keys and group IDs; do not independently regenerate, reset or reorder them before joins.

## 3. Preprocessing and source lineage

- `ID` is excluded from X and is used to derive the stable row key.
- `SEX` and `MARRIAGE` are held in a separate, row-aligned sensitive-attribute frame; neither is a model feature.
- `AGE` and `EDUCATION` remain in X.
- Source `PAY_0` is mapped to model column `PAY_1` on a working copy. The raw workbook is not modified; the mapping is recorded in the manifest.
- `EDUCATION` values 0, 5 and 6 are mapped to 4; `MARRIAGE` value 0 is mapped to 3. Counts are recorded.
- PAY status codes -2, -1 and 0 are retained. Their undocumented meanings are assumptions; they are not silently reinterpreted as literal month counts.
- Negative `BILL_AMT` and `PAY_AMT` values are preserved. Negative bill counts are recorded by column.
- No source rows are deleted.

The grouping key is computed from all 21 final processed model-feature columns after the recoding and column mapping. It excludes ID, target, SEX and MARRIAGE. Thus rows with identical predictive inputs are grouped together even when their target labels or sensitive values differ. Groups with conflicting labels remain intact; their labels are neither collapsed nor selected.

## 4. Grouped split method

The configured split fractions and seed are read from `params.yaml`: train 60%, validation 20%, test 20%, seed 42. The diagnostic seeds are 0, 1, 7, 21, 42, 84 and 123; the diagnostics do not change the configured production split.

The allocator:
1. Builds complete processed-feature groups and counts the target labels within each group.
2. Allocates mixed-label groups intact, largest first; seeded random values break equal-size ordering ties.
3. Allocates same-label repeated groups class by class, also largest first, using seeded random values only for equal-size ties.
4. For each candidate split, evaluates the proposed group placement using the per-class row-count score in `_allocation_score`. The score is squared deviation from the repeated subset's 60/20/20 class targets, normalised by the total count for each class.
5. Assigns singleton rows to fill the full-dataset per-class targets.
6. Validates that every source row is assigned once, row positions do not overlap, and no processed-feature group crosses partitions.

This is a deterministic greedy heuristic, not a global optimiser. It prioritises row/class balance and group integrity. It has no quota or score term for the number of repeated groups or for their size distribution. Consequently, it does not promise that the repeated-group size profile will be representative across train, validation and test.

## 5. Official-data split evidence

The latest successful full official-data workflow available before this documentation update is [run 46063133152](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46063133152), executed against implementation commit `03a81507efeb03c2085c9adcbf411de204e997c9`. It acquired and prepared the 30,000-row UCI workbook with source dataframe SHA256 `e0950b3b66ead082139f09b01deddf92900bcd0486562bfe01f06cf9a88162f2`. The implementation is unchanged by the later documentation-only commits; the next PR CI run should verify this handoff revision as well.

The prepared matrix contains:
- 103 repeated processed-feature groups with 227 rows (124 occurrences beyond the first row of each group).
- 49 conflicting-label groups containing 113 rows (64 occurrences beyond the first row).
- Group-size distribution: 86 groups of size two, 13 groups of size three and four groups of size four.

Configured seed-42 row and target allocation:

| Split | Rows | Defaults | Default rate | Deviation vs. global rate | Repeated groups | Rows in repeated groups | Conflicting groups |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 18,000 | 3,982 | 22.1222% | +0.002222 pp | 57 | 135 | 37 |
| Validation | 6,000 | 1,327 | 22.1167% | −0.003333 pp | 23 | 46 | 6 |
| Test | 6,000 | 1,327 | 22.1167% | −0.003333 pp | 23 | 46 | 6 |

The full-data default rate is 22.12%. The row split is exactly 60/20/20; all groups remain intact. The repeated-group allocation shares are 55.34% / 22.33% / 22.33% by group and 59.47% / 20.26% / 20.26% by repeated-group row for train/validation/test.

Group-size distribution by partition:

| Group size | Total | Train | Validation | Test |
|---|---:|---:|---:|---:|
| 2 rows | 86 | 40 | 23 | 23 |
| 3 rows | 13 | 13 | 0 | 0 |
| 4 rows | 4 | 4 | 0 | 0 |
| **Total** | **103** | **57** | **23** | **23** |

### DQ-01 — larger repeated groups are concentrated in training

**Observed finding:** all 13 groups of size three and all four groups of size four are allocated to training. Together they contain 55 rows: 38 non-default and 17 default observations. Eleven of the 13 size-three groups and two of the four size-four groups have conflicting target labels. Validation and test contain only size-two repeated groups.

**Cause and classification:** this pattern is an expected consequence of the current largest-first ordering and greedy row/class objective. The training share is 60%, three times either holdout share, and on this dataset the greedy score assigns each of the larger indivisible groups to training before the size-two groups populate validation and test. There is no code path that explicitly forces size-three or size-four groups into training. This is not cross-split leakage or a row-assignment correctness defect. It is a limitation in repeated-group profile representativeness: the higher-multiplicity patterns occur in training but not in either holdout partition. The affected 55 rows are 24.2% of all 227 repeated-group rows. The practical effect on model metrics has not been measured.

**Seed evidence:** all seven diagnostic seeds produce the same aggregate counts: 57/23/23 repeated groups; training's size distribution is 40 size-two, 13 size-three and four size-four groups; validation and test each contain 23 size-two groups. Each seed also produces the same split row counts and default counts (18,000/6,000/6,000 rows and 3,982/1,327/1,327 defaults). For each split, all seven membership SHA256 values are distinct, so exact row membership changes across the tested seeds while aggregate counts remain stable. These hashes are computed from source-row indices. They prove non-identical membership sets but do not quantify pairwise overlap or identify which rows changed. The diagnostic CSV does not persist per-seed group-ID assignments, so it cannot quantify group-level overlap or measure the stability of individual group assignments. The invariant size distribution does show that the larger-group concentration persists across the tested seeds.

**Disposition:** retain the current allocator. Do not alter it merely to impose group-count or group-size quotas; that would add a new objective, could worsen row/class balance and is not justified by measured model impact. Keep DQ-01 as an accepted, documented medium-priority limitation rather than calling it a resolved performance issue. Before treating model-validation conclusions as definitive, inspect the 17 larger groups' predictive-feature profile and assess their influence using training-only or group-aware development diagnostics. Any future allocator change must be evidence-led and preserve complete groups, row integrity, reproducibility and the test-label boundary.

## 6. Persisted evidence and test-label boundary

The workflow writes the following files under `data/processed/` and uploads them in `creditguard-data-eda`:

| File | Purpose |
|---|---|
| `split_manifest.json` | Source and row-key hashes, feature-group definition, transformations, seed, split membership hashes and per-split aggregates |
| `split_indices.csv` | One row per source row: source index, row key, split and duplicate-group ID; no target column |
| `split_summary.csv` | Per-split row counts, class counts/rates, repeated-group counts/shares, size distribution and conflict counts |
| `validation_labels.csv` | Canonical validation `row_key,target` pairs only |
| `duplicate_group_audit.csv` | One row per repeated feature group; test-group target counts and conflict flags are blank |
| `seed_split_diagnostics.csv` | Aggregate allocation metrics and row-membership hashes for the diagnostic seeds |

The canonical validation-label file contains 6,000 unique row keys and targets, sorted by row key. Its SHA256 is `94ee8fb84cf206e60328a52b206863ad4146d4736b4ea05adeff0ef2a5dd5552`. Join validation predictions by row key and require a one-to-one join; do not rely on row order.

The downstream `DataSplits` interface deliberately does not expose `y_test`, and no row-level test-label file is persisted or uploaded. The split-index CSV contains no target column, and the duplicate-group audit masks target counts/conflict flags for test groups. **This is a row-level boundary, not total concealment of test-label information:** `DataSplits.summary`, the manifest and seed diagnostics retain aggregate test class counts/rates (and applicable group-level aggregate counts) as split-stratification evidence. The intermediate `PreparedDataset` also retains the full target series in memory for split construction. Downstream model development must use `load_and_split_data()`, not use `PreparedDataset.y` or aggregate test outcomes to select models, tune thresholds or calibrate. Test performance must be computed only through the separately approved final-evaluation process. If policy later requires hiding even aggregate test outcomes, that would require a separately reviewed change to the evidence contract.

## 7. Feature pipelines and downstream model requirements

The factories in `development.features` return unfitted scikit-learn objects:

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

Fit preprocessing and estimators on training data only. During cross-validation, pass the complete pipeline to the CV/search object so preprocessing is fitted within each fold. Reuse the fitted pipeline to score validation data; do not fit transformers on validation or test.

| Factory | Behaviour |
|---|---|
| `build_preprocessor("logistic_regression")` | Scales numeric columns and one-hot encodes EDUCATION with unseen-category handling |
| `build_preprocessor("random_forest")` | Passes all 21 columns through without scaling |
| `build_preprocessor("xgboost")` | Passes all 21 columns through without scaling |
| `build_feature_pipeline(name)` | Preprocessing-only unfitted pipeline |
| `build_model_pipeline(name, estimator)` | Preprocessing plus estimator |
| `transformed_feature_names(fitted_pipeline)` | Names transformed columns from a fitted pipeline |

The pre-registered candidate-selection rule is maintained in `config/validation_criteria.yaml`, not redefined here: training CV uses negative log loss as the primary metric; validation ROC-AUC is secondary with a 0.005 tolerance to the best candidate; selection follows the registered simplicity order (Logistic Regression, Random Forest, XGBoost) and requires validation calibration slope 0.9–1.1. Null test acceptance thresholds are unresolved, not passing. Do not use test data for model selection, calibration or threshold tuning, and do not change registered criteria after test results are viewed.

## 8. Source limitations and checksum interpretation

- The source describes credit-card defaults in Taiwan in 2005. Results do not establish suitability for contemporary customers, other geographies or any specific institution.
- No suitable observation-date field is available, so an out-of-time split cannot be created from this dataset.
- UCI does not publish an authoritative SHA256 checksum for the workbook. The acquisition manifest's recorded workbook/archive SHA256 values identify the retrieved bytes and support subsequent integrity and reproducibility checks; they are not an independent authenticity check against a UCI-published digest.
- The source documentation does not define repayment codes -2 and 0. They remain explicit modelling assumptions.
- The greedy allocator is deterministic for a given seed but is not globally optimal. Indivisible feature groups constrain group-size and group-share representativeness even where row counts and target rates are very close to their requested values.

## 9. Verification

The latest full real-data verification before this handoff update is [GitHub Actions run 46063133152](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46063133152) on implementation commit `03a81507efeb03c2085c9adcbf411de204e997c9`. It reported:
- Ruff: all checks passed.
- Pytest: 41 passed.
- Official UCI acquisition and workbook integrity checks: passed.
- EDA table/figure generation: passed.
- Real-data preprocessing, split evidence and seven-seed diagnostics: passed.
- EDA notebook execution: passed.
- Artifact upload (`creditguard-data-eda`): passed.

Run locally from the repository root:

```bash
python -m pip install -r requirements-dev.txt
ruff check .
pytest -q
python scripts/download_data.py
python scripts/run_eda.py
PYTHONPATH=src python -c "from development.data import load_and_split_data; s = load_and_split_data(); print(s.summary.to_string(index=False))"
jupyter nbconvert --to notebook --execute notebooks/01_eda.ipynb --output /tmp/01_eda.executed.ipynb --ExecutePreprocessor.timeout=300
```

Model fitting, tuning, calibration, independent validation, serving and deployment are outside the scope of this data-preparation component.

## 10. Independent-validation train/validation sidecars

The independent-validation input export is a separate, reproducible step after acquisition and split preparation:

```bash
python scripts/export_validation_sidecars.py
```

It calls `load_and_split_data()` and writes to `data/processed/validation_sidecars/`. The export is intentionally a separate module from split allocation. It does not change the split, allocator, model-feature schema or model-development interface.

For each permitted partition, the directory contains four row-keyed files:

| File | Contents |
|---|---|
| `train_features.csv` / `validation_features.csv` | `row_key` followed by the exact 21 model features in canonical order |
| `train_labels.csv` / `validation_labels.csv` | Separate `row_key,target` pairs |
| `train_sensitive_attributes.csv` / `validation_sensitive_attributes.csv` | Separate `row_key,SEX,MARRIAGE` columns |
| `train_duplicate_groups.csv` / `validation_duplicate_groups.csv` | Separate `row_key,duplicate_group_id` pairs |

Every file is sorted by `row_key`; joins must nevertheless be performed by key and validated one-to-one, not by assuming row order. `SEX` and `MARRIAGE` are not included in either feature matrix. The export validates the canonical feature order, target and sensitive schemas, unique/non-null keys, index alignment of the source objects, matching key sets across the four files in each partition, and consistency between group IDs and the 21-column feature identity.

The same directory contains `validation_sidecar_manifest.json`. It records each file's relative path, SHA256, row count, columns and unique-key result; the dataset source hash; train/validation source-index membership hashes and row-key membership hashes; feature names and order; sensitive-field exclusion; group alignment; and source revision. Its security-boundary section explicitly records that only train and validation were exported and that no test rows, features, labels, sensitive fields or duplicate-group IDs were written.

The sidecar directory contains only the eight train/validation CSVs and its manifest, plus the separate training-only DQ-01 evidence described below. Existing split evidence elsewhere under `data/processed/` remains a different contract: for example, `split_indices.csv` records all partition memberships (including test row keys and group IDs) without targets, and split summaries retain aggregate stratification counts. Do not confuse that general split-evidence directory with the narrower sidecar export boundary.

The CI workflow runs this export and includes the sidecar directory in the `creditguard-data-eda` artifact. For the verified run, the manifest records source revision `2cb2163298e6ef399c3b1a07e2b084ef3fe8670b` and source dataframe SHA256 `e0950b3b66ead082139f09b01deddf92900bcd0486562bfe01f06cf9a88162f2`. Train contains 18,000 unique row keys; validation contains 6,000. All eight CSV checksums and row counts were checked against the manifest, their row-key sets match the split-index evidence exactly, train and validation memberships are disjoint, and no test keys appear in the sidecar directory.

## 11. DQ-01 training-only profile and workflow impact

The training-only profile is generated alongside the sidecars as `dq01_large_training_groups.csv` and `dq01_training_group_summary.json`. The analysis reads only `X_train`, `y_train`, `sensitive_train`, `row_keys_train` and `duplicate_group_ids_train`. It does not access validation or test features, labels or sensitive attributes. It profiles complete repeated feature groups of size at least three and writes one row per group, including the shared feature vector, target counts, row keys and aggregated sensitive-attribute counts.

Measured results for the configured seed:

- 17 groups: 13 groups of size three and four groups of size four; 55 rows total.
- 38 non-default and 17 default rows; default rate 30.91%, compared with 22.12% across all 18,000 training rows. The difference is +8.79 percentage points.
- 13 groups have conflicting labels, containing 41 rows (24 non-default and 17 default). The remaining four groups contain 14 rows and all 14 labels are non-default.
- The 55 rows represent 0.306% of the training partition and 40.74% of the 135 train rows in any repeated feature group.

The 17 group profiles are concentrated in a narrow part of the feature space. Across the 17 distinct feature vectors, `LIMIT_BAL` has seven values (20,000–360,000; median 210,000), `AGE` has 12 values (23–49; median 29), and `EDUCATION` takes values 1 or 2. `PAY_1` takes -2, 1 or 2; `PAY_2` takes -2 or 2; each of `PAY_3`–`PAY_6` takes -2 or 4. Each `BILL_AMT1`–`BILL_AMT6` column takes only 0 or 1,650 across these profiles, while all six `PAY_AMT1`–`PAY_AMT6` columns are zero in every profile. These summaries are calculated across the 17 distinct group feature vectors, not weighted by the number of rows in each group.

Sensitive attributes are not part of the group identity and are retained separately. Across the 55 rows, `SEX` counts are 20 category-1 and 35 category-2 observations; `MARRIAGE` counts are 19 category-1 and 36 category-2 observations. Eleven of the 17 groups vary in `SEX`, eleven vary in `MARRIAGE`, and nine vary in both. This is precisely why the independent-validation input needs the sensitive fields separately, even when the predictive features are identical.

**Workflow assessment:** DQ-01 does not currently justify changing the allocator or blocking model development. The affected rows are a very small fraction of the training partition, and no incorrect assignment or cross-split leakage has been found. However, their target rate is elevated and 13 groups contain conflicting labels; identical predictive inputs can also carry differing sensitive attributes. These are meaningful challenge signals, not evidence that model performance or fairness is already compromised. The profile should be used to guide grouped cross-validation and independent challenge, sensitivity/fairness review, and feature-dependent explanation checks. Any measured impact on model performance or subgroup outcomes remains unassessed because model fitting and validation are outside this data-engineering task.

**Disposition:** retain the current grouped allocator and keep DQ-01 as a documented representativeness limitation for downstream assessment. Do not add group-size quotas or modify the allocator merely to distribute the 17 groups across partitions. The machine-readable evidence and group-level records are the source for the figures above; see [`docs/DQ01_TRAINING_EVIDENCE.md`](DQ01_TRAINING_EVIDENCE.md).

## 12. Latest verification

GitHub Actions [run 46136914549](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46136507192), for head `0728232165373da9bef359ac447d7631fd5ed3fe`, completed successfully:

- Ruff: all checks passed.
- Pytest: 49 passed.
- Official UCI acquisition and EDA generation: passed.
- Split preparation, existing split diagnostics, row-keyed train/validation sidecar export and training-only DQ-01 profiling: passed. The workflow prepares the splits once and reuses that `DataSplits` object for both diagnostics and exports.
- Train/validation sidecar and training-only DQ-01 export: passed.
- EDA notebook execution and CI artifact upload: passed.

The uploaded `creditguard-data-eda` artifact has SHA256 `8622bf7b926043371ceb93f04690ba9ad6fb24e6f61719829cffdfb86981cd6a`. The sidecar manifest contains the individual file hashes and membership hashes. The first export CI attempt exposed two lint-only issues; both were corrected before this successful run.

## 11. MR-11 final-test export boundary — current implementation

The preceding split tables, example file descriptions and workflow references above document the **historical pre-remediation contract**. They are intentionally retained as historical project evidence and must not be treated as proof that earlier exports were sanitized. In particular, the prior `split_indices.csv` included test row keys/source indices, and pre-remediation split summaries/manifests contained test outcome-derived aggregates.

The MR-11 remediation changes the current exporter behavior:

- `split_manifest.json` retains the final-test `row_count` and `membership_sha256`; it no longer writes the test target distribution, source-row indices, row keys or row-key digest.
- `split_indices.csv` now contains only train and validation rows. Test membership remains represented by the manifest count and membership digest.
- `split_summary.csv` and `seed_split_diagnostics.csv` withhold final-test default counts/rates and target-conflict counts. Non-outcome row/group allocation fields and the opaque test membership digest remain.
- `duplicate_group_audit.csv` omits final-test group rows and identifiers.
- `data_quality_summary.json` is a sanitized current export containing train/validation outcome summaries and only final-test count/membership lineage.
- The export entry point runs the reusable final-test boundary validator after writing all artifacts; CI runs it again before artifact upload.

See [Final-test evidence export contract](TEST_BOUNDARY_EXPORT_CONTRACT.md) for the exact field rules and test command. This remediation does not rewrite the historical report, prior CI artifacts, old manifests or previously shared copies. The exact-head synthetic-only CI now succeeds on merged PR #51 (head `79ef56e1795b34a11d803e317d172cd789040f84`; run [46271173221](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46271173221)). It reports 557 passed, 3 skipped and 4 warnings. The uploaded synthetic artifact `15314142626` (SHA256 `42f94eb2bd387ed437687e0b36723e9eb115a21ad15fa8874a1a3dc6128e0182`) was inspected against the export contract; its split/DQ exports contain no final-test outcome fields or row identifiers. The workflow deliberately skipped actual UCI download, full-source EDA and real split regeneration. MR-11 remains open pending separate reviewer sign-off and disposition of historical downstream copies; the strict untouched-test attestation is still withheld.


The MR-11 control also applies to the pre-split EDA/report inputs. Current EDA exports no longer include a whole-source target-distribution table, repayment-code default-rate table, target-inclusive numeric summary/correlation, raw row preview, or target-derived figures. The target column is still checked by the canonical raw data schema during preparation; that validation does not export target totals/rates. Old EDA tables/figures, reports and CI artifacts are historical evidence and are not deleted or silently rewritten. Regeneration into a directory containing known legacy outcome-summary filenames fails the boundary validator; regenerate into a clean output location when producing a new shareable evidence package.


### Latest follow-up verification — CSV outcome fields withheld

Follow-up PR #56 exact-head [CI run 46272766409](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46272766409) on `4a26ee4a7bd66d3a749e7232ea53fee98419d54e` passed: Ruff clean, 577 passed, 3 skipped, 4 warnings; synthetic export and all boundary checks succeeded. The workflow deliberately skipped UCI download, real-data EDA and actual split regeneration.

Artifact `15315450247` (SHA256 `d38017acb106357886745c3631f3df24af6208de1a41ec4b1907f0d5e7ac70e5`) was downloaded and inspected. It contains a 300-row synthetic fixture with 12 repeated groups in the 60-row test partition. No outcome-derived columns remain in `split_summary.csv` or `seed_split_diagnostics.csv`; `split_indices.csv` contains train/validation only; `duplicate_group_audit.csv` excludes test group identifiers. The validator passed on data exports (2 JSON, 5 CSV), report tables (7 CSV), and report figures. No actual final-test outcomes were opened.
