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

validation_predictions = pd.DataFrame(
    {
        "row_key": splits.row_keys_validation.to_numpy(),
        "default_probability": pipeline.predict_proba(splits.X_validation)[:, 1],
    }
)
labels = pd.read_csv(splits.validation_labels_path)

if set(validation_predictions["row_key"]) != set(labels["row_key"]):
    raise ValueError("Predictions do not cover the complete validation split")

scored = validation_predictions.merge(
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

The allocator handles the repeated-feature subset separately. It first assigns mixed-label groups intact, ordered from larger to smaller; it then assigns same-label repeated groups class by class, also ordered from larger to smaller. Seeded random values break equal-size ordering ties. For each complete group, `_choose_group_split` evaluates the proposed assignment using `_allocation_score`, which measures squared per-class row-count deviations from the repeated subset's 60/20/20 targets. The score has no group-count or group-size-distribution term. Singleton rows are then assigned to fill the whole-dataset per-class targets. There is no quota for the number of groups in a split and no manual placement into a named split. The allocator is deterministic for a given seed and validates that every row and feature group is assigned exactly once. This design prioritises row/class balance and group integrity; it does not promise a representative group-size profile in every partition.

The configured seed from `params.yaml` (42) determines the production split. A diagnostic run also evaluates seeds 0, 1, 7, 21, 42, 84 and 123 without changing the configured split. The per-seed output is evidence of sensitivity, not a search for a more attractive split.

`duplicate_group_audit.csv` lists each repeated feature group, its split, size, allocation shares and within-group target counts for training and validation groups. The test groups' within-group target counts and conflict flags are blank. `split_summary.csv` and the manifest provide per-split target counts/rates, repeated-group counts, repeated-row shares, group allocation shares, group-size distributions and conflict-group/row counts. `seed_split_diagnostics.csv` applies the same summary to seeds 0, 1, 7, 21, 42, 84 and 123; split membership hashes are included for each seed.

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

## Measured official-data results

The latest complete official UCI workflow is recorded in GitHub Actions run [46063133152](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46063133152), on commit `03a81507efeb03c2085c9adcbf411de204e997c9`. It used the 30,000-row workbook, source dataframe SHA256 `e0950b3b66ead082139f09b01deddf92900bcd0486562bfe01f06cf9a88162f2`, and configured seed 42.

The prepared model-feature matrix contains 103 repeated feature groups, comprising 227 rows (124 additional occurrences after the first row of each group). Of these, 49 groups have conflicting target labels; those groups contain 113 rows (64 additional occurrences). All 30,000 rows are retained.

| Split | Rows | Defaults | Default rate | Rate deviation vs. full data | Repeated feature groups | Rows in repeated groups | Conflicting-label groups |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 18,000 | 3,982 | 22.1222% | +0.002222 pp | 57 | 135 | 37 |
| Validation | 6,000 | 1,327 | 22.1167% | −0.003333 pp | 23 | 46 | 6 |
| Test | 6,000 | 1,327 | 22.1167% | −0.003333 pp | 23 | 46 | 6 |

The 103 repeated-group size distribution is 86 groups of size 2, 13 groups of size 3 and 4 groups of size 4. Training received 55.34% of repeated groups and 59.47% of repeated-group rows; validation and test each received 22.33% of groups and 20.26% of repeated-group rows. The group-size allocation for configured seed 42 is:

| Group size | Total groups | Train | Validation | Test |
|---|---:|---:|---:|---:|
| 2 rows | 86 | 40 | 23 | 23 |
| 3 rows | 13 | 13 | 0 | 0 |
| 4 rows | 4 | 4 | 0 | 0 |
| **Total** | **103** | **57** | **23** | **23** |

### DQ-01 — Larger repeated groups are concentrated in training

**Finding:** All 13 groups of size three and all four groups of size four are assigned to training. Together, these 17 groups contain 55 rows: 38 non-default and 17 default observations. Of the 13 size-three groups, 11 have conflicting labels and two have a single label. Of the four size-four groups, two have conflicting labels and two have a single label. Validation and test therefore contain only size-two repeated groups.

**Why this occurs:** this is an expected consequence of the current greedy objective and ordering, not a hard-coded split rule or a group-integrity defect. Mixed-label groups are processed first and sorted largest-first; same-label repeated groups are then processed class by class and sorted largest-first. The allocator uses seeded random tie-breaks within equal-size groups. Its placement score considers per-class row counts against 60/20/20 targets for the repeated-group subset. It does not include an objective or constraint to distribute group counts or group sizes across partitions. Because the training target is 60% (three times either 20% target), the largest groups are considered while training has the largest per-class allocation capacity. On this dataset the greedy score assigns all 17 larger groups to train; the size-two groups then fill validation and test. The allocator is doing what its stated row/class-balancing objective asks it to do, but that objective does not make the group-size profile representative across splits.

This concentration does **not** indicate cross-split duplicate leakage: complete feature groups remain intact, all rows are assigned once, and the production split retains the exact 18,000/6,000/6,000 row counts. It is nevertheless a genuine limitation of the heuristic for downstream validation: train contains higher-multiplicity repeated patterns that validation/test do not. The 55 affected rows are 24.2% of all 227 repeated-group rows. The current evidence does not establish that this difference biases any model metric; model impact has not been measured.

**Seed diagnostic interpretation:** for seeds 0, 1, 7, 21, 42, 84 and 123, aggregate results are unchanged: train/validation/test contain 57/23/23 repeated groups, with size distributions `{2: 40, 3: 13, 4: 4}`, `{2: 23}` and `{2: 23}`; split row counts and default counts are also unchanged (18,000/6,000/6,000 rows and 3,982/1,327/1,327 defaults). The seven membership SHA256 values are distinct for each split, so the exact row membership changes with the seed even though the aggregate counts do not. These hashes are computed from source-row indices; they establish non-identical row membership but do not quantify overlap or identify which rows changed. The persisted diagnostics also do not contain per-seed group-ID assignments or pairwise group-membership overlap. In particular, the invariant size distributions show that the larger groups remain in train across all seven tested seeds. The diagnostics therefore demonstrate stable aggregate counts and seed-dependent row membership, not seed-balanced group-size allocation or quantified group-level stability.

**Disposition:** retain the current allocator. Do not change it merely to distribute group counts or force a 60/20/20 group-size profile: that would add a different objective not required by the current split contract and could worsen row/class balance, while splitting any identical-feature group would violate the leakage boundary. Keep DQ-01 as a documented medium-priority modelling limitation. Before treating model-validation conclusions as definitive, inspect the feature profile of the 17 larger groups and assess their influence using training-only or group-aware development diagnostics. Any future allocator change should require evidence that this profile materially harms the intended evaluation and must preserve whole groups, row integrity, reproducibility and the test-label boundary. No test-row labels or new test-label artefacts are introduced by this disposition.

Across diagnostic seeds 0, 1, 7, 21, 42, 84 and 123, the configured seed-42 membership remains the production split. The per-seed aggregate evidence and membership hashes are recorded in `seed_split_diagnostics.csv`; the configured group identities and their non-test label audit are in `duplicate_group_audit.csv`.

Seed-42 membership hashes:

| Split | SHA256 |
|---|---|
| Train | `cd6ce7af97867230e4e6754a2f422ceaa44785642c867deb66911056fb61d5b8` |
| Validation | `c45be8fe273c8d300d2d454a888b8a53cd285302b464ef3eb7bc7b1be2116b1b` |
| Test | `11bf2093f46ef15afd549bee3cca7c1010912b0d7146705da91d3d17d7a610ae` |

The canonical validation-label file contains 6,000 unique `row_key` values and the corresponding targets (4,673 non-default, 1,327 default). Its SHA256 is `94ee8fb84cf206e60328a52b206863ad4146d4736b4ea05adeff0ef2a5dd5552`. The row keys in this file match the validation rows in `split_indices.csv` exactly, independent of ordering. No test-label file is written or included in the artifact.

## Verification and known limitations

Run [46063133152](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46063133152) completed successfully on commit `03a81507efeb03c2085c9adcbf411de204e997c9`:
- Ruff: all checks passed.
- Pytest: 41 passed.
- Official UCI workbook acquisition and checksum verification: passed.
- EDA generation: passed.
- Real-data preprocessing, split evidence and seven-seed diagnostics: passed.
- EDA notebook execution: passed.
- Artifact upload (`creditguard-data-eda`): passed.

The split allocator is a deterministic greedy heuristic, not a proof of globally optimal stratification. Complete groups cannot be divided, so exact group allocation shares may be impossible even when row counts and target rates are well balanced. The observed repeated-group allocation is not identical to the requested 60/20/20 row split; the pipeline reports those allocation shares, group sizes and seed diagnostics rather than hiding the trade-off or splitting a feature group.

Model fitting, tuning, calibration, independent validation, serving and deployment remain outside this data workstream. Independent validation must retain its separate implementation and must not import the development package.
