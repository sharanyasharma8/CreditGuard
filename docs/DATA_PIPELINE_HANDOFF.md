# CreditGuard Data Pipeline Handoff

**Source branch:** \`phase1/data-engineering\`  
**Implementation PR:** [#7](https://github.com/sharanyasharma8/CreditGuard/pull/7)  
**Independent data-quality review:** [#13](https://github.com/sharanyasharma8/CreditGuard/pull/13)

This document is the authoritative handoff for the data-engineering implementation. The older \`phase1/data-pipeline\` branch is divergent and is not an implementation source for this handoff.

## 1. Entry point and responsibilities

After acquiring the official source workbook, use the repository-root entry point:

\`\`\`python
from development.data import load_and_split_data

splits = load_and_split_data()
\`\`\`

This reads \`params.yaml\`, loads and validates the source workbook through the shared audit loader, prepares aligned model inputs and metadata, creates deterministic grouped splits, and writes split evidence under \`data/processed/\`.

The lower-level functions \`prepare_dataset(raw_dataframe)\` and \`create_data_splits(prepared)\` are available for controlled data-engineering work and synthetic tests. \`PreparedDataset\` is an intermediate object and retains the complete target series in memory. It is not the downstream model-development contract. Model-development callers should use \`load_and_split_data()\` and the returned \`DataSplits\`, rather than retaining or inspecting \`PreparedDataset.y\`.

Workstream responsibilities:
- **Data engineering:** source acquisition/audit, schema validation, documented transformations, feature construction, grouped split creation and immutable split evidence.
- **Model development:** training-only fitting and cross-validation, candidate tuning, validation-based model selection and calibration. Consume the documented \`DataSplits\` contract; do not recompute row keys or duplicate-group IDs.
- **Independent validation:** retain a separate implementation and do not import the \`development\` package. Use the agreed validation evidence contract rather than relying on development-only objects.

The older branch's unique \`docs/ACCOUNT2_HANDOFF.md\` usefully made these ownership boundaries and downstream requirements explicit. That documentation guidance is preserved here. Its obsolete claims about duplicate identity (which included target labels) and a public \`y_test\` attribute are intentionally not carried forward. No implementation from the divergent branch has been merged or rebased into this branch.

## 2. Model input and DataSplits contract

The canonical model matrix contains these 21 columns, in this order:

\`\`\`text
LIMIT_BAL, EDUCATION, AGE,
PAY_1, PAY_2, PAY_3, PAY_4, PAY_5, PAY_6,
BILL_AMT1, BILL_AMT2, BILL_AMT3, BILL_AMT4, BILL_AMT5, BILL_AMT6,
PAY_AMT1, PAY_AMT2, PAY_AMT3, PAY_AMT4, PAY_AMT5, PAY_AMT6
\`\`\`

\`DataSplits\` exposes:

| Contract | Attributes |
|---|---|
| Features | \`X_train\`, \`X_validation\`, \`X_test\` |
| Row-level targets | \`y_train\`, \`y_validation\`; deliberately no \`y_test\` |
| Sensitive attributes | \`sensitive_train\`, \`sensitive_validation\`, \`sensitive_test\` (SEX and MARRIAGE, separately from X) |
| Stable row keys | \`row_keys_train\`, \`row_keys_validation\`, \`row_keys_test\` |
| Duplicate group IDs | \`duplicate_group_ids_train\`, \`duplicate_group_ids_validation\`, \`duplicate_group_ids_test\` |
| Split evidence | \`indices\`, \`hashes\`, \`summary\`, \`duplicate_summary\`, \`strategy\` |
| Evidence paths | split manifest, split indices, validation labels, duplicate-group audit and seed diagnostics |

Each metadata Series is copied from the same source-row positions as its matching feature frame and retains the matching index. In particular, \`duplicate_group_ids_train\` is aligned with \`X_train\` and \`y_train\`; use it for group-aware training folds (for example, \`StratifiedGroupKFold\`) so repeated processed-feature groups are not divided across CV folds. Keep the complete preprocessing-plus-estimator pipeline inside cross-validation so each fold fits its transformations only on that fold's training rows.

The canonical row key is \`uci-\` plus the source ID zero-padded to at least five digits (for example, \`uci-00001\`). It is metadata only and never enters X. Use the supplied keys and group IDs; do not independently regenerate, reset or reorder them before joins.

## 3. Preprocessing and source lineage

- \`ID\` is excluded from X and is used to derive the stable row key.
- \`SEX\` and \`MARRIAGE\` are held in a separate, row-aligned sensitive-attribute frame; neither is a model feature.
- \`AGE\` and \`EDUCATION\` remain in X.
- Source \`PAY_0\` is mapped to model column \`PAY_1\` on a working copy. The raw workbook is not modified; the mapping is recorded in the manifest.
- \`EDUCATION\` values 0, 5 and 6 are mapped to 4; \`MARRIAGE\` value 0 is mapped to 3. Counts are recorded.
- PAY status codes -2, -1 and 0 are retained. Their undocumented meanings are assumptions; they are not silently reinterpreted as literal month counts.
- Negative \`BILL_AMT\` and \`PAY_AMT\` values are preserved. Negative bill counts are recorded by column.
- No source rows are deleted.

The grouping key is computed from all 21 final processed model-feature columns after the recoding and column mapping. It excludes ID, target, SEX and MARRIAGE. Thus rows with identical predictive inputs are grouped together even when their target labels or sensitive values differ. Groups with conflicting labels remain intact; their labels are neither collapsed nor selected.

## 4. Grouped split method

The configured split fractions and seed are read from \`params.yaml\`: train 60%, validation 20%, test 20%, seed 42. The diagnostic seeds are 0, 1, 7, 21, 42, 84 and 123; the diagnostics do not change the configured production split.

The allocator:
1. Builds complete processed-feature groups and counts the target labels within each group.
2. Allocates mixed-label groups intact, largest first; seeded random values break equal-size ordering ties.
3. Allocates same-label repeated groups class by class, also largest first, using seeded random values only for equal-size ties.
4. For each candidate split, evaluates the proposed group placement using the per-class row-count score in \`_allocation_score\`. The score is squared deviation from the repeated subset's 60/20/20 class targets, normalised by the total count for each class.
5. Assigns singleton rows to fill the full-dataset per-class targets.
6. Validates that every source row is assigned once, row positions do not overlap, and no processed-feature group crosses partitions.

This is a deterministic greedy heuristic, not a global optimiser. It prioritises row/class balance and group integrity. It has no quota or score term for the number of repeated groups or for their size distribution. Consequently, it does not promise that the repeated-group size profile will be representative across train, validation and test.

## 5. Official-data split evidence

The latest successful full official-data workflow available before this documentation update is [run 46063133152](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46063133152), executed against implementation commit \`03a81507efeb03c2085c9adcbf411de204e997c9\`. It acquired and prepared the 30,000-row UCI workbook with source dataframe SHA256 \`e0950b3b66ead082139f09b01deddf92900bcd0486562bfe01f06cf9a88162f2\`. The implementation is unchanged by the later documentation-only commits; the next PR CI run should verify this handoff revision as well.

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

The workflow writes the following files under \`data/processed/\` and uploads them in \`creditguard-data-eda\`:

| File | Purpose |
|---|---|
| \`split_manifest.json\` | Source and row-key hashes, feature-group definition, transformations, seed, split membership hashes and per-split aggregates |
| \`split_indices.csv\` | One row per source row: source index, row key, split and duplicate-group ID; no target column |
| \`split_summary.csv\` | Per-split row counts, class counts/rates, repeated-group counts/shares, size distribution and conflict counts |
| \`validation_labels.csv\` | Canonical validation \`row_key,target\` pairs only |
| \`duplicate_group_audit.csv\` | One row per repeated feature group; test-group target counts and conflict flags are blank |
| \`seed_split_diagnostics.csv\` | Aggregate allocation metrics and row-membership hashes for the diagnostic seeds |

The canonical validation-label file contains 6,000 unique row keys and targets, sorted by row key. Its SHA256 is \`94ee8fb84cf206e60328a52b206863ad4146d4736b4ea05adeff0ef2a5dd5552\`. Join validation predictions by row key and require a one-to-one join; do not rely on row order.

The downstream \`DataSplits\` interface deliberately does not expose \`y_test\`, and no row-level test-label file is persisted or uploaded. The split-index CSV contains no target column, and the duplicate-group audit masks target counts/conflict flags for test groups. **This is a row-level boundary, not total concealment of test-label information:** \`DataSplits.summary\`, the manifest and seed diagnostics retain aggregate test class counts/rates (and applicable group-level aggregate counts) as split-stratification evidence. The intermediate \`PreparedDataset\` also retains the full target series in memory for split construction. Downstream model development must use \`load_and_split_data()\`, not use \`PreparedDataset.y\` or aggregate test outcomes to select models, tune thresholds or calibrate. Test performance must be computed only through the separately approved final-evaluation process. If policy later requires hiding even aggregate test outcomes, that would require a separately reviewed change to the evidence contract.

## 7. Feature pipelines and downstream model requirements

The factories in \`development.features\` return unfitted scikit-learn objects:

\`\`\`python
from development.features import build_model_pipeline
from sklearn.linear_model import LogisticRegression

pipeline = build_model_pipeline(
    "logistic_regression",
    LogisticRegression(max_iter=1000, random_state=42),
)
pipeline.fit(splits.X_train, splits.y_train)
validation_scores = pipeline.predict_proba(splits.X_validation)[:, 1]
\`\`\`

Fit preprocessing and estimators on training data only. During cross-validation, pass the complete pipeline to the CV/search object so preprocessing is fitted within each fold. Reuse the fitted pipeline to score validation data; do not fit transformers on validation or test.

| Factory | Behaviour |
|---|---|
| \`build_preprocessor("logistic_regression")\` | Scales numeric columns and one-hot encodes EDUCATION with unseen-category handling |
| \`build_preprocessor("random_forest")\` | Passes all 21 columns through without scaling |
| \`build_preprocessor("xgboost")\` | Passes all 21 columns through without scaling |
| \`build_feature_pipeline(name)\` | Preprocessing-only unfitted pipeline |
| \`build_model_pipeline(name, estimator)\` | Preprocessing plus estimator |
| \`transformed_feature_names(fitted_pipeline)\` | Names transformed columns from a fitted pipeline |

The pre-registered candidate-selection rule is maintained in \`config/validation_criteria.yaml\`, not redefined here: training CV uses negative log loss as the primary metric; validation ROC-AUC is secondary with a 0.005 tolerance to the best candidate; selection follows the registered simplicity order (Logistic Regression, Random Forest, XGBoost) and requires validation calibration slope 0.9–1.1. Null test acceptance thresholds are unresolved, not passing. Do not use test data for model selection, calibration or threshold tuning, and do not change registered criteria after test results are viewed.

## 8. Source limitations and checksum interpretation

- The source describes credit-card defaults in Taiwan in 2005. Results do not establish suitability for contemporary customers, other geographies or any specific institution.
- No suitable observation-date field is available, so an out-of-time split cannot be created from this dataset.
- UCI does not publish an authoritative SHA256 checksum for the workbook. The acquisition manifest's recorded workbook/archive SHA256 values identify the retrieved bytes and support subsequent integrity and reproducibility checks; they are not an independent authenticity check against a UCI-published digest.
- The source documentation does not define repayment codes -2 and 0. They remain explicit modelling assumptions.
- The greedy allocator is deterministic for a given seed but is not globally optimal. Indivisible feature groups constrain group-size and group-share representativeness even where row counts and target rates are very close to their requested values.

## 9. Verification

The latest full real-data verification before this handoff update is [GitHub Actions run 46063133152](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46063133152) on implementation commit \`03a81507efeb03c2085c9adcbf411de204e997c9\`. It reported:
- Ruff: all checks passed.
- Pytest: 41 passed.
- Official UCI acquisition and workbook integrity checks: passed.
- EDA table/figure generation: passed.
- Real-data preprocessing, split evidence and seven-seed diagnostics: passed.
- EDA notebook execution: passed.
- Artifact upload (\`creditguard-data-eda\`): passed.

Run locally from the repository root:

\`\`\`bash
python -m pip install -r requirements-dev.txt
ruff check .
pytest -q
python scripts/download_data.py
python scripts/run_eda.py
PYTHONPATH=src python -c "from development.data import load_and_split_data; s = load_and_split_data(); print(s.summary.to_string(index=False))"
jupyter nbconvert --to notebook --execute notebooks/01_eda.ipynb --output /tmp/01_eda.executed.ipynb --ExecutePreprocessor.timeout=300
\`\`\`

Model fitting, tuning, calibration, independent validation, serving and deployment are outside this data-engineering workstream.