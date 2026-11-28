# Independent Data Quality Review

**Review date:** 28 November 2026  
**Repository:** `sharanyasharma8/CreditGuard`  
**Scope:** Data acquisition, exploratory data analysis, preprocessing, duplicate-aware splitting and persisted split evidence in PR [#7](https://github.com/sharanyasharma8/CreditGuard/pull/7).  
**Reviewed implementation revision:** `28c066294de346c32a53f8ac425fa7f2159f3d7d` (two documentation-only commits after the previously reviewed implementation; no data-preparation code changed)  
**Verification run:** [GitHub Actions run 46063133152](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46063133152), completed successfully on the reviewed revision.  
**Review mode:** Read-only. No data-pipeline implementation or tests were changed for this review.

## Executive conclusion

**Recommendation: ready for technical integration with one medium-priority follow-up; not yet an unconditional sign-off on holdout representativeness.**

The reviewed pipeline successfully acquires the official UCI workbook, preserves the source, applies the documented transformations, separates sensitive fields from the model matrix, and assigns all rows to exactly one split. The current CI run passed Ruff, all 41 tests, official UCI acquisition, EDA generation, real-data split preparation, notebook execution and artifact upload. Checksums for the persisted validation-label, duplicate-group-audit and seed-diagnostic files match the split manifest.

The central issue is not leakage: **no processed-feature duplicate group crosses train, validation or test.** It is the composition of the repeated-group subset. All 13 groups of size three and all four groups of size four are assigned to training; validation and test contain only size-two groups. This pattern is repeated across all seven diagnostic seeds. It does not invalidate the split by itself, but it means validation and test do not contain the larger repeated patterns present in training. That should be investigated and explicitly accepted before model-performance results are treated as definitive.

## 1. Evidence reviewed

The review covered the current PR #7 revision and the successful workflow artifact `creditguard-data-eda` (artifact ID `15228509621`).

Code and documentation reviewed:

- `scripts/download_data.py`
- `scripts/run_eda.py`
- `src/common/data_audit.py` and `src/common/data_schemas.py`
- `src/development/data.py` and `src/development/features.py`
- `tests/unit/test_data_pipeline.py`
- `data/README.md`, `docs/DATA_HANDOFF.md`, `docs/DATA_PIPELINE_HANDOFF.md`, `docs/assumptions_and_limitations.md` and `docs/DECISIONS.md`

Persisted evidence inspected:

- `data/raw/dataset_manifest.json`
- `data/processed/split_manifest.json`
- `data/processed/split_indices.csv`
- `data/processed/split_summary.csv`
- `data/processed/validation_labels.csv`
- `data/processed/duplicate_group_audit.csv`
- `data/processed/seed_split_diagnostics.csv`
- The ten generated EDA tables and sixteen figures.

The workflow reports Ruff passing and **41 tests passing**. The official dataset download, EDA tables/figures, data preparation, split evidence generation, notebook execution and artifact upload all completed successfully. This is meaningful real-data workflow evidence, not only synthetic unit-test evidence.

## 2. Acquisition, source integrity and EDA

The pipeline downloads the original XLS workbook from the [official UCI Machine Learning Repository dataset 350 page](https://archive.ics.uci.edu/dataset/350/default%2Bof%2Bcredit%2Bcard%2Bclients) via UCI's archive URL. The acquisition code checks the HTTP response and archive size, extracts exactly one XLS member, verifies its size and legacy XLS signature, computes SHA256 hashes for both archive and workbook, and only replaces the raw workbook after extraction checks succeed. When an existing workbook is reused, its checksum is compared with the recorded manifest.

The CI-generated manifest records:

| Item | Recorded value |
|---|---|
| Downloaded archive size | 5,539,494 bytes |
| Archive SHA256 | `56c885f84457f6680f8438f02bfcdac9579323d8a94465ee5f26e32baa727602` |
| Extracted workbook size | 5,539,328 bytes |
| Workbook SHA256 | `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933` |

UCI does not publish an authoritative SHA256 digest for this file. The recorded hashes therefore support byte-integrity checks and reproducibility after acquisition; **they do not independently authenticate the workbook against a UCI-published checksum**. The project documentation correctly makes this distinction. The raw XLS itself is not included in the uploaded workflow artifact, so this review verified the manifest and acquisition implementation rather than independently re-hashing the downloaded workbook bytes.

The EDA workflow measured **30,000 rows and 25 columns** (ID, 23 explanatory features and target). It found no missing values in any of the 25 columns and no invalid target values. The target contains 23,364 non-default observations (77.88%) and 6,636 defaults (22.12%).

The EDA audit reports 35 duplicate rows after the first occurrence (70 rows in duplicate groups) when comparing source rows after excluding ID. That count is not inconsistent with the larger prepared-feature duplicate audit below: the two checks use different definitions. The source EDA comparison still includes target, SEX and MARRIAGE, while the split grouping is calculated on the final recoded model features and excludes those fields.

## 3. Preprocessing and model-feature boundary

The transformations in the implementation match the documented decisions and the measured source counts.

| Field / decision | Observed or implemented treatment | Review |
|---|---|---|
| ID | Used to create stable `row_key` metadata; excluded from the model matrix | Appropriate |
| SEX and MARRIAGE | Kept in a separate, row-aligned sensitive-attribute frame; excluded from the 21 model columns | Appropriate |
| AGE and EDUCATION | Retained as model inputs | Matches project specification |
| EDUCATION | Values 0 (14 rows), 5 (280) and 6 (51) recoded to 4 | Explicitly counted and tested |
| MARRIAGE | Value 0 (54 rows) recoded to 3 | Explicitly counted and tested |
| PAY_0 | Renamed to PAY_1 on a working copy; the raw source frame is not modified | Appropriate mapping |
| PAY status values | Values -2, -1 and 0 retained without invented semantic interpretation | Conservative; modelling treatment remains an assumption |
| Negative BILL_AMT and PAY_AMT | Preserved; negative bill counts are recorded by column | Appropriate; no unsupported cleaning |

The final model matrix contains 21 columns: `LIMIT_BAL`, `EDUCATION`, `AGE`, `PAY_1`–`PAY_6`, `BILL_AMT1`–`BILL_AMT6` and `PAY_AMT1`–`PAY_AMT6`. The feature-pipeline factories are unfitted. Logistic Regression uses numeric scaling and one-hot encoding for EDUCATION; Random Forest and XGBoost pass the 21 prepared columns through. Fitting is left to the training workflow, so the design permits preprocessing to be fitted on training folds rather than on the full dataset.

Negative bill values are present in all six bill columns (590–688 rows per column, approximately 1.97%–2.29%) and are preserved. UCI's variable information defines PAY=-1 as pay duly and values 1–9 as delay levels, but does not define -2 or 0. The project correctly avoids silently assigning meanings to those codes. However, retaining the values as numeric inputs still imposes an ordering/numeric representation in the candidate models; this is a modelling assumption that should be challenged through later sensitivity and explainability work, not silently treated as settled semantics.

No suitable observation-date column is present. A chronological out-of-time split cannot be constructed from this source, and the project appropriately records that limitation. The source concerns Taiwan credit-card defaults in 2005; results should not be represented as contemporary or institution-specific credit-risk evidence.

## 4. Split integrity and duplicate-group evidence

The split manifest and runtime checks define a duplicate group using a SHA256 digest of the **21 final processed model features**. ID, target, SEX and MARRIAGE are excluded from the key. Consequently, rows with identical predictive inputs remain in one partition even if their target or sensitive-field values differ. No rows are deleted and conflicting target labels are retained.

The real-data audit found:

- **103** repeated feature groups, containing **227** rows (124 additional occurrences after the first).
- **49** repeated feature groups with conflicting target labels, containing **113** rows (64 additional occurrences after the first).
- Group sizes: 86 groups of size two, 13 groups of size three and four groups of size four.

The configured seed-42 split is:

| Split | Rows | Defaults | Default rate | Repeated groups | Rows in repeated groups | Conflicting-label groups |
|---|---:|---:|---:|---:|---:|---:|
| Train | 18,000 | 3,982 | 22.1222% | 57 | 135 | 37 |
| Validation | 6,000 | 1,327 | 22.1167% | 23 | 46 | 6 |
| Test | 6,000 | 1,327 | 22.1167% | 23 | 46 | 6 |

The row counts are exactly 60/20/20. The default-rate deviations from the full-data rate of 22.12% are only +0.002222 percentage points in train and -0.003333 percentage points in validation and test.

The persisted split-index file contains 30,000 rows with unique source-row indices and row keys. Independent inspection found **zero duplicate-group IDs assigned to more than one split**. The runtime split validator also checks that every source row is assigned exactly once, that row positions do not overlap, and that feature groups do not cross partition boundaries.

The validation-label file contains exactly 6,000 unique row keys and their targets. Its SHA256 matches the value in the split manifest. The duplicate-group audit and seed-diagnostic CSV hashes also match their manifest values. The test-label file is not written; the split-index file contains no target column; the downstream `DataSplits` interface does not expose `y_test`. The group audit masks target counts and conflict flags for test groups.

## 5. Finding DQ-01 — repeated-group size profile is concentrated in training

**Severity: Medium — follow-up required before final model-validation conclusions.**

The group-size allocation is:

| Group size | Total groups | Train | Validation | Test |
|---|---:|---:|---:|---:|
| 2 rows | 86 | 40 | 23 | 23 |
| 3 rows | 13 | 13 | 0 | 0 |
| 4 rows | 4 | 4 | 0 | 0 |
| **Total** | **103** | **57** | **23** | **23** |

Thus, every group of size three or four is in training. Those 17 groups represent 16.5% of repeated groups and 55 of the 227 repeated-group rows. Validation and test contain only size-two groups.

This outcome is consistent across all seven diagnostic seeds (0, 1, 7, 21, 42, 84 and 123). The row-membership hashes change across seeds, but the group counts and group-size distribution remain the same. The diagnostics therefore demonstrate seed-dependent membership, but they do **not** demonstrate that the group-size profile is seed-balanced.

The implementation assigns conflicting groups first, then same-label repeated groups, sorting each set from larger to smaller and greedily assigning each complete group to the split that minimises the class-allocation score. It then uses singleton rows to fill the overall per-class row targets. This is a deterministic heuristic, not an optimisation proof. The observed profile is a repeatable property of this heuristic on this dataset, not evidence of cross-split leakage.

**Why it matters:** all partitions have excellent row-level target balance, but only training contains the higher-multiplicity repeated feature patterns. These rows can receive more effective weight in training than analogous patterns receive in validation/test. The affected set is small relative to the full 30,000-row dataset, so the practical impact may be limited; this review does not establish that it biases model metrics. Nevertheless, the present validation/test partitions do not mirror the repeated-group size profile seen in training.

**Recommended action:** retain the current split for now; do not force arbitrary 60/20/20 group-count quotas. Before final model results are signed off, add a focused diagnostic of the 17 larger groups (their target composition and feature profile) and assess whether their concentration is material to model development or evaluation. Only consider a different group-allocation approach if that analysis establishes a real problem. Any alternative must preserve complete groups, row integrity, reproducibility and the test boundary, and must be simpler to explain than the current heuristic.

## 6. Other boundary notes

- **Aggregate test-label information:** although no row-level test targets or test-label file are exposed, the split summary, split manifest and seed diagnostics contain aggregate test class counts/rates and conflict counts. These values are stratification evidence, not model-performance results, and no test metrics are calculated in this workflow. The downstream process must not use them for candidate selection, calibration or threshold tuning. If the project's test boundary is intended to hide even aggregate outcomes, those aggregates should be withheld from shared diagnostics.
- **Undocumented repayment codes:** preservation of -2 and 0 is preferable to inventing their meaning. Their numeric treatment in each model should remain an explicit assumption and be challenged in later validation.
- **Historical source and no OOT split:** no data-engineering defect, but a material limit on how broadly results can be generalised.

## 7. Readiness decision

The acquisition, preprocessing and split pipeline is **technically ready for integration**, subject to the normal PR review and with DQ-01 kept open as a medium-priority follow-up. Evidence supports correct source handling, explicit transformations, sensitive-feature separation, reproducible outputs, complete row allocation and no cross-split duplicate-group leakage.

This is **not** an approval of the eventual model, validation results or real-world credit use. Before a final model-validation conclusion, the project owner should document an evidence-based disposition of DQ-01 and ensure the aggregate test information is not used to tune or select models.

The review favours a compact, understandable pipeline with clearly separated responsibilities. Do not add a more elaborate allocator or refactor solely for appearance. Any added split logic must address a measured issue, be easy to explain, and be tested against meaningful edge cases. Simplicity must not compromise row integrity, group integrity or the test boundary.


## Addendum — current data-engineering handoff review (28 November 2026)

The data-engineering branch now points to `28c066294de346c32a53f8ac425fa7f2159f3d7d`. Comparison with the implementation revision previously reviewed (`03a81507efeb03c2085c9adcbf411de204e997c9`) shows exactly two commits affecting only `docs/DATA_PIPELINE_HANDOFF.md`; the data-preparation implementation and tests were not changed. The updated handoff was reviewed and now documents the observed profile of all 17 larger repeated groups (13 size-three and four size-four groups, 55 rows total, 38 non-default and 17 default outcomes), the seven-seed aggregate stability, and the fact that seed-specific row-membership hashes differ.

The updated document also makes the intermediate `PreparedDataset` versus downstream `DataSplits` boundary explicit, records that the current greedy allocator has no repeated-group size quota, and clarifies that aggregate test-stratification counts remain in split metadata even though row-level test labels are not exported and `DataSplits` does not expose `y_test`. These clarifications are consistent with the source interface and do not alter the earlier finding.

The latest PR #7 CI on the updated branch, [run 46134112503](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46134112503), completed successfully. The earlier full official-data evidence in [run 46063133152](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46063133152) remains the referenced real-data split/EDA artifact; because the intervening changes were documentation-only, no new allocator or transformation behaviour is being inferred from them.

**DQ-01 remains an accepted, documented medium-priority limitation, not a resolved model-performance issue.** Retain the existing allocator. The next useful evidence is a focused analysis of the 17 larger groups using training-only/development diagnostics and, where relevant, validation-only sidecar inputs. Do not use test labels or aggregate test outcomes to tune, select, calibrate or threshold models. Any change to the group allocator requires demonstrated correctness or representativeness need, an explicit decision, and tests proving row integrity, complete group assignment, reproducibility and the test-data boundary.

## CI scope

This pull request changes only this Markdown assessment. Its report-integrity check validates the document structure and patch whitespace; data acquisition, split-generation and sidecar checks remain attached to implementation PR #7. The report-integrity check deliberately preserves valid Markdown hard line breaks while checking UTF-8 structure and review-scope markers.
