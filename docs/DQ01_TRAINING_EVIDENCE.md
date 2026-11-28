# DQ-01 Training-Only Evidence Addendum

**Repository branch:** \`phase1/data-engineering\`  
**Analysis split:** configured seed 42  
**Scope:** training partition only; no validation or test rows were read  
**Machine-readable outputs:** \`data/processed/validation_sidecars/dq01_large_training_groups.csv\` and \`dq01_training_group_summary.json\`  
**Related handoff:** [DATA_PIPELINE_HANDOFF.md](DATA_PIPELINE_HANDOFF.md)

## 1. Question and method

DQ-01 concerns the concentration of repeated processed-feature groups of size three or four in the training partition. Group identity is the SHA256 digest of all 21 canonical processed model features. The key excludes the source ID, target, \`SEX\` and \`MARRIAGE\`. The allocator keeps every group intact, so each larger group appears in one partition only.

This addendum characterises the 17 larger groups from the training-side \`DataSplits\` fields only: \`X_train\`, \`y_train\`, \`sensitive_train\`, \`row_keys_train\` and \`duplicate_group_ids_train\`. The implementation validates alignment and checks that every member of a group has the same 21-feature vector. It does not access \`X_validation\`, \`y_validation\`, \`X_test\` or any test-sensitive/group fields.

Feature summaries below are across the 17 distinct group profiles (one vector per group), not the 55 rows. Target and sensitive composition is counted across all 55 member rows.

## 2. Group and target composition

| Measure | Result |
|---|---:|
| Training partition | 18,000 rows |
| Training defaults | 3,982 (22.12%) |
| Larger groups | 17 |
| Group-size profile | 13 groups of 3; 4 groups of 4 |
| Rows in larger groups | 55 (0.306% of training rows) |
| Non-default rows in larger groups | 38 |
| Default rows in larger groups | 17 |
| Default rate in larger groups | 30.91% |
| Difference from training default rate | +8.79 percentage points |
| Groups with conflicting target labels | 13 |
| Rows in conflicting-label groups | 41 |

Composition by size and target-conflict status:

| Group size | Conflict status | Groups | Rows | Non-default | Default |
|---:|---|---:|---:|---:|---:|
| 3 | Conflicting labels | 11 | 33 | 18 | 15 |
| 3 | Single label | 2 | 6 | 6 | 0 |
| 4 | Conflicting labels | 2 | 8 | 6 | 2 |
| 4 | Single label | 2 | 8 | 8 | 0 |
| **Total** | | **17** | **55** | **38** | **17** |

Thus 13 groups (41 rows) contain both outcomes, and the remaining four groups (14 rows) contain only non-default outcomes. Conflicting groups have 24 non-default and 17 default labels.

## 3. Predictive-feature profile

All members of a duplicate group share the same 21 model-feature values by construction. Across the 17 distinct group profiles, the observed values are:

| Feature(s) | Distinct group-profile values / range |
|---|---|
| \`LIMIT_BAL\` | 7 values; 20,000–360,000; median 210,000 |
| \`EDUCATION\` | 1 or 2 |
| \`AGE\` | 12 values; 23–49; median 29 |
| \`PAY_1\` | -2, 1 or 2 |
| \`PAY_2\` | -2 or 2 |
| \`PAY_3\`–\`PAY_6\` | -2 or 4 in each column |
| \`BILL_AMT1\`–\`BILL_AMT6\` | 0 or 1,650 in each column |
| \`PAY_AMT1\`–\`PAY_AMT6\` | 0 in every group profile |

The larger repeated patterns therefore occupy a narrow profile: low diversity in bill amounts and repayment amounts, with more variation in credit limit, age and repayment-status codes. This is a descriptive profile, not a claim that these values are erroneous or economically impossible. The source dataset’s documentation and limitations still apply.

## 4. Sensitive-attribute composition

Sensitive attributes are intentionally excluded from the duplicate-group key and model matrix. Across the 55 member rows:

| Attribute | Category | Rows | Share |
|---|---:|---:|---:|
| \`SEX\` | 1 | 20 | 36.36% |
| \`SEX\` | 2 | 35 | 63.64% |
| \`MARRIAGE\` | 1 | 19 | 34.55% |
| \`MARRIAGE\` | 2 | 36 | 65.45% |

No \`MARRIAGE=3\` observations occur in these 55 rows. At group level, 11 of 17 groups have more than one \`SEX\` value, 11 have more than one \`MARRIAGE\` value, and nine vary in both. Identical model inputs can therefore correspond to records with different sensitive attributes. The group CSV keeps these counts separate from features so independent validation can test fairness and challenge questions without feeding sensitive fields into the estimator.

## 5. Development-workflow assessment

This finding is not a split-correctness defect: no group is split across partitions, and the larger groups’ training allocation follows the documented largest-first greedy heuristic. The 55 rows are only 0.306% of the 18,000-row training set. On volume alone, they are not a material blocker to starting or continuing development.

The concentration is still worth carrying into model review because:

- The larger-group default rate is 8.79 percentage points above the overall training rate.
- 13 of 17 groups have conflicting outcomes despite identical model features.
- Sensitive attributes vary within many of these feature-identical groups.
- The larger groups have no repeated-group counterpart in validation or test under this split, so their duplicate multiplicity profile cannot be directly compared there.

These observations justify explicit group-aware cross-validation using the supplied training group IDs, review of influential or contradictory cases, and subgroup/fairness challenge using the separate sensitive-attribute sidecars. They do **not** quantify model-impact or fairness-impact. Those require downstream candidate models and independent validation and were not performed in this task.

## 6. Disposition

**Retain the current grouped allocator.** Do not add group-count or group-size quotas merely to spread these 17 groups across partitions. No allocation correctness defect has been demonstrated, and no measured model-performance harm justifies changing the allocation objective. Preserve DQ-01 as a documented representativeness limitation for model development and independent validation.

The analysis is reproducible from the CI-generated training-only profile CSV and summary JSON. The summary records \`test_data_used: false\`; the sidecar manifest separately confirms that test rows, features, labels, sensitive attributes and duplicate-group IDs were not exported.
