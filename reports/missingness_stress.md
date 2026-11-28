# CreditGuard Missingness and Input-Quality Stress Assessment

**Assessment version:** 1.0  
**Release base synchronized:** `744659baf9eadb54b2648c324040c158f683b61e` (normal two-parent merge)  
**Seed:** 42  
**Synthetic rows:** 600  
**Required model features:** 21  
**Execution scope:** synthetic validation-shaped inputs only. No real validation labels, model predictions or final-test outcomes were used.

## Executive result

- **55 deterministic scenarios** executed.
- **55/55** scenarios preserved duplicate-group lineage.
- Clean baseline: **600 accepted, 0 rejected**.
- Imputation: **not applied**. Prediction scoring: **not run**.
- Predictive robustness: **not assessed**. Rejected inputs were not scored.

The fail-closed input policy requires all 21 canonical prediction features. Missing, non-finite, non-numeric, malformed or out-of-domain values are rejected. No boundary imputation, string coercion or undocumented repair is permitted.

## Row-level missingness

Each selected row received one null required feature. The seeded selection and feature assignment are deterministic.

| Target rows affected | Rows rejected | Rejection rate |
|---:|---:|---:|
| 6 (1%) | 6 | 1.00% |
| 30 (5%) | 30 | 5.00% |
| 60 (10%) | 60 | 10.00% |
| 120 (20%) | 120 | 20.00% |

## Individual-feature deletion

Each feature was made null for all 600 rows, one feature at a time. Every scenario rejected 600/600 rows (100%); no prediction was attempted.

| Feature | Rejected rows | Rejection rate |
|---|---:|---:|
| LIMIT_BAL | 600 | 100% |
| EDUCATION | 600 | 100% |
| AGE | 600 | 100% |
| PAY_1 through PAY_6 | 600 each | 100% each |
| BILL_AMT1 through BILL_AMT6 | 600 each | 100% each |
| PAY_AMT1 through PAY_AMT6 | 600 each | 100% each |

## Combined missingness, invalid values and schema stress

| Scenario | Affected rows | Rejected rows | Rejection rate |
|---|---:|---:|---:|
| Six repayment features null in 10% of rows | 60 | 60 | 10.00% |
| Six bill and six payment amount features null in 5% of rows | 30 | 30 | 5.00% |
| LIMIT_BAL, EDUCATION, AGE and PAY_1 null in 5% of rows | 30 | 30 | 5.00% |
| All six repayment features NaN in every row | 600 | 600 | 100.00% |
| Null, NaN, +Inf, -Inf or non-numeric injected (one row per feature) | 21 per case | 21 per case | 3.50% per case |
| Individual invalid domain or malformed repayment-status checks | 1 per case | 1 per case | 0.17% per case |
| Required column missing, unexpected SEX column, or feature-order drift | 600 per case | 600 per case | 100.00% per case |

The amount-domain rule is deliberately conservative: LIMIT_BAL must be positive, EDUCATION must be 1–4, AGE must be 18–100, and PAY_1–PAY_6 must be integer codes in [-2, 9]. Amount fields must be finite numeric values, but no additional bill/payment ranges are invented. Negative bill/payment values are not rejected solely for being negative.

## Clean-input audit of all 21 features

Every required feature has zero nulls, NaNs, positive/negative infinities, non-numeric values, invalid fractional integers or out-of-range values in the synthetic clean baseline.

## Duplicate-group preservation

The synthetic baseline contains **500 distinct feature groups**, including **100 repeated groups covering 200 rows**.

For every scenario, original row keys and original feature-hash group IDs are carried as immutable lineage metadata. They are not recalculated after feature corruption. The check detects row loss, extra rows, duplicate row keys and group reassignment. All **55/55** scenarios passed.

## Serving API contract cross-check (release-integrated; read-only)

- Serving branch head tested: `fd1a4e2bf20e3812548be53c1725be7b42b1404b`.
- PR #10 was merged into `release/creditguard-integrated` in commit `744659baf9eadb54b2648c324040c158f683b61e`.
- Serving API validation workflow [46182682971](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46182682971) completed successfully on the exact serving head; all three jobs passed, covering API tests, canonical trained-artifact compatibility and Docker/Compose smoke.
- The Pydantic request schema requires the canonical 21 input features and forbids unexpected fields.
- EDUCATION, AGE and repayment-status fields use strict integer/domain checks; amount features accept only finite JSON numbers.
- Invalid request payloads return **HTTP 422** with error code **validation_error**.
- This is cross-component evidence from the integrated serving release, not a claim that serving tests ran on this missingness feature PR. No serving code was modified.

## Interpretation and limitations

- The synthetic sample does not estimate missingness prevalence in UCI or in a live customer population.
- The reported rejection rates measure input-contract behavior, not predictive robustness. Inputs rejected by the contract were not scored.
- No imputation, model fitting, retraining, tuning or threshold selection was performed.
- No data acquisition, EDA, real validation evaluation or final-test access was performed.
- DQ-01 remains an accepted **Medium** representativeness limitation, not cross-split leakage. This work does not modify the grouped allocator and does not establish model-performance or fairness impact.

## Reproduction

Run from the repository root:

PYTHONPATH=src python scripts/run_missingness_stress.py --seed 42 --rows 600 --output-dir reports

The command writes reports/missingness_stress.json and reports/missingness_stress.md.
