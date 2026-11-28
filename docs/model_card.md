# CreditGuard Model Card

**Inventory ID:** CG-DEFAULT-PD-001  
**Status:** Educational development candidate; not approved for real lending use  
**Review date:** 29 November 2026  
**Evidence base:** `release/creditguard-integrated` @ `5d4e37ac82b4b46651bd14ad5b9a340d0139b0f1`

## Model overview

CreditGuard is a binary classifier for the historical UCI Default of Credit Card Clients target (`default payment next month`). The output is a model-estimated probability score for the one-month historical default label. It is not an approved credit decision or calibrated probability for a current lending population.

## Intended and prohibited use

**Intended:** educational model development, engineering demonstration, model-risk analysis and controlled synthetic API tests.  
**Prohibited:** any customer-impacting underwriting, loan approval/decline, pricing, credit-limit, adverse-action, collections, capital, regulatory reporting or other real lending use.

## Development candidate and alternatives

The latest successful candidate-comparison snapshot identified **Random Forest** as a *provisional development candidate* under the registered tolerance/simplicity rule. It is not a production champion. The source artifact is from PR #38 previous head `293da8532cb4dd7679486679fddca5f025b966ab`; current head `0a9186650086400cbe7946d0ae972d5fdae4cc89` is unmerged and its latest diagnostics workflow failed before evidence generation. The selection must be rerun after the current method updates are fixed and integrated.

Candidate validation metrics (frozen 6,000-row validation set):

| Candidate | ROC-AUC | PR-AUC | Brier | Log loss |
|---|---:|---:|---:|---:|
| logistic_regression | 0.7162 | 0.4976 | 0.1457 | 0.4681 |
| random_forest | 0.7836 | 0.5504 | 0.1345 | 0.4282 |
| xgboost | 0.7884 | 0.5567 | 0.1332 | 0.4249 |

## Data

- Source: UCI Machine Learning Repository, dataset 350, Default of Credit Card Clients.
- Population/geography: credit-card clients in Taiwan.
- Historical context: monthly repayment/bill/payment history from April through September 2005; one-month default-payment outcome.
- Size: 30,000 rows, 23 source explanatory fields (including SEX and MARRIAGE), plus a separate ID field; ID is not a predictor and SEX/MARRIAGE are excluded from the scoring matrix, leaving 21 model features.
- Observed target default rate: 22.12%.
- Observation date: no usable observation-date column in the processed data; no out-of-time validation.
- Measured missing values: zero in source dataset; this does not establish representativeness or robustness to missing inputs.

## Model inputs and sensitive attributes

The serving contract accepts exactly 21 prepared numeric features: LIMIT_BAL, EDUCATION, AGE, PAY_1 through PAY_6, BILL_AMT1 through BILL_AMT6 and PAY_AMT1 through PAY_AMT6. Source PAY_0 is renamed to PAY_1 in the prepared interface. ID, SEX and MARRIAGE are excluded from prediction; SEX and MARRIAGE are carried separately for subgroup diagnostics. Unknown, missing, invalid or out-of-range inputs are rejected; no imputation is applied.

## Performance and calibration

The current evidence uses raw, uncalibrated validation probabilities. The provisional selected candidate (random_forest) has ROC-AUC 0.7836, PR-AUC 0.5504, Brier 0.1345 and log loss 0.4282. The candidate-comparison diagnostic reports raw calibration slope 1.0094; no calibrator has been fitted or approved. No production threshold or risk bands are approved.

## Fairness, explainability and limitations

Threshold-free subgroup probability diagnostics cover SEX, MARRIAGE and age bands. Threshold-dependent disparity analysis is incomplete at the latest candidate/fairness branch head. Grouped permutation, one-way partial dependence, and ordinal repayment-code probes are exploratory and non-causal. MARRIAGE=3 includes only 91 validation observations. The historical Taiwan cohort, lack of out-of-time testing, duplicate feature groups and model generalization concerns materially limit use.

## Approvals and governance

- Production champion: none.
- Model/calibration approval: pending.
- Operating threshold and risk-band cutoffs: not approved.
- Final test: not accessed; acceptance gates remain unresolved.
- Trusted supervisor key store: empty.
- Production deployment/monitoring: not evidenced.

## Supporting evidence

See `reports/validation_report.md`, `docs/findings_register.csv`, `docs/risk_register.csv` and `reports/validation_evidence/manifest.json` for the full machine-readable lineage and findings.
