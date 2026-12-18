# CreditGuard Model Card — Candidate Model Family

Status: Three fitted development candidates with frozen train/validation evidence. No production champion, approved calibrator, operating threshold or real-lending approval exists.

## Model purpose

CreditGuard studies binary prediction of whether a credit-card account will default on payment next month. The models are developed for an educational model-risk assessment and controlled validation exercise. They are not intended to make decisions about real applicants or customers.

## Data and population

- Source: UCI Machine Learning Repository, Default of Credit Card Clients (Yeh and Lien, 2009).
- Population: 30,000 historical credit-card observations from Taiwan, with repayment and billing information from 2005.
- Partition: 18,000 training, 6,000 validation and 6,000 reserved test observations; configured seed 42.
- Validation population: 6,000 rows, comprising 1,327 defaults (22.12%) and 4,673 non-defaults.
- Temporal limitation: the source does not provide a suitable observation timestamp for out-of-time validation.

The dataset is historical and geographically specific. Its results do not establish performance for contemporary applicants, other countries, institutions or lending products.

## Candidate models

| Candidate | Model family | Development status |
|---|---|---|
| Logistic Regression | Regularised linear classifier | Fitted baseline |
| Random Forest | Bagged tree ensemble | Fitted candidate |
| XGBoost | Gradient-boosted tree ensemble | Fitted candidate |

The controlled training artifact contains fitted two-step inference pipelines with the canonical preprocessor and estimator. The XGBoost export does not serialize its training-only custom wrapper. Clean-process verification loaded all three artifacts with development-package imports blocked and reproduced the 6,000 frozen validation predictions per candidate.

## Inputs and exclusions

The scoring matrix contains 21 ordered predictors:

- Credit limit, education and age.
- Six repayment-status variables.
- Six bill-amount variables.
- Six payment-amount variables.

The source identifier (ID) is retained for lineage and excluded from scoring. SEX and MARRIAGE are retained in separate aligned sidecars for descriptive subgroup analysis and are excluded from the predictive matrix. The source PAY_0 field is explicitly mapped to PAY_1.

Preprocessing is fitted within training folds. Duplicate groups are defined using the complete processed predictive-feature vector and are kept within a single data partition.

## Development protocol

- Group-aware cross-validation is used for candidate development.
- Preprocessing is fitted within each training fold.
- Candidate pipelines and manifests are checksum-bound.
- Training and validation evidence is row-keyed and split-provenance checked.
- The final test partition remains reserved; no test outcome or performance result is claimed.

Controlled training: workflow 46134589735 (Link: https://github.com/sharanyasharma8/CreditGuard/actions/runs/46134589735), artifact 15260620104.

Paired clean-process verification: workflow 46135028121 (Link: https://github.com/sharanyasharma8/CreditGuard/actions/runs/46135028121), artifact 15260038480.

## Frozen raw validation performance

The following results are from raw, uncalibrated validation predictions. Group-bootstrap intervals use 1,000 duplicate-group resamples with seed 42.

| Candidate | ROC-AUC | Group-bootstrap 95% CI | PR-AUC | Brier |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.7162 | 0.6979–0.7342 | 0.4976 | 0.1457 |
| Random Forest | 0.7836 | 0.7681–0.7982 | 0.5504 | 0.1345 |
| XGBoost | 0.7884 | 0.7732–0.8027 | 0.5567 | 0.1332 |

Interpretation: XGBoost has the highest point estimates for ROC-AUC and PR-AUC; Random Forest is close. The estimates do not establish a statistically decisive ranking or justify production selection.

## Registered development-candidate disposition

A separate candidate-assessment workstream (PR #38, still open) applies the registered rule: training-CV negative log loss is primary; validation ROC-AUC must be within 0.005 of the leading candidate; the raw calibration-slope diagnostic must converge and lie in [0.9, 1.1]; the registered simplicity order breaks the remaining tie. That assessment identifies Random Forest as the development candidate: XGBoost has the highest point estimates, but Random Forest is within the stated validation tolerance and is preferred by the simplicity rule.

This is a development-candidate disposition only. It is not a production champion decision, operating-threshold recommendation or approval for lending use. PR #38 remains under review; its analysis workflow evidence belongs to the identified analysis revision and does not automatically verify later documentation commits.

Metric provenance: the original raw-metric calculations are preserved from historical frozen validation review run 46069817208. The later corrected-artifact refresh verified identical frozen prediction, label and split-membership hashes; it did not claim to recalculate the original raw metrics. The group-bootstrap assessment provides a separate uncertainty sensitivity analysis.

## Independent challenge and subgroup evidence

- The validation partition contains 5,954 singleton duplicate groups and 23 repeated-pair groups (46 rows); six pairs have conflicting labels.
- Group-bootstrap interval widths were 0.913–1.052 times row-bootstrap widths. They were not uniformly wider; the small number of repeated groups limits conclusions about dependence.
- Descriptive subgroup results are available for SEX, MARRIAGE and age bands. MARRIAGE category 3 contains 91 observations and is small-sample flagged.
- Grouped permutation analysis identifies repayment-status variables as the strongest contributors to validation discrimination; these are sensitivity measures, not causal effects.
- Partial-dependence summaries are available for LIMIT_BAL, AGE and PAY_1; correlated inputs can create implausible combinations.
- Bounded ±5%/±10% monetary-input perturbations showed small mean AUC changes. This is a narrow measurement stress, not population- or policy-shift robustness.

Subgroup intervals in the current no-refit validation package use within-group record bootstrap and do not preserve duplicate clusters. No fairness certification is claimed.

## Material limitations and risks

1. Representativeness: the historical Taiwan 2005 cohort cannot support current-population or out-of-time generalisation.
2. DQ-01: all 13 size-three and four size-four repeated-feature groups (55 rows) were allocated to training. The impact on model performance has not been measured.
3. Generalisation: Random Forest has a mean training-minus-held-out-CV ROC-AUC gap of 0.1422 across five folds. The cause is not established; no tuning was performed in response.
4. Fairness: subgroup analysis is descriptive; threshold-dependent selection-rate, TPR/FPR, demographic-parity and equalized-odds assessment is not available as an approved operating-policy evaluation.
5. Missingness: stress testing remains blocked until the serving missing-value policy is defined and tested.
6. Calibration: candidate probabilities remain raw and uncalibrated. Calibration fitting, operating-threshold selection and threshold-dependent fairness are not approved.
7. Test partition: no final-test features, labels, predictions or performance metrics were accessed or evaluated.

## Intended use and approval status

Permitted use: educational analysis, model-development demonstrations, validation-method demonstrations and interview discussion of model-risk reasoning.

Prohibited use: real credit decisions, customer eligibility assessment, underwriting, pricing, limits, collections or any other production decision.

Model-use disposition: NOT APPROVED FOR REAL LENDING USE. No production champion is selected, no calibrator or operating threshold is approved, and no final-test result or formal model-risk sign-off is claimed.

## Evidence references

- Independent validation report (Link: https://github.com/sharanyasharma8/CreditGuard/blob/main/reports/validation_report.md)
- Current validation artifact refresh (Link: https://github.com/sharanyasharma8/CreditGuard/blob/release/creditguard-integrated/reports/current_artifact_validation_refresh.md)
- Independent validation addendum (Link: https://github.com/sharanyasharma8/CreditGuard/blob/release/creditguard-integrated/reports/INDEPENDENT_VALIDATION_ADDENDUM.md)
- Portable model artifact contract (Link: https://github.com/sharanyasharma8/CreditGuard/blob/release/creditguard-integrated/docs/MODEL_ARTIFACT_PORTABILITY.md)
- Assumptions and limitations (Link: https://github.com/sharanyasharma8/CreditGuard/blob/main/docs/assumptions_and_limitations.md)
- Findings register (Link: https://github.com/sharanyasharma8/CreditGuard/blob/main/docs/findings_register.csv)
