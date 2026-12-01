# CreditGuard Model Card — Candidate Model Family

**Status:** Three fitted development candidates with frozen train/validation evidence. No production champion, approved calibrator, operating threshold or real-lending approval exists.

## Model purpose

CreditGuard studies binary prediction of whether a credit-card account will default on payment next month. The models are developed for an educational model-risk assessment and controlled validation exercise. They are not intended to make decisions about real applicants or customers.

## Data and population

- **Source:** UCI Machine Learning Repository, Default of Credit Card Clients (Yeh and Lien, 2009).
- **Population:** 30,000 historical credit-card observations from Taiwan, with repayment and billing information from 2005.
- **Partition:** 18,000 training, 6,000 validation and 6,000 reserved test observations; configured seed 42.
- **Validation population:** 6,000 rows, comprising 1,327 defaults (22.12%) and 4,673 non-defaults.
- **Temporal limitation:** the source does not provide a suitable observation timestamp for out-of-time validation.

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

Controlled training: [workflow 46134589735](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46134589735), artifact 15260620104.

Paired clean-process verification: [workflow 46135028121](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46135028121), artifact 15260038480.

## Frozen raw validation performance

The following results are from raw, uncalibrated validation predictions. Group-bootstrap intervals use 1,000 duplicate-group resamples with seed 42.

| Candidate | ROC-AUC | Group-bootstrap 95% CI | PR-AUC | Brier |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.7162 | 0.6979–0.7342 | 0.4976 | 0.1457 |
| Random Forest | 0.7836 | 0.7681–0.7982 | 0.5504 | 0.1345 |
| XGBoost | 0.7884 | 0.7732–0.8027 | 0.5567 | 0.1332 |

**Interpretation:** XGBoost has the highest point estimates for ROC-AUC and PR-AUC; Random Forest is close. The estimates do not establish a statistically decisive ranking or justify production selection.

**Metric provenance:** the original raw-metric calculations are preserved from historical frozen validation review run 46069817208. The later corrected-artifact refresh verified identical frozen prediction, label and split-membership hashes; it did not claim to recalculate the original raw metrics. The group-bootstrap assessment provides a separate uncertainty sensitivity analysis.

## Independent challenge and subgroup evidence

- The validation partition contains 5,954 singleton duplicate groups and 23 repeated-pair groups (46 rows); six pairs have conflicting labels.
- Group-bootstrap interval widths were 0.913–1.052 times row-bootstrap widths. They were not uniformly wider; the small number of repeated groups limits conclusions about dependence.
- Descriptive subgroup results are available for SEX, MARRIAGE and age bands. MARRIAGE category 3 contains 91 observations and is small-sample flagged.
- Grouped permutation analysis identifies repayment-status variables as the strongest contributors to validation discrimination; these are sensitivity measures, not causal effects.
- Partial-dependence summaries are available for LIMIT_BAL, AGE and PAY_1; correlated inputs can create implausible combinations.
- Bounded ±5%/±10% monetary-input perturbations showed small mean AUC changes. This is a narrow measurement stress, not population- or policy-shift robustness.

Subgroup intervals in the current no-refit validation package use within-group record bootstrap and do not preserve duplicate clusters. No fairness certification is claimed.

## Material limitations and risks

1. **Representativeness:** the historical Taiwan 2005 cohort cannot support current-population or out-of-time generalisation.
2. **DQ-01:** all 13 size-three and four size-four repeated-feature groups (55 rows) were allocated to training. The impact on model performance has not been measured.
3. **Generalisation:** Random Forest has a mean training-minus-held-out-CV ROC-AUC gap of 0.1422 across five folds. The cause is not established; no tuning was performed in response.
4. **Fairness:** subgroup analysis is descriptive; threshold-dependent selection-rate, TPR/FPR, demographic-parity and equalized-odds assessment is not available as an approved operating-policy evaluation.
5. **Missingness:** stress testing remains blocked until the serving missing-value policy is defined and tested.
6. **Calibration:** candidate probabilities remain raw and uncalibrated. Calibration fitting, operating-threshold selection and threshold-dependent fairness are not approved.
7. **Test partition:** no row-level final-test records or final-test performance metrics were used. Aggregate final-test outcome-summary metadata and test row identifiers were present in historical upstream exports and were redacted from the distributable evidence copy. Exporter/validator remediation is merged in PRs #51/#54. Release run 46275575811 regenerated the real UCI data/EDA/split/sidecar artifacts; artifact 15316430427 (SHA-256 a9f0c17d6d2b762868ba522c0246ad7601cd3d0c6e42f17f1be784080fc6668f) passed the data/report boundary scans and was inspected. The split index contained train/validation rows only and no test rows were present in the duplicate-group audit. Strict untouched-test attestation remains withheld pending independent reviewer sign-off and disposition of historical downstream copies.

## Intended use and approval status

**Permitted use:** educational analysis, model-development demonstrations, validation-method demonstrations and technical portfolio review.

**Prohibited use:** real credit decisions, customer eligibility assessment, underwriting, pricing, limits, collections or any other production decision.

**Model-use disposition: NOT APPROVED FOR REAL LENDING USE.** No production champion is selected, no calibrator or operating threshold is approved, and no final-test result or formal model-risk sign-off is claimed.

## Evidence references

- [Independent validation report](../reports/validation_report.md)
- [Current validation artifact refresh](../reports/current_artifact_validation_refresh.md)
- [Independent validation addendum](../reports/INDEPENDENT_VALIDATION_ADDENDUM.md)
- [Portable model artifact contract](MODEL_ARTIFACT_PORTABILITY.md)
- [Assumptions and limitations](assumptions_and_limitations.md)
- [Findings register](findings_register.csv)


## Lifecycle governance and change control

The lifecycle status of each candidate is **restricted educational development / pre-approval**. The model inventory is the authoritative version register. The project has not approved any candidate for real lending use; no production champion, calibrated probability mapping, operating threshold, decision policy or live monitoring deployment exists.

Changes to source data, features, preprocessing, model configuration, training, calibration, thresholds, serving or monitoring are governed by [model change control](model_change_control.md). Lifecycle gates, review duties and approval evidence are defined in [model lifecycle governance](model_lifecycle_governance.md). Operational indicators, provisional thresholds and escalation are specified in [monitoring and escalation](monitoring_and_escalation_standard.md).

Use the reusable records in [governance templates](governance_templates/README.md) for change requests, periodic reviews, monitoring exceptions, validation opinions, use restrictions and retirement. These templates do not create approvals; records must identify the actual model version, evidence hashes and authorized decision-maker.

**Current disposition remains NOT APPROVED FOR REAL LENDING USE.**
