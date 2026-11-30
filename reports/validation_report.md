# CreditGuard Independent Validation Report

**Assessment status:** **PASS WITH LIMITATIONS** for the specific frozen train/validation evidence and diagnostics described below. This is not a comprehensive institutional validation, candidate approval, fairness certification or authorization for model use.

**Model-use disposition:** **NOT APPROVED FOR REAL LENDING USE**.

**Assessment date:** 29 November 2026  
**Dataset:** UCI Default of Credit Card Clients, Taiwan (historical 2005)  
**Evaluation partition:** 6,000 validation observations; no row-level final-test records or performance metrics used; strict untouched-test attestation withheld pending MR-11 verification

## 1. Executive assessment

This report consolidates the available controlled evidence for three fitted credit-default candidates: Logistic Regression, Random Forest and XGBoost. It covers artifact provenance, raw validation performance, uncertainty, subgroup descriptions, feature-behaviour challenges and bounded input sensitivity.

The corrected candidate artifact and train/validation sidecars have been checked against their manifests and SHA-256 digests. The independent validation implementation has passed its targeted checks and sidecar assessment for the reported scope. The evidence supports continued educational assessment of the candidates, but material representativeness, generalisation, fairness, calibration and missingness limitations prevent any real-lending recommendation.

The results are raw and uncalibrated. No production champion, operating threshold or approved calibrator is established. The reserved test partition has not been evaluated.

## 2. Scope, data and safeguards

The source dataset contains 30,000 historical Taiwan credit-card observations. The documented split is 18,000 training, 6,000 validation and 6,000 reserved test observations, using seed 42.

The model matrix contains 21 ordered predictors. ID is used for lineage only. SEX and MARRIAGE are held in separate aligned sidecars for descriptive subgroup analysis and are excluded from model inputs. Preprocessing is fitted within training folds. Duplicate processed-feature groups are kept within a single partition.

The validation partition contains 6,000 records: 1,327 defaults and 4,673 non-defaults (22.12% default rate). The model assessment uses validation labels and validation predictions only. No row-level final-test features, labels or predictions and no final-test performance metrics were used. A separate governance review identified aggregate final-test outcome-summary metadata and test row identifiers in upstream split-manifest and data-quality exports. Those fields were redacted from the distributable governance evidence copy, while original source hashes were retained. MR-11 remains open until corrected upstream exporters and newly generated real-data outputs are independently verified; this report does not attest to a strictly untouched final-test metadata boundary.

This is a single-owner educational project. The validation code and evidence interfaces are separated from model-development code to demonstrate an independent challenge approach, but this does not constitute an external or institutionally independent second-line review.

## 3. Controlled evidence and provenance

| Evidence role | Workflow | Artifact | Archive SHA-256 |
|---|---:|---:|---|
| Controlled candidate training | [46134589735](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46134589735) | 15260620104 | 8c55a6120edb20ba06135f20638a72c38d00097556d7d33601daa3e2d4074449 |
| Clean-process model verification | [46135028121](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46135028121) | 15260038480 | 0a85e55c22e656149c997f83fb572b0d88a5d3ec374316d1b7704cebe9c5d52e |
| Train/validation sidecars | [46147611839](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46147611839) | 15264840781 | 16d5becb2cd61f3465dab719b6f45b59d2d775a78df8a990660045aa615b33ca |

The clean-process verifier loaded all three fitted pipelines while blocking imports from the development package and reproduced all 6,000 frozen validation predictions per candidate. The sidecar assessment verified the eight declared train/validation feature, label, sensitive-attribute and duplicate-group files, their hashes, row counts, row keys and split-membership lineage. The data manifest records that test sidecars were not exported; training provenance records that test data were not accessed.

The independent validation implementation's exact-head workflow evidence is recorded in [CreditGuard CI 46159379563](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46159379563), [independent checks 46159379555](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46159379555), [sidecar assessment 46159379571](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46159379571) and [group-bootstrap review 46159379686](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46159379686). These runs validate the identified implementation revision; they should not be represented as a test run on every later documentation or integration commit.

## 4. Raw validation performance

The point estimates below are reproduced from the historical raw validation review. The subsequent corrected-artifact refresh verified identical frozen prediction, canonical-label and split-membership hashes; it did not claim to rerun the original raw metric calculations.

| Candidate | ROC-AUC | Group-bootstrap 95% CI | PR-AUC | Brier |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.7162 | 0.6979–0.7342 | 0.4976 | 0.1457 |
| Random Forest | 0.7836 | 0.7681–0.7982 | 0.5504 | 0.1345 |
| XGBoost | 0.7884 | 0.7732–0.8027 | 0.5567 | 0.1332 |

ROC-AUC measures ranking discrimination. PR-AUC is relevant to the imbalanced validation outcome. Brier score is a proper scoring rule for the raw probabilities, but it does not by itself demonstrate calibration.

XGBoost has the highest point estimates; Random Forest is close. The intervals overlap. These descriptive results do not establish a decisive candidate ranking, a calibrated probability estimate or a production choice.

## 5. Uncertainty and dependence

A separate assessment performed 1,000 duplicate-group bootstrap resamples with seed 42, sampling 5,977 validation groups while keeping all rows in each selected group. The validation partition contains 5,954 singleton groups and 23 repeated pairs (46 rows); six pairs have conflicting labels.

Across the 12 candidate/metric intervals, group-to-row bootstrap interval-width ratios ranged from **0.913 to 1.052**. Group-bootstrap intervals were therefore not uniformly wider. This is a sensitivity analysis of the persisted duplicate-feature structure, not proof that all dependence or sampling-design effects have been addressed.

The limited number of repeated groups constrains what can be inferred about cluster dependence. Subgroup uncertainty intervals use record bootstrap and are not cluster-adjusted.

## 6. Generalisation and effective challenge

The Random Forest training manifests show a mean train-minus-held-out-CV ROC-AUC gap of **0.1422** across five folds, alongside a mean held-out-minus-train log-loss deterioration of **0.0996**. All five fold AUC gaps are positive.

This is a material generalisation-risk signal. It does not identify the cause and is not, by itself, an automatic rejection. The independently observed validation ROC-AUC (0.7836) is close to the held-out-CV mean (0.7845). DQ-01 is a plausible representativeness consideration, not a demonstrated cause. No hyperparameters were changed in response.

A historical fixed Logistic Regression challenger fit used training rows only and group-aware cross-validation. It is retained as a baseline challenge; it was not repeated in the later no-refit refresh and should not be described as newly rerun evidence.

Separately, the task-scoped effective-challenge workflow in PR #45 did fit an independently preprocessed statsmodels Logistic Regression comparator. That supplemental comparator is not the historical C=1.0 group-aware-CV baseline and is not part of the later no-refit refresh. It used 18,000 training rows for preprocessing and fitting, then 6,000 validation rows for scoring only; it converged in seven iterations, without hyperparameter search or cross-validation. Validation ROC-AUC was 0.71608, log loss 0.46834 and Brier score 0.14569. The exact run, source commit, archive hashes, model coefficients, VIF table and evidence manifest are recorded in [the supplemental conceptual-challenge report](conceptual_challenge_integration.md). This is an exploratory comparator only; it does not select a champion or alter the three frozen candidate artifacts.

## 7. Subgroup, explainability and sensitivity evidence

### Subgroup performance

Threshold-free subgroup descriptions are available for SEX, MARRIAGE and age bands. MARRIAGE category 3 contains 91 validation observations and is flagged as a small sample. These results describe observed subgroup rates and performance; they do not establish fairness or absence of disparate impact.

Threshold-dependent selection rate, TPR/FPR, demographic-parity and equalized-odds assessment is not an approved operating-policy evaluation. No operational threshold was selected or recommended. Small-sample estimates and record-bootstrap intervals require cautious interpretation.

### Explainability and feature challenge

Five-repeat grouped permutation analysis identifies repayment-status features as the strongest contributors to validation discrimination, with mean AUC drops of approximately 0.167, 0.167 and 0.169 for Logistic Regression, Random Forest and XGBoost respectively. Payment-amount features follow. Partial-dependence tables are available for LIMIT_BAL, AGE and PAY_1.

These diagnostics describe model sensitivity, not causal relationships. Correlated features can cause partial-dependence substitutions to create implausible combinations. Repayment codes are not interpreted as literal month counts.

### Bounded sensitivity

Five seeded repeats of bounded monetary-input perturbations at ±5% and ±10% produced small mean AUC changes. This is a narrow measurement perturbation, not evidence of robustness to population change, policy change or missing data.

Missingness stress remains blocked pending a defined and tested serving missing-value policy.

## 8. Material findings and limitations

| ID | Finding | Severity / status |
|---|---|---|
| IV-001 | Historical source has no suitable observation timestamp; out-of-time generalisation is unavailable. | Medium — open limitation |
| IV-002 | All 17 size-three/size-four repeated-feature groups (55 rows) are assigned to training; their model impact is unmeasured. | Medium — accepted limitation |
| IV-003 | Missingness stress requires a serving-owned missing-value policy. | Medium — blocked |
| IV-004 | Calibration and threshold-dependent fairness assessment have not been performed; descriptive subgroup results are not fairness certification. | Medium — owner-controlled work not run |
| IV-005 | Only 23 repeated-pair groups exist in validation; group-bootstrap interval widths are not uniformly wider, and subgroup intervals are not cluster-adjusted. | Medium — open interpretation limitation |
| IV-006 | Random Forest has a material train/held-out-CV gap; its cause is not established. | Medium — monitor; no tuning performed |
| MR-11 | Aggregate final-test outcome-summary metadata and test row identifiers were present in upstream split/data-quality exports; distributable evidence was redacted, but strict untouched-test attestation awaits independent verification of corrected real-data exports. | High — exporter code remediated; output verification pending |

Additional development evidence limitations include incomplete MLflow tracking-store replay and the absence of the authoritative external production-build specification referenced by older development notes. These are recorded in the findings register and should not be silently treated as resolved.

## 9. Calibration, threshold, champion and test boundaries

- Candidate probabilities remain raw and uncalibrated.
- No real calibrator was fitted or approved.
- No operating threshold or risk band was selected.
- No production champion was declared.
- No threshold-dependent fairness certification was performed.
- No row-level final-test features, labels, predictions or final-test performance metrics were used. Aggregate outcome-summary metadata and test row identifiers had been present in upstream exports and were redacted from the distributable evidence copy; MR-11 strict attestation remains withheld pending independent inspection of newly generated real-data exports.
- Serving approval and real lending use remain disabled.

The calibration authorization controls are intentionally fail-closed while the trusted key store is empty and the signed owner-controlled handoff is absent.

## 10. Overall conclusion

**PASS WITH LIMITATIONS** applies only to the identified artifact-integrity checks and the train/validation diagnostics described in this report. The evidence is suitable for an educational demonstration of model-risk assessment, evidence traceability and effective challenge.

It does **not** support real lending use, production deployment, regulatory approval, institution-specific suitability or an unqualified fairness claim. MR-11 remains open until regenerated real-data split and EDA exports are independently inspected; the reserved final-test outcomes remain unevaluated. The next material steps are to close the evidence gaps in the findings register, complete the local end-to-end reporting workflow, resolve the serving missing-value policy, and obtain the required owner-controlled approvals before any final-test evaluation or decision-use recommendation.

## Supporting documents

- [Current validation artifact refresh](current_artifact_validation_refresh.md)
- [Independent validation addendum](INDEPENDENT_VALIDATION_ADDENDUM.md)
- [Model card](../docs/model_card.md)
- [Findings register](../docs/findings_register.csv)
- [Risk register](../docs/risk_register.csv)
- [Model inventory](../docs/model_inventory.yaml)
- [Assumptions and limitations](../docs/assumptions_and_limitations.md)
