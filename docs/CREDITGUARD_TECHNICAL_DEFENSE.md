# CreditGuard — technical review questions and defensible answers

**Assessment baseline:** `release/creditguard-integrated` at `148928a3e38ebf7b5ca73a3399b589fcf6f1effc`  
**Use disposition:** **NOT APPROVED FOR REAL LENDING USE**

This material is a concise explanation of the evidence and its limits. It does not imply that an external reviewer, committee or regulated institution has approved the work.

## 1. Why is a higher ROC-AUC insufficient to approve a model?

ROC-AUC measures ranking discrimination across thresholds. It does not establish that predicted probabilities are accurate, that a decision threshold is appropriate, that errors have acceptable costs, or that the sample represents the intended population. It also says little by itself about subgroup behaviour, robustness to missing data, temporal stability, implementation controls or policy/legal suitability.

Here, XGBoost's validation AUC is 0.7884 versus 0.7836 for Random Forest—a difference of 0.00484, within the registered 0.005 tolerance. The group-bootstrap intervals overlap, but that is not a paired difference test. Both candidates are uncalibrated. The source is historical, no out-of-time evaluation exists, and the validation set participates in the candidate-disposition rule. A higher AUC therefore cannot establish real lending suitability.

## 2. Why was XGBoost not selected as the development candidate when its AUC is higher?

The registered rule does not simply choose the largest validation AUC. Training-only cross-validation negative log loss is the primary tuning metric. The candidate rule then places models within 0.005 of the best validation AUC into the eligible set, requires a converged raw validation calibration-slope diagnostic between 0.90 and 1.10, and applies the registered simplicity order.

XGBoost has AUC 0.7884 and Random Forest 0.7836; the difference is 0.00484, so both are within tolerance. Their raw calibration slopes are 1.0157 and 1.0094, respectively, both inside the diagnostic band. Random Forest precedes XGBoost in the registered simplicity order, so it is named the **development candidate**. This is not a production champion selection, and the slope is not a fitted calibrator.

## 3. What does the Random Forest generalisation gap of 0.1422 indicate?

Across five folds, mean training ROC-AUC is 0.9267 and held-out CV ROC-AUC is 0.7845, a difference of 0.1422. The held-out-minus-training log-loss gap is 0.0996. The pattern is consistent with material optimism on training folds and warrants investigation of model complexity, feature interactions, fold construction and sample representativeness.

It does not identify a cause or prove overfitting is the sole explanation. The DQ-01 group profile is a plausible consideration, but no causal link to the gap has been demonstrated. I would preserve fold-level evidence and run pre-specified, training-only or properly separated sensitivity analyses. I would not retune from the gap alone, then report validation performance as if no selection had occurred.

## 4. Why was group-aware splitting necessary?

The dataset contains repeated processed predictive-feature vectors. If identical feature groups were split between training and validation, performance could benefit from seeing the same input pattern in both partitions, while label conflicts can make record-level independence assumptions misleading.

CreditGuard defines groups using the complete processed 21-feature matrix, excluding ID, target, SEX and MARRIAGE. The split allocator keeps each group in one partition, and training CV uses group IDs. Sidecar checks verify row-key alignment and no cross-split group leakage. This controls one specific dependence mechanism; it does not prove independence from all other shared characteristics or solve population representativeness.

## 5. How do you distinguish data leakage from a representativeness problem?

Leakage is an information-flow or partition-integrity problem—for example, prohibited target-derived data entering predictors, future information entering training, or the same duplicate group crossing evaluation partitions. Representativeness is a mismatch between the distribution of groups/populations in the development sample and the population to which conclusions are applied.

DQ-01 shows 17 size-three/four repeated-feature groups (55 rows) all allocated to training. The groups were kept intact, so this is not observed cross-split duplicate leakage. But validation and test have no repeated group larger than size two, and the larger-group profile differs: 30.91% default rate versus 22.12% overall training, with 13 of 17 groups having conflicting labels. The model impact is unmeasured, so the issue remains a representativeness limitation.

## 6. Why are the fairness results descriptive rather than a fairness certification?

The observed subgroup metrics are calculated on one historical validation sample. MARRIAGE category 3 has only 91 rows, and 18 subgroup calibration profiles were withheld for insufficient support. Subgroup confidence intervals use record-level bootstrap rather than preserving duplicate-feature clusters. Intersectional findings are exploratory and not adjusted for multiple comparisons.

The threshold-dependent sweep uses a fixed diagnostic grid from 0.10 to 0.90, not an approved operating threshold. Its largest demographic-parity and equalized-odds gaps (0.2284 and 0.2093) are grid-wide maxima across variants, groups and cutoffs, not findings at a selected policy point. Sensitive attributes are excluded from model inputs but retained in sidecars. A defensible future assessment needs the actual decision rule, target population, applicable law, minimum-support policy, uncertainty and policy context. The current 2026 version of Regulation B § 1002.6(a) states that the Act does not provide for an effects test in determining discrimination under the Act; older versions should not be substituted, and this provision does not resolve all other legal questions. Exclusion of sensitive attributes does not by itself establish fairness.

## 7. Why has the final-test partition not been evaluated?

The final partition is reserved to avoid using it for tuning, calibration or model selection. The registered acceptance criteria still contain null minimum test AUC, maximum train/test gap and maximum subgroup TPR gap. The champion and calibrator freeze artifacts are absent, and the signed one-time authorization gate has not been satisfied. Therefore the test evaluator must remain blocked.

There is an additional historical qualification: earlier upstream exports exposed aggregate final-test outcome-summary metadata and test row identifiers. Exporter and sidecar-attestation remediation is merged, and a regenerated real-data artifact passed the current boundary checks. Historical copies remain retained and strict untouched-test attestation is still withheld. No row-level test outcomes or final-test performance metrics have been used in the assessment.

## 8. What does the independent challenger demonstrate—and what does it not demonstrate?

The separate statsmodels Logistic Regression comparator demonstrates a useful effective-challenge technique: an independently specified estimator and preprocessing workflow can be fitted using training data only, then scored on validation data. Its 18,000-row training fit converged in seven iterations; on 6,000 validation rows it produced ROC-AUC 0.71608, log loss 0.46834 and Brier 0.14569. It did not perform hyperparameter search or cross-validation and did not modify the frozen candidate pipelines.

It is a diagnostic comparator, not a champion, not a recalibration, and not an external review. The core no-refit validation refresh did not fit this challenger; it was a separate, explicitly scoped conceptual-challenge run. The project remains single-owner, so code separation must not be presented as actual organizational independence.

## 9. Why is calibration important if the model already has a good AUC?

AUC is a ranking measure. Calibration asks whether, among observations assigned a probability around a given level, the observed event frequency is consistent with that probability. A model can rank well and still systematically overstate or understate risk. That matters when scores feed expected-loss estimates, risk bands or decisions.

CreditGuard's probabilities are raw. Reported raw calibration slopes (0.9697, 1.0094, 1.0157) are diagnostics, not fitted mappings; Brier score is a proper scoring rule but does not alone prove calibration. There is no approved calibrator. Real calibration is blocked by an empty trusted-key store and unsigned handoff.

## 10. How should an operating threshold be established?

The threshold depends on the intended action, prevalence, false-positive and false-negative costs, policy constraints, capacity, legal obligations and the target population. It should be chosen using an authorized development/calibration process with data separate from the final acceptance test, accompanied by sensitivity analysis and subgroup assessment at the chosen operating point.

CreditGuard has no approved threshold. Its 17 cutoff grid is a diagnostic sensitivity tool only. The code contains cost-table and threshold-selection functions behind authorization checks, but no real-data threshold calculation or approval has occurred. The null acceptance criteria are unresolved, not passing. It would be inappropriate to select 0.5 merely because it is conventional or to choose a cutoff from the best fairness or AUC result.

## 11. How should model drift be monitored?

Monitoring should cover input data quality and distribution, score distribution, delayed-label performance, calibration, subgroup outcomes, implementation changes and population/context changes. Baselines, time windows, label lags, minimum support, alert thresholds and response procedures need to be defined in relation to the model's actual use and materiality.

CreditGuard's prototype accepts governed reference/current batches, applies reference-fitted PSI, KS and Jensen–Shannon diagnostics, screens input quality, and gates labelled outcomes on the elapsed `label_available_at` timestamp. Its scenarios are simulated, its thresholds are explicitly provisional and alerts are advisory. There is no live telemetry. A production monitoring plan would still require real baselines, approved thresholds, named operational ownership, escalation, change control and incident playbooks.

## 12. What further validation would be needed before any real lending deployment?

At minimum: a defined legal entity, jurisdiction, target product and decision process; current and representative development data; a defensible temporal/external evaluation; resolution of DQ-01 and the Random Forest gap; independent validation by a suitably expert and organizationally independent function; probability calibration with uncertainty; a justified operating threshold; policy- and law-appropriate subgroup analysis; missingness and out-of-range input tests; implementation parity and security testing; controlled monitoring and change management; complete model inventory and ownership; resolved historical test-copy disposition; a successful reproducible training-to-validation-to-report workflow; and genuine documented approval through the applicable governance process.

A covered deployment would also need a separate legal review of AGE under Regulation B §§ 1002.6(b)(2) and 1002.2(p), plus an applicant-level reason methodology aligned to § 1002.9(b)(2) where applicable; the current project does not provide adverse-action reasons. The current project has not completed those conditions. Its disposition remains **NOT APPROVED FOR REAL LENDING USE**.


## 13. How should the separate 23-feature challenger be interpreted?

Draft PR #68 tests a feature-engineering hypothesis for Logistic Regression: add a documented repayment-delay month count and the maximum documented delay code to the existing 21-input baseline. Its training-only, five-fold StratifiedGroupKFold screening retained those two features; the 23-feature challenger was then fit on the 18,000 training rows and assessed on the 6,000 validation rows. A paired duplicate-group bootstrap used 1,000 resamples.

On that experiment's validation comparison, the 23-feature challenger improved ROC-AUC by 0.04541 (paired 95% interval +0.03493 to +0.05596), PR-AUC by 0.01401 (+0.00242 to +0.02468), and reduced Brier by 0.00637 (−0.00808 to −0.00470) and log loss by 0.02517 (−0.03037 to −0.02000). The two features are correlated (0.822); their coefficients are positive across five folds, but that does not establish causality or transportability.

This remains **experimental work in draft PR #68**, not part of the integrated baseline. Exact-head workflow 46667291712 succeeded on commit a4a3598ce76ec7fa33d39ccddd64c6a4351795c9; the PR remains open and unmerged. The original 21-feature contract, three fitted candidate artifacts, model inventory and core validation results are unchanged. Do not describe the challenger as an approved replacement, a production champion or independent institutional validation.


## 14. Is the full clean-checkout workflow integrated and verified?

No. PR #63 remains open at current head `fd14b75893bbeee2464accd37d616a95333d98a8` (repository snapshot: 1 December 2026, 16:10:45 UTC). At that exact head, model training [46688032287](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032287), monitoring simulations [46688032400](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032400), independent validation [46688032279](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032279), DQ/missingness [46688032425](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032425), candidate/fairness diagnostics [46688032679](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032679) and serving API validation [46688032307](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032307) passed. Sidecar/conceptual-challenge run [46688032384](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032384) remains in progress at its conceptual-soundness/explainability step. CreditGuard CI [46688032389](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032389) is also in progress: its reproducibility/tests/data-evidence job passed, while the separate clean-checkout data-to-report job is still running. Full end-to-end acceptance remains pending; component passes do not establish a successful clean-checkout run. A fresh-checkout acquisition-to-report run must pass and its output hashes must be reconciled before full reproducibility is claimed.

Component-specific data, training, independent validation, conceptual challenge and monitoring results remain valid only for their identified source revisions and artifacts. A successful component run is not an end-to-end result.
