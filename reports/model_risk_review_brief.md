# CreditGuard — model-risk review memorandum

**Assessment date:** 1 December 2026  
**Reviewed baseline:** `release/creditguard-integrated` — `148928a3e38ebf7b5ca73a3399b589fcf6f1effc`  
**Model-use disposition:** **NOT APPROVED FOR REAL LENDING USE**  
**Nature of this document:** educational technical review of repository evidence; not an external validation, institutional committee decision, regulatory opinion or approval.

## 1. Executive model overview

CreditGuard develops and assesses three binary credit-card default candidates—regularised Logistic Regression, Random Forest and XGBoost—using the UCI Default of Credit Card Clients dataset. The target is next-month default. The project emphasizes data lineage, duplicate-aware partitioning, model comparison, independent validation calculations, conceptual challenge, subgroup diagnostics, calibration authorization, monitoring and use restrictions.

The clean-checkout pipeline remains unverified. PR #63 remains open at current head `fd14b75893bbeee2464accd37d616a95333d98a8` (repository snapshot: 1 December 2026, 16:10:45 UTC). At that exact head, model training [46688032287](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032287), monitoring simulations [46688032400](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032400), independent validation [46688032279](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032279), DQ/missingness [46688032425](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032425), candidate/fairness diagnostics [46688032679](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032679) and serving API validation [46688032307](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032307) passed. Sidecar/conceptual-challenge run [46688032384](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032384) remains in progress at its conceptual-soundness/explainability step. CreditGuard CI [46688032389](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032389) is also in progress: its reproducibility/tests/data-evidence job passed, while the separate clean-checkout data-to-report job is still running. Full end-to-end acceptance remains pending; component passes do not establish a successful clean-checkout run.

**Conclusion:** retain the candidates for educational assessment only. No output may be used to make or influence credit decisions.

## 2. Purpose and intended use

**Intended purpose:** demonstrate the development and challenge of models that rank historical credit-card accounts by next-month default risk.

**Permitted use:** educational modelling, reproducibility demonstrations, analytical review and technical discussion.

**Prohibited use:** underwriting, approval/decline, credit limits, pricing, collections, customer eligibility, risk bands or any other real lending or customer decision. The scores are not approved probabilities or policy recommendations.

The documented purpose is intentionally narrower than a production lending use case. No target institution, legal entity, product, portfolio, decision process, loss function, customer population or authorized business owner is specified.

## 3. Data characteristics and limitations

| Attribute | Evidence |
|---|---|
| Source | UCI Machine Learning Repository, Default of Credit Card Clients (Yeh and Lien, 2009) |
| Size and population | 30,000 historical credit-card observations from Taiwan, 2005 |
| Partition | 18,000 train / 6,000 validation / 6,000 reserved test; configured seed 42 |
| Validation outcome | 1,327 defaults and 4,673 non-defaults (22.12%) |
| Predictors | 21 ordered features; ID is lineage-only; SEX and MARRIAGE are separate sidecars and excluded from scoring |
| Preprocessing | Fold-local fitting; PAY_0 normalized to PAY_1 |
| Duplicate handling | Complete processed-feature groups kept within one partition |
| Temporal validation | Not available; source lacks a suitable observation timestamp |

The data cannot establish current-population, other-country, other-institution or out-of-time performance. The model retains AGE and EDUCATION as predictors. Sensitive attributes are excluded from scoring but available for descriptive diagnostics.

### DQ-01: duplicate-group profile

All 13 size-three and four size-four processed-feature groups—17 groups, 55 rows—were allocated to training. These are 0.306% of training observations. Seventeen rows are defaults and 38 are non-defaults, a 30.91% default rate compared with 22.12% across training (+8.79 percentage points). Thirteen groups (41 rows) contain conflicting labels despite identical predictive features. This is a representativeness/profile concern, not evidence of cross-split leakage. Its effect on model performance has not been measured.

## 4. Model-development methodology

The controlled training artifact contains fitted two-step pipelines for Logistic Regression, Random Forest and XGBoost. Preprocessing is fitted within training folds. Group-aware cross-validation keeps identical processed-feature groups together. Training evidence is checksum-bound.

The registered comparison rule uses training-only cross-validation negative log loss as the primary tuning metric. The registered candidate rule then considers candidates within 0.005 of the best validation ROC-AUC, requires a converged raw validation calibration-slope diagnostic in [0.90, 1.10], and applies the configured simplicity order. This rule identifies Random Forest as the **development candidate**, not a production champion.

Training provenance: run 46134589735, artifact 15260620104, SHA-256 `8c55a6120edb20ba06135f20638a72c38d00097556d7d33601daa3e2d4074449`. Clean-process verification run 46135028121, artifact 15260038480, reproduced 6,000 validation predictions for each model with development-package imports blocked.

## 5. Independent validation methodology and limits

The validation package is separate from the development package and defines its own data checks and performance calculations. It reviews frozen model outputs, hashes, sidecar row-key alignment, split provenance, discrimination, loss, Brier score, calibration diagnostics, row and duplicate-group bootstrap uncertainty, subgroup profiles, feature sensitivity and conceptual challenges.

This separation demonstrates methodological challenge in code; it is **not** actual institutional independence. The project is single-owner and has no separately appointed validator with independent organizational standing or decision authority. The validation report's “PASS WITH LIMITATIONS” wording applies only to the specific frozen train/validation evidence and diagnostic scope documented there. It is not an overall approval.

The raw validation metric values are retained from a historical calculation. The later corrected-artifact refresh verified matching prediction, label and split hashes, but did not claim to recalculate those original metrics. Do not describe the refresh as a new metric run.

## 6. Quantitative results and uncertainty

All model metrics below are raw and uncalibrated.

| Candidate | ROC-AUC | Duplicate-group bootstrap 95% CI | PR-AUC | Brier |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.7162 | 0.6979–0.7342 | 0.4976 | 0.1457 |
| Random Forest | 0.7836 | 0.7681–0.7982 | 0.5504 | 0.1345 |
| XGBoost | 0.7884 | 0.7732–0.8027 | 0.5567 | 0.1332 |

XGBoost has the highest point estimates, but exceeds Random Forest by only 0.00484 ROC-AUC, inside the registered 0.005 tolerance. Both meet the diagnostic raw calibration-slope band: Random Forest 1.0094 and XGBoost 1.0157. The simplicity order places Random Forest ahead of XGBoost. This explains the development-candidate outcome; it does not establish a superior production model. Marginal interval overlap is not a paired significance test.

### Random Forest generalisation signal

Across five folds, mean training ROC-AUC is 0.9267 and held-out CV ROC-AUC is 0.7845, a train-minus-held-out gap of **0.1422**. The mean held-out-minus-training log-loss gap is 0.0996. This is a material generalisation-risk signal. Its cause is not established. DQ-01 is a plausible representativeness consideration but has not been shown to cause the gap. No tuning was performed in response to this finding.

### Duplicate-group uncertainty

Validation contains 5,977 processed-feature groups: 5,954 singletons and 23 repeated pairs (46 rows), including six pairs with conflicting labels. Across 12 candidate/metric intervals, group-bootstrap to row-bootstrap interval-width ratios ranged from 0.913 to 1.052. Group-bootstrap intervals were not uniformly wider. This tests sensitivity to the recorded duplicate structure only; it does not prove independence or account for every possible source of dependence.

## 7. Conceptual-soundness findings

- **Feature dependence:** grouped permutation analysis identifies repayment-status features PAY_1–PAY_6 as the strongest contributors to validation discrimination (mean AUC drops around 0.167–0.169). These are predictive-sensitivity results, not causal effects or evidence of leakage.
- **Correlated billing inputs:** a separate training-only statsmodels Logistic Regression challenger showed six monthly bill-amount terms with VIF above 10; the maximum was 26.43 for BILL_AMT2. This limits coefficient-level interpretation.
- **Repayment-code behaviour:** adjacent-code probes are diagnostic and dependent on documented feature semantics. They do not justify assuming undocumented codes are ordinal or imposing monotonic constraints without evidence.
- **Bounded monetary sensitivity:** ±5%/±10% perturbations changed mean AUC only slightly in the tested historical sample; this narrow measurement stress does not establish robustness to population, policy or macroeconomic shift.
- **Partial dependence:** correlated features can produce unrealistic combinations when one variable is changed independently.

The separate statsmodels comparator was fitted with 18,000 training rows only and scored on 6,000 validation rows only; it converged in seven iterations and recorded validation ROC-AUC 0.71608, log loss 0.46834 and Brier 0.14569. It is an exploratory comparator, distinct from the historical regularised Logistic Regression CV baseline. It did not select or alter the three frozen candidates.

## 8. Subgroup assessment

SEX and MARRIAGE are excluded from predictive inputs. Threshold-free validation descriptions are available for SEX, MARRIAGE and age bands. MARRIAGE category 3 has only 91 observations (20 defaults). The subgroup-calibration package produced 138 profiles, with 120 estimable and 18 withheld under minimum-support requirements. Subgroup intervals use record bootstrap and do not preserve duplicate clusters; exploratory intersectional contrasts are not adjusted for multiple comparisons.

A separate 17-cutoff grid from 0.10 to 0.90 produces grid-wide descriptive maxima of 0.2284 for demographic-parity difference and 0.2093 for equalized-odds difference across model variants and cutoffs. These are not measured at an approved operating threshold, do not establish a legal or policy violation, and are not a fairness pass/fail result. No fairness certification is claimed.

**Separate consumer-credit law boundary.** AGE remains one of the 21 predictors. If the model were proposed for a covered creditworthiness decision, a separate legal review would need to assess the current Regulation B treatment of age in scoring under [12 CFR §§ 1002.6(b)(2) and 1002.2(p)](https://www.consumerfinance.gov/rules-policy/regulations/1002/2026-07-21/6/). The current § 1002.6(a) text also states that the Act does not provide for an effects test in determining discrimination under the Act; older versions should not be substituted for the current text, and this statement is not a complete legal analysis. Any adverse-action workflow would also need to assess the specific-principal-reasons requirements in [§ 1002.9(b)(2)](https://www.consumerfinance.gov/rules-policy/regulations/1002/2026-07-21/9/) and its [Official Interpretations](https://www.consumerfinance.gov/rules-policy/regulations/1002/2026-07-21/interp-9/). CreditGuard does not generate applicant-level adverse-action reasons. This is a legal/compliance gap to assess for a real use case, not a conclusion that any particular entity or product is subject to a particular requirement.

## 9. Material findings and risk disposition

| Finding / risk | Assessment | Required response |
|---|---|---|
| IV-001 / RSK-001 — historical population and no out-of-time test | Open limitation | Obtain temporally and geographically relevant data with a defensible observation window and holdout. |
| IV-002 / RSK-002 — DQ-01 | Open accepted limitation | Retain group-aware treatment; characterize larger-group feature/label profile and impact without arbitrary quotas. |
| IV-006 / RSK-003 — Random Forest CV gap | Open, cause unknown | Preserve fold-level evidence and conduct separately authorized sensitivity work; do not retune based on one gap alone. |
| IV-005 / RSK-004 — subgroup support | Open limitation | Improve support, use cluster-aware uncertainty, define applicable assessment methodology and control multiple comparisons. |
| IV-003 / RSK-006 — missingness | Blocked | Define the serving missing-value contract and test it before missingness stress. |
| IV-004 / RSK-005 — calibration / threshold | Blocked / not performed | No probability or decision use until a governed calibration and threshold process is completed. |
| RSK-009 — final test | Blocked | Acceptance criteria are null; champion/calibrator freeze and signed one-time authorization are absent. |
| MR-11 / RSK-010 — prior test metadata exposure | Current export remediation verified; residual closure open | Inventory and disposition historical copies; obtain documented independent attestation before strict untouched-test claim. |
| RSK-008 — full reproducibility | Open | Resolve PR #63 clean-checkout failure and verify a complete fresh-checkout data-to-report run. |
| MDA-003 / MDA-005 — provenance and tracking | Partly addressed / open | Bind lineage in an evidence graph and demonstrate persisted tracking-store replay. |

Existing register ratings (Critical/High/Medium/Low) are project-level qualitative assessments. They are not institutional risk grades. The current register schema does not consistently require impact, severity rationale, due date, closure criteria and closure evidence as separate fields.

### MR-11: precise residual status

The exporter and sidecar-attestation changes are merged through PR #51 and PR #54. Release workflow 46275575811 generated artifact 15316430427 (SHA-256 `a9f0c17d6d2b762868ba522c0246ad7601cd3d0c6e42f17f1be784080fc6668f`). The inspected artifact retained only permitted final-test lineage metadata; no final-test rows appeared in split-index/group exports, outcome fields were withheld and sidecar no-export attestations were false. However, historical upstream artifacts had exposed aggregate outcomes and identifiers; historical copies remain retained. Therefore technical export control remediation is verified, but strict untouched-test attestation and historical-copy disposition remain open. The findings register's “Remediated” label must not be read as closure of the residual risk RSK-010.

## 10. Monitoring requirements

The current monitor is a local/CI prototype using governed reference/current batches, PSI, KS and Jensen–Shannon diagnostics, input-quality checks and delayed-labelled outcome metrics. Six deterministic scenarios are simulations. There is no live data connection or production telemetry. The thresholds in `config/monitoring_thresholds.yaml` are explicitly provisional, including PSI amber/red 0.10/0.25 and sample-support floors. The code makes alert impact advisory and does not authorize model rejection, policy change or retraining.

Before any live use, monitoring design would need representative baseline windows, cadence, delayed-label/censoring rules, statistically justified alert limits, subgroup monitoring, event handling, operational owner, escalation and documented change/revalidation triggers.

## 11. Approval conditions before any real lending use

At minimum, the following would need to be completed and evidenced for a separately scoped, legitimate use case:

1. Define the regulated legal entity, jurisdiction, product, decision process, intended population and applicable policies and law.
2. Obtain data that is current, representative and suitable for the target decision, with documented lineage, data rights, timing and quality.
3. Reassess conceptual soundness, model specifications, assumptions, feature semantics, correlated predictors, stability and alternative methods.
4. Resolve the generalisation and DQ-01 concerns, and obtain a genuine out-of-time and external or otherwise appropriately independent evaluation.
5. Complete independent validation by a suitably expert and organizationally independent reviewer, including challenge of all material findings and evidence.
6. Establish a governed calibration methodology, assess reliability with uncertainty, and set a decision threshold only after approved business costs, policies and legal constraints are known.
7. Complete the appropriate subgroup and consumer-impact assessment for the actual decision rule and applicable law; do not use the current descriptive grid as a substitute.
8. Define and test missing-value, out-of-range, unavailable-feature and input-rejection behaviour.
9. Resolve MR-11 historical-copy disposition and obtain an appropriately scoped untouched-test attestation before a final-test evaluation, if authorized.
10. Define model ownership, inventory, change control, production access, monitoring thresholds, incident playbooks, user controls and rollback/reapproval conditions.
11. Verify the full reproducible training/validation/report pipeline on an exact integrated revision and reconcile all evidence hashes.
12. Obtain genuine, documented approval from authorized governance within the relevant legal entity. No such approval is represented here.

## 12. Final model-use disposition

**NOT APPROVED FOR REAL LENDING USE.**

CreditGuard may be used only as an educational model-development and model-risk assessment demonstration. The current evidence does not establish current-population performance, calibrated probabilities, decision thresholds, fairness, untouched final-test performance, institutional independence, live monitoring, or approval for lending decisions. A model artifact, API, component workflow or documentation pack cannot override these limitations.

## 13. Key evidence and references

### Repository evidence
- Model card: [`docs/model_card.md`](../docs/model_card.md)
- Model inventory: [`docs/model_inventory.yaml`](../docs/model_inventory.yaml)
- Findings/risk registers: [`docs/findings_register.csv`](../docs/findings_register.csv), [`docs/risk_register.csv`](../docs/risk_register.csv)
- Data/DQ-01 evidence: [`docs/DQ01_TRAINING_EVIDENCE.md`](../docs/DQ01_TRAINING_EVIDENCE.md)
- Validation report: [`reports/validation_report.md`](validation_report.md)
- Validation addendum: [`reports/INDEPENDENT_VALIDATION_ADDENDUM.md`](INDEPENDENT_VALIDATION_ADDENDUM.md)
- Current artifact refresh: [`reports/current_artifact_validation_refresh.md`](current_artifact_validation_refresh.md)
- Conceptual challenge: [`reports/conceptual_challenge_integration.md`](conceptual_challenge_integration.md)
- Monitoring plan: [`docs/monitoring_plan.md`](../docs/monitoring_plan.md)
- Calibration and decision controls: [`docs/CALIBRATION_HANDOFF.md`](../docs/CALIBRATION_HANDOFF.md), [`config/validation_criteria.yaml`](../config/validation_criteria.yaml)
- Final-test controls: [`src/common/test_boundary.py`](../src/common/test_boundary.py), [`src/validation/gates.py`](../src/validation/gates.py)

### Public supervisory references
- Federal Reserve SR 26-2, 17 April 2026: https://www.federalreserve.gov/supervisionreg/srletters/SR2602.htm
- Joint Revised Guidance, 17 April 2026: https://www.federalreserve.gov/frrs/guidance/supervisory-guidance-on-model-risk-management.htm
- OCC Bulletin 2026-13, 17 April 2026: https://occ.gov/news-issuances/bulletins/2026/bulletin-2026-13.html
- Federal Reserve BHC Supervision Manual § 2126.0, September 2026: https://www.federalreserve.gov/publications/files/bhc-2124-2127.pdf#page=42
- CFPB Regulation B §§ 1002.2, 1002.6 and 1002.9, current version effective 21 July 2026: https://www.consumerfinance.gov/rules-policy/regulations/1002/2026-07-21/2/ ; https://www.consumerfinance.gov/rules-policy/regulations/1002/2026-07-21/6/ ; https://www.consumerfinance.gov/rules-policy/regulations/1002/2026-07-21/9/


## 14. Separate experimental 23-feature challenger (draft PR #68)

This experiment must be read separately from the integrated 21-feature baseline and the three frozen candidate artifacts. Draft PR #68 proposes two engineered repayment-history features—documented delay-month count and maximum documented delay code—for a Logistic Regression challenger. Five-fold StratifiedGroupKFold screening used the 18,000 training rows only; the feature set was fixed before scoring the 6,000-row validation partition. The experiment reports no final-test access and no overwritten core model artifacts.

| Metric | 21-feature LR comparator | 23-feature challenger | Difference (challenger − comparator) | Paired group-bootstrap 95% interval |
|---|---:|---:|---:|---:|
| ROC-AUC | 0.71617 | 0.76159 | +0.04541 | +0.03493 to +0.05596 |
| PR-AUC | 0.49757 | 0.51157 | +0.01401 | +0.00242 to +0.02468 |
| Brier | 0.14569 | 0.13932 | −0.00637 | −0.00808 to −0.00470 |
| Log loss | 0.46815 | 0.44298 | −0.02517 | −0.03037 to −0.02000 |

The paired bootstrap uses 1,000 duplicate-group resamples over 5,977 validation groups, seed 42. The two retained features have correlation 0.822; their standardized coefficients were positive in all five CV folds. These diagnostics support continued research on the feature hypothesis, not an independent causal interpretation or population-level conclusion.

**Status:** draft, unmerged PR #68. Exact-head workflow 46667291712 succeeded on a4a3598ce76ec7fa33d39ccddd64c6a4351795c9. The experiment has not been merged, integrated into the 21-feature feature contract, included in the fitted three-candidate artifact or independently approved. It does not change the model inventory baseline, model card results, candidate selection, calibration, threshold, final-test boundary or model-use restriction.


## 15. Prioritized remediation plan and unresolved questions

### Priority 0 — preserve the current safety boundary

1. Keep **NOT APPROVED FOR REAL LENDING USE** in force for every candidate and serving artifact.
2. Do not fit or approve a real calibrator, set an operating threshold, declare a production champion or access the final-test outcomes without the separately required signed authorization and frozen evidence.
3. Complete the MR-11 historical-copy inventory and disposition. Retain the original-exposure record, document the retained/withdrawn historical copies and obtain the appropriately scoped independent review before making a strict untouched-test attestation.

### Priority 1 — resolve integration and model-input blockers

4. Verify exact-head CI for PR #63 and run the dependent clean-checkout acquisition-to-report workflow on the exact integrated revision. Reconcile all source, split, artifact, prediction and report hashes; do not infer success from the PR description or component runs.
5. Obtain a serving-owned missing-value and invalid-input contract. Add tests for the documented behavior and only then conduct missingness stress.
6. Investigate DQ-01 and the Random Forest train/held-out-CV gap under a pre-specified, training/validation-only protocol. Retain uncertainty and do not infer that DQ-01 caused the gap or retune against the reserved test.

### Priority 2 — establish whether a new model/use case can be assessed

7. Define the intended population, product, time horizon, decision, legal entity/jurisdiction and data rights before treating this educational target as a real-use specification.
8. Obtain current, representative and timestamped data sufficient for temporal and external validation; the 2005 Taiwan cohort cannot provide that evidence.
9. Improve subgroup uncertainty and support, align analysis to an actual approved policy threshold if one is ever proposed, and obtain use-specific legal/compliance advice. Current descriptive statistics are not a fairness certification.
10. If pursuing PR #68's 23-feature hypothesis, complete review under change control, assess feature semantics and subgroup effects, integrate as a separately versioned change, and obtain full affected-scope independent revalidation. Do not overwrite the 21-feature evidence baseline.

### Unresolved questions

- What population, product, observation horizon and decision would any future model be intended to support?
- What lawful, current and time-stamped source data could support that population and purpose?
- What is the approved serving behavior for missing, non-finite, out-of-range and unseen-category inputs?
- What evidence explains the Random Forest generalisation gap, and how much of DQ-01's observed profile affects it?
- Which historical MR-11 copies remain, who controls their disposition, and what exact scope can an independent reviewer attest to?
- Who would hold actual model ownership, validation independence, use authority and operational monitoring responsibility in a future organization?
- What business costs, policy constraints and applicable legal rules would govern calibration, thresholds and decision outcomes?

These are prerequisites/questions, not completed actions or approvals. The current use restriction remains unchanged.


### PR #63 predecessor-run qualification

Current status: PR #63 remains open at current head `fd14b75893bbeee2464accd37d616a95333d98a8` (repository snapshot: 1 December 2026, 16:10:45 UTC). At that exact head, model training [46688032287](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032287), monitoring simulations [46688032400](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032400), independent validation [46688032279](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032279), DQ/missingness [46688032425](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032425), candidate/fairness diagnostics [46688032679](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032679) and serving API validation [46688032307](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032307) passed. Sidecar/conceptual-challenge run [46688032384](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032384) remains in progress at its conceptual-soundness/explainability step. CreditGuard CI [46688032389](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032389) is also in progress: its reproducibility/tests/data-evidence job passed, while the separate clean-checkout data-to-report job is still running. Full end-to-end acceptance remains pending; component passes do not establish a successful clean-checkout run.

Historical PR #63 snapshot: head `a5b23be8ab32bd584585bd61f5489f81a1139f10` (1 December 2026, 15:42:48 UTC). Its component checks and first reproducibility/tests/data-evidence job passed, but the clean-checkout data-to-report job was still in progress; that snapshot is superseded by the later head recorded above. The predecessor run history remains historical context only: run 46281094581 failed on an earlier commit at the Ruff/scoped-typing/full-unit-suite step; a separate run 46282447128 failed at `make train`. Neither predecessor result describes the current head.
