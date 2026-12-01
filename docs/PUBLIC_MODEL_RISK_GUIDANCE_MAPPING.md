# Public model-risk guidance mapping

**Assessment date:** 1 December 2026  
**Repository baseline reviewed:** `release/creditguard-integrated` at `148928a3e38ebf7b5ca73a3399b589fcf6f1effc`  
**Project status:** educational credit-risk modelling and model-risk case study  
**Use disposition:** **NOT APPROVED FOR REAL LENDING USE**

## 1. Purpose and boundaries

This document maps current public US supervisory model-risk guidance to evidence present in CreditGuard. It is a principles-based gap assessment, not a regulatory compliance assessment, supervisory opinion, certification, legal interpretation, or approval decision.

CreditGuard is an independently maintained educational project using a public historical dataset. It is not a regulated banking organization, does not have a banking charter, and has not been assessed by a prudential supervisor. The mapping therefore asks whether the project demonstrates useful model-risk disciplines; it does not claim that supervisory expectations apply directly to the repository.

The model-risk principles are relevant to the project's statistical credit-default models. They are not a substitute for determining which laws, regulations, supervisory guidance, or internal policies apply to a particular regulated legal entity.

## 2. Current authoritative public guidance

The sources below were checked on 1 December 2026. Publication status and scope matter: older references should not be presented as current controlling model-risk guidance after the April 2026 interagency revision.

| Publication | Date and issuing body | Current status and scope |
|---|---|---|
| [Federal Reserve SR 26-2 — Revised Guidance on Model Risk Management](https://www.federalreserve.gov/supervisionreg/srletters/SR2602.htm) | 17 April 2026; Federal Reserve letter conveying joint Federal Reserve, OCC and FDIC guidance | Replaces SR 11-7 (4 April 2011) and SR 21-8 (9 April 2021). The letter says it is expected to be most relevant to banking organizations over $30bn in total assets regulated by the Federal Reserve. The attached revised guidance uses a risk-based, size- and complexity-sensitive approach. |
| [Interagency Revised Guidance on Model Risk Management](https://www.federalreserve.gov/frrs/guidance/supervisory-guidance-on-model-risk-management.htm) | 17 April 2026; Federal Reserve, OCC and FDIC | Current joint statement of sound principles covering model-risk concepts, development and use, validation and monitoring, governance and controls, and third-party products. It is expressly non-prescriptive and does not establish enforceable standards. |
| [OCC Bulletin 2026-13 — Model Risk Management: Revised Guidance](https://occ.gov/news-issuances/bulletins/2026/bulletin-2026-13.html) | 17 April 2026; Office of the Comptroller of the Currency | Issued to OCC supervisory audiences and addressed to CEOs of national banks, federal savings associations, and federal branches and agencies, among others. It rescinds OCC Bulletin 2011-12 and specified additional OCC issuances. It says the guidance is applicable to community banks subject to the limitations in the interagency guidance. |
| [Federal Reserve Bank Holding Company Supervision Manual, Section 2126.0 — Model Risk Management](https://www.federalreserve.gov/publications/files/bhc-2124-2127.pdf#page=42) | September 2026 manual section | Reorganizes and conveys the April 2026 interagency guidance. It is a useful current supervisory-manual reference, not a separate model-specific approval standard. See §§ 2126.0.1–2126.0.7. |
| [FDIC release — Agencies Issue Revised Model Risk Guidance](https://www.fdic.gov/news/press-releases/2026/agencies-issue-revised-model-risk-guidance) | 17 April 2026; FDIC announcement of joint agency action | Confirms the joint guidance and the FDIC's rescission of its prior adoption/related issuances, including FIL-22-2017 and FIL-27-2021. |

### 2.1 Superseded and rescinded publications

- SR 26-2 expressly supersedes SR 11-7 and SR 21-8. SR 11-7 should therefore be cited as historical background only, not as the current interagency MRM guidance.
- OCC Bulletin 2026-13 expressly rescinds OCC Bulletin 2011-12, the OCC Comptroller's Handbook Model Risk Management booklet, OCC Bulletin 1997-24 on credit-scoring models, and OCC Bulletin 2021-19 concerning BSA/AML model systems.
- The FDIC's 17 April 2026 announcement records the corresponding withdrawal of prior FDIC issuances, including FIL-22-2017 and FIL-27-2021.
- The supersession of old model-risk guidance does not repeal otherwise applicable statutes, regulations, consumer-protection requirements, safety-and-soundness obligations, or institution-specific policies.

### 2.2 What the guidance is—and is not

**Supervisory expectations and sound principles.** The revised guidance describes practices supervisors consider useful for managing model risk. It covers development, validation, monitoring, governance, roles, inventory, documentation and vendor products. Its central approach is risk-based: rigor should reflect inherent model risk, exposure, purpose, use, size and complexity.

**General model-risk principles.** Concepts such as conceptual soundness, independent challenge, outcomes analysis, data relevance, limitations, monitoring, evidence traceability and model-use restrictions are useful analytical principles beyond a single regulator's jurisdiction. Applying them to an educational project is a design choice, not a claim that the project is subject to the guidance.

**Institution-specific internal policy.** A regulated organization may adopt internal model-risk policies, model tiers, validation frequencies, approval authorities, materiality criteria, severity taxonomies, use restrictions and escalation rules. Such internal policies can be more specific or more demanding than public supervisory guidance. No private policy has been supplied or assumed in this review. CreditGuard's project-level criteria and registers must not be represented as any institution's internal standard.

**Requirements for a particular legal entity.** Applicability depends on the entity's charter, regulator, legal status, activities, consolidated structure, model use, size and exposure. SR 26-2 describes its most relevant population as Federal Reserve-regulated banking organizations above $30bn. OCC Bulletin 2026-13 is directed to OCC-regulated audiences and includes its community-bank qualification. The interagency guidance notes that it may also be relevant to smaller institutions with significant model-risk exposure. None of those statements establishes which legal entities within any wider corporate group are supervised by which agency, or what internal policy applies to them. That determination requires entity-specific legal and regulatory analysis.

**Not a checklist or certification.** The agencies state that the guidance does not set enforceable standards or prescriptive requirements and that non-compliance with the guidance itself will not result in supervisory criticism. This does not insulate a banking organization from action for violations of law or unsafe or unsound practices associated with insufficient model-risk management.

### 2.3 Scope of the term “model”

The revised guidance describes a model as a complex quantitative method, system or approach that applies statistical, economic or financial theories to transform inputs into quantitative estimates. Simple arithmetic and deterministic rule-based processes without an underpinning statistical, economic or financial theory are excluded from that definition. CreditGuard's fitted Logistic Regression, Random Forest and XGBoost estimators are statistical predictive models within the ordinary subject matter of the guidance. This observation does not make the project itself a regulated entity.

The April 2026 guidance excludes generative and agentic AI models from its scope, while stating that the principles apply to traditional statistical and quantitative models and non-generative, non-agentic AI. CreditGuard's statistical estimators are assessed on that basis.

### 2.4 Adjacent consumer-credit law is a separate analysis

The model-risk guidance above is supervisory guidance, not a substitute for consumer-credit law. If a model is used in a covered credit transaction, the applicable legal entity and product require a separate legal and compliance analysis. Two current Regulation B provisions are especially relevant to a creditworthiness model:

- **Age as a scoring variable.** The current CFPB versions of [12 CFR § 1002.6](https://www.consumerfinance.gov/rules-policy/regulations/1002/2026-07-21/6/) and [§ 1002.2](https://www.consumerfinance.gov/rules-policy/regulations/1002/2026-07-21/2/) (effective 21 July 2026) address prohibited-basis information and the conditions for considering age in a credit-scoring system. Section 1002.6(b)(2) permits age to be considered directly in a system that is demonstrably and statistically sound under § 1002.2(p), subject to the rule that applicants age 62 or older are treated at least as favourably as applicants under 62. The current § 1002.6(a) text also states that the Act does not provide for an effects test in determining discrimination under the Act. This current wording should not be replaced with language from an older version of Regulation B; it is not a complete assessment of other applicable laws, case law or supervisory interpretations. CreditGuard retains AGE as one of its 21 predictors. This project has not established that its historical dataset, model or use meets the regulatory definition or conditions, and makes no legal conclusion about age use.
- **Adverse-action reasons.** Current [12 CFR § 1002.9](https://www.consumerfinance.gov/rules-policy/regulations/1002/2026-07-21/9/) requires the principal reasons for adverse action to be specific under § 1002.9(b)(2). The [Official Interpretations](https://www.consumerfinance.gov/rules-policy/regulations/1002/2026-07-21/interp-9/) explain that disclosed reasons must relate to and accurately describe factors actually considered or scored. CreditGuard does not implement applicant-level adverse-action reason selection or notices. Global feature importance, permutation importance or a generic explanation should not be assumed to satisfy that separate requirement.

These are conditional legal considerations, not additional MRM rules and not a statement that they apply to every legal entity or every product. A deployment proposal would need counsel to assess the transaction, creditor, jurisdiction, relevant version of the law and any applicable exceptions.

## 3. Evidence status vocabulary

The status attached to a control must be read precisely:

- **Implemented:** code, configuration or documentation for the control exists in the reviewed release tree.
- **Integrated into release:** the control is present on `release/creditguard-integrated` at the baseline SHA above, rather than only on a feature branch or open pull request.
- **Verified on identified revision:** a named workflow or test result supports the claim for a specific commit or artifact. It does not automatically verify later revisions.
- **Under review:** proposed work remains in an open pull request or has not passed the required review/integration step.
- **Blocked:** an explicit dependency or authorization prevents the next step.
- **Not performed:** the project has not executed the activity. A control that prevents unauthorized execution is not evidence that the underlying activity occurred.

A passing unit test, a green component workflow, a successful artifact load, and an end-to-end clean-checkout run are different kinds of evidence.

## 4. Principle-to-evidence assessment

### 4.1 Model development governance and intended use

**Public principle.** Development should begin with a clear purpose, align data and methodology to the intended use, make important assumptions and judgments visible, and test alternative methods and data quality in a manner proportionate to risk.

**Why it matters.** A technically correct score can still be inappropriate when the target, population, feature semantics or decision context do not match the proposed use.

**CreditGuard evidence.**
- `docs/model_card.md` identifies next-month credit-card default prediction as the educational objective and prohibits real lending use.
- `src/development/train.py`, `params.yaml`, and `config/validation_criteria.yaml` record candidate methods, fold-local preprocessing and pre-registered selection criteria.
- The feature contract contains 21 predictive variables; source ID is lineage-only and SEX/MARRIAGE are kept in separate aligned sidecars.
- `docs/PROJECT_ARCHITECTURE.md` distinguishes the target lifecycle from stages not yet run together.

**Status.** Purpose, input contract and model-development code are implemented and integrated. Controlled three-candidate training is verified by workflow 46134589735, artifact 15260620104, SHA-256 `8c55a6120edb20ba06135f20638a72c38d00097556d7d33601daa3e2d4074449`. Clean-process load and prediction parity were recorded in run 46135028121, artifact 15260038480. Full data-to-report reproducibility is **under review**, not complete.

**Gaps and response.** The intended use is educational, so no lending policy, applicant workflow, product decision or business loss function has been defined. Keep use restrictions explicit. A future real-use case would need a separately specified target, population, decision context, data rights, user requirements and approved methodology before development could be assessed for that purpose.

### 4.2 Data quality, representativeness and lineage

**Public principle.** Development and validation should critically assess input quality, source relevance, assumptions, representativeness and whether the data support the model's intended application. Data constraints should be documented and reflected in use limitations.

**Why it matters.** Leakage controls do not establish population representativeness. A split can be internally sound yet fail to represent the population to which a model might later be applied.

**CreditGuard evidence.**
- `src/development/data.py` implements source checks, transformations and duplicate-feature-group-aware splits.
- `src/development/sidecars.py`, `scripts/export_validation_sidecars.py` and the validation-sidecar manifest separate row-keyed features, labels, sensitive attributes and duplicate-group identifiers.
- Data/sidecar assessment run 46159379571 verifies row keys, split membership, hashes and group isolation for its identified revision.
- `docs/DQ01_TRAINING_EVIDENCE.md` characterizes the 17 larger repeated groups using training-only evidence.

**Status.** Data checks, lineage and duplicate-group isolation are implemented and integrated; the relevant component evidence is verified on identified revisions. The split has 18,000 training, 6,000 validation and 6,000 reserved-test rows (seed 42). DQ-01 remains an **open representativeness limitation**, not observed cross-split duplicate leakage.

**Gaps and response.**
- The source is 30,000 historical Taiwan observations from 2005 and has no suitable observation timestamp for out-of-time validation.
- Seventeen size-three/four repeated-feature groups (55 rows) are all in training. They contain 17 defaults and 38 non-defaults (30.91% default rate versus 22.12% in the full training partition; +8.79 percentage points). Thirteen groups (41 rows) have conflicting target labels. Impact on model metrics is unmeasured.
- Group-aware partitioning and CV reduce identical-feature-group contamination across partitions/folds; they do not resolve temporal or geographic representativeness.
- The small number of repeated groups in validation (23 pairs) is insufficient to establish that all dependence has been accounted for.

Retain DQ-01, report the distribution and label conflicts, and assess influence with training-only or explicitly group-aware sensitivity analysis. Do not invent allocation quotas or describe the observed concentration as leakage.

### 4.3 Conceptual soundness and effective challenge

**Public principle.** Validation should critically assess model design, assumptions, qualitative judgments, input selection, construction and development testing. Benchmarking or interpretability analysis may be appropriate depending on the model.

**Why it matters.** A high rank statistic can coexist with fragile feature dependence, implausible responses, unstable coefficients or an unrepresentative development sample.

**CreditGuard evidence.**
- `src/validation/challenge.py`, `explainability.py`, `sensitivity.py` and the conceptual-challenge report provide feature-group ablation, grouped permutation, partial-dependence and repayment-direction probes.
- Repayment-status variables are the strongest validation discrimination contributors: grouped permutation mean AUC drops are approximately 0.167, 0.167 and 0.169 for Logistic Regression, Random Forest and XGBoost.
- In the separately scoped statsmodels Logistic Regression challenger, all six monthly bill-amount terms have VIF above 10; the maximum reported VIF is 26.43 for BILL_AMT2, indicating substantial linear dependence in that design.
- `reports/conceptual_challenge_integration.md` documents the separately fitted comparator and its train-only fitting/validation-only scoring boundary.

**Status.** Conceptual-challenge code and reports are integrated through PR #58 (merge commit `5a96d8288cd5e374c1e01b14660b91a8a70f7bc0`). Exact-head evidence is recorded for the challenge workflow and its artifacts. These are diagnostic challenges, not causal explanations, a policy decision, or external institutional challenge.

**Gaps and response.** Partial-dependence substitutions can create unrealistic combinations among correlated variables. Repayment-code monotonicity probes are domain-sensitive and do not make undocumented codes ordinal by assumption. Extend domain review using documented source semantics and realistic scenario design; do not interpret permutation or VIF as causal proof.

### 4.4 Independent validation and effective challenge

**Public principle.** Validation should assess reliability, assumptions, methods, data, limitations and outcomes; scope and rigor should reflect model use and materiality. Technical objectivity and expertise matter. Validation generally precedes first use.

**Why it matters.** Development metrics are not self-authenticating. Independent calculations and adversarial tests can detect lineage, implementation, performance and interpretation errors.

**CreditGuard evidence.**
- `src/validation/` is a separate package and does not import `src/development/` for its core assessment calculations.
- `docs/VALIDATION_METHODOLOGY.md`, `reports/validation_report.md`, and `reports/INDEPENDENT_VALIDATION_ADDENDUM.md` document metric definitions, input checks, bootstrap methods, and limitations.
- PR #11 integrated the independent-validation foundation (merge commit `1094273b7a628d592d6ada38e2beed3442c2ae3e`).
- A separate training-only statsmodels Logistic Regression comparator used 18,000 training rows for preprocessing and fitting and 6,000 validation rows for scoring only; it converged in seven iterations and achieved validation ROC-AUC 0.71608, log loss 0.46834 and Brier 0.14569.

**Status.** Validation code and methodology are integrated. Sidecar and component checks have passed on identified implementation revisions. The separate package provides **methodological separation**, not actual institutional independence: this is a single-owner educational project, with no separate organizational validator, delegated authority or independent reviewer standing.

**Gaps and response.** Do not describe the work as an external or formal second-line validation. A real governance process would require an objectively independent reviewer with appropriate expertise and authority, evidence of scope, review comments, resolution tracking and an independently approved disposition.

### 4.5 Outcomes analysis and performance uncertainty

**Public principle.** Outcomes analysis compares model outputs with corresponding outcomes, tests performance relative to the objective and intended use, and investigates meaningful deterioration using appropriate evidence and established performance expectations.

**Why it matters.** Discrimination, calibration, error costs and uncertainty answer different questions. Reported performance must be tied to a defined sample, data version and evaluation procedure.

**CreditGuard evidence.**
- `reports/validation_report.md` records raw validation metrics for all three candidates.
- `reports/current_artifact_validation_refresh.md` binds the corrected artifact to existing predictions, labels and split hashes; it expressly does not claim to recalculate the historical metrics.
- Group bootstrap uses 1,000 duplicate-group resamples with seed 42.

**Status.** Frozen train/validation performance evidence is documented. The historical metric calculation is not the same event as the later artifact refresh; that provenance caveat is material and should remain visible.

**Gaps and response.**
- XGBoost ROC-AUC 0.7884, Random Forest 0.7836 and Logistic Regression 0.7162; corresponding group-bootstrap 95% intervals are [0.7732, 0.8027], [0.7681, 0.7982] and [0.6979, 0.7342].
- XGBoost exceeds Random Forest by 0.00484 ROC-AUC, inside the registered 0.005 tolerance. The supplied marginal intervals overlap; this does not establish equivalence or prove a paired difference is insignificant.
- These validation results also feed the registered candidate-disposition rule. As a result, the selected development candidate's validation results are not a fresh untouched estimate after selection.
- The Random Forest mean training-minus-held-out-CV ROC-AUC gap is 0.1422 over five folds; the cause is not identified. Its held-out CV mean AUC is 0.7845 and frozen validation AUC 0.7836. Do not attribute the gap to DQ-01 without evidence.
- Validation has 5,977 duplicate groups, only 23 of which are repeated pairs. Group-bootstrap interval widths were 0.913–1.052 times row-bootstrap widths; they were not uniformly wider.

Obtain a genuinely untouched future evaluation cohort (preferably temporal and population-relevant) before making a generalisation claim for another period or market.

### 4.6 Subgroup assessment and fairness limitations

**Public principle.** Validation should challenge model behaviour and limitations in ways appropriate to intended use. The public MRM guidance does not prescribe one universal fairness metric or legal test.

**Why it matters.** Overall discrimination may conceal subgroup error differences. Small groups and threshold choice can make subgroup metrics unstable.

**CreditGuard evidence.**
- SEX and MARRIAGE are excluded from predictive inputs but preserved in separate sidecars; AGE remains a model feature.
- `src/validation/fairness.py` and `decision_diagnostics.py` calculate subgroup profiles and diagnostic threshold sweeps.
- The candidate/fairness diagnostics report evaluates 17 fixed diagnostic cutoffs from 0.10 through 0.90. Grid-wide maximum descriptive demographic-parity difference is 0.2284 and maximum equalized-odds difference is 0.2093 across candidate/variant/group/cutoff combinations.
- The subgroup-calibration assessment contains 138 profiles: 120 estimable; 18 withheld for insufficient support. MARRIAGE category 3 has 91 validation observations.

**Status.** Diagnostic code/results are integrated through PR #48 (merge commit `57acf0fb76a4eaaeb82e4f2d7174ae4b97c904e3`). Results are descriptive. The sweep thresholds are diagnostics only, not operating thresholds or acceptance criteria.

**Gaps and response.** Subgroup confidence intervals use record-level bootstrap and do not preserve duplicate clusters. The 91-row group is small; 18 profiles are withheld under minimum support requirements. Pairwise subgroup calibration contrasts are exploratory and not adjusted for multiple comparisons. No fairness certification or legal fair-lending conclusion is claimed. Any future fairness evaluation must define the applicable population, decision policy, threshold, error-cost context, subgroup support and legally appropriate tests before interpretation.

### 4.7 Calibration, candidate selection and operating threshold

**Public principle.** Model-use controls should prevent scores being used outside their validated purpose. Assumptions, limitations and output meaning should be understood before decisions are based on them.

**Why it matters.** Discrimination measures ranking, not the accuracy of an individual probability or the appropriateness of a decision cut-off. Calibration and threshold choice depend on the intended population, event rate, costs, policy and constraints.

**CreditGuard evidence.**
- `config/validation_criteria.yaml` is marked registered (27 November 2026). Training-only CV negative log loss is the primary tuning metric; the registered candidate rule considers validation AUC within 0.005 of the best, a converged raw validation calibration slope in [0.90, 1.10], and a stated simplicity order.
- The resulting report identifies Random Forest as the **development candidate**: it is within 0.005 of XGBoost and appears earlier in the simplicity order. It is not a production champion.
- Raw validation calibration slopes are 0.9697, 1.0094 and 1.0157 for Logistic Regression, Random Forest and XGBoost, respectively. These are diagnostics, not a fitted calibration mapping.
- `config/trusted_supervisor_keys.json` has an empty trust list; the real-data handoff is unsigned. `src/development/calibration_security.py` and `calibrate.py` enforce fail-closed authorization for real calibration and threshold operations.
- Registered acceptance values for minimum final-test AUC, maximum train/test AUC gap and maximum subgroup TPR gap remain null.

**Status.** Criteria and authorization controls are integrated. Real calibration fitting, operating-threshold selection, champion approval and final-test evaluation are **blocked / not performed**.

**Gaps and response.** Do not infer calibrated probability quality from ROC-AUC, raw slope or Brier alone. A future authorized process would need a defined objective, calibration sample design, cross-fit or held-out methodology, calibration-method comparison, uncertainty, decision costs and policy constraints. Threshold selection must be performed on appropriately separated data under an approved decision framework—not by selecting the best-looking result on the final test partition.

### 4.8 Model monitoring and change control

**Public principle.** Ongoing monitoring should test whether a model remains fit for its purpose as products, exposures, clients, data relevance and market conditions change. A documented response to deterioration is important. Changes should be assessed before the revised model is used.

**Why it matters.** A model may degrade after changes in population, policy, feature capture, macroeconomic conditions or implementation—even when its original validation was sound.

**CreditGuard evidence.**
- `src/monitoring/psi.py`, `distribution.py` and `run_monitor.py` implement batch-level PSI, KS and Jensen–Shannon diagnostics, input-quality checks, delayed-label handling and reporting.
- `docs/monitoring_input_contract.md` requires governed batch files, 21 features, actual model scores, one model version and timezone-aware scoring timestamps. Labels are used only after `label_available_at`.
- `docs/monitoring_plan.md` states that six scenarios are deterministic simulations and there is no live telemetry.
- `config/monitoring_thresholds.yaml` marks all settings provisional. PSI bands are 0.10/0.25; KS and JS support floors are 100 observations; several other illustrative bands are also configured.
- The alert output states that its impact is advisory only and does not approve/reject a model, change policy or trigger retraining.

**Status.** A local/CI monitoring prototype and synthetic scenarios are implemented and integrated. It is not live production monitoring, does not establish drift on actual customers and has no approved operational thresholds.

**Gaps and response.** Define representative reference windows, monitoring cadence, delayed-label and censoring treatment, alert calibration, sample-size rules, subgroup monitoring, incident ownership, escalation, override/retraining controls and change revalidation before any operational use. Treat provisional thresholds as development settings only.

### 4.9 Approval, model-use restrictions and final-test gates

**Public principle.** A model's use should be consistent with its intended purpose and known limitations. Validation generally precedes use. If a model is used while material limitations remain, restrictions and additional monitoring may be appropriate. The guidance does not prescribe a universal approval committee or signature workflow.

**Why it matters.** A model can be technically available but not approved for decision use. Separating deployment readiness from model approval prevents operational capability from being mistaken for governance authority.

**CreditGuard evidence.**
- The model card and inventory explicitly state no production champion, calibrator, approved threshold or real-lending approval.
- Serving readiness fails closed where the manifest does not indicate serving approval. The trust store is empty.
- `src/validation/gates.py` requires registered non-null acceptance criteria, a frozen champion/calibrator/model manifest and signed one-time authorization before final-test evaluation.
- The final-test export validator `src/common/test_boundary.py` is called by data/report export paths.

**Status.** Restrictions and protective gates are implemented and integrated. The final-test gate is **blocked** because the acceptance thresholds are unresolved, no champion/calibrator is frozen and no valid authorization exists. No final-test evaluation has been performed.

**Gaps and response.** Maintain the prohibited-use statement. Resolve historical-copy disposition and independent attestation before representing the test metadata boundary as strictly untouched. Do not weaken gates or fill null acceptance thresholds merely to enable a run.

### 4.10 Documentation, model inventory and ownership

**Public principle.** Effective governance is supported by clear responsibilities, an inventory containing enough information to understand model risk at individual and aggregate levels, and documentation that supports continuity, remediation and tracking of recommendations and exceptions.

**Why it matters.** Technical results are difficult to govern when a reviewer cannot identify the model version, owner, intended purpose, approval state, limitations, evidence or unresolved actions.

**CreditGuard evidence.**
- `docs/model_inventory.yaml` identifies three development candidates by ID, model family, version, artifact and manifest hashes, performance values and approval flags.
- `docs/model_card.md`, architecture, validation reports, handoff documents and registers provide substantial documentation.
- `docs/findings_register.csv` records ID, area, description, evidence, severity, recommendation, functional owner and status.
- `docs/risk_register.csv` records risk, cause, impact, qualitative likelihood/severity, control, residual risk, functional owner and status.

**Status.** Inventory, model card, evidence reports and registers are present and integrated. The model inventory has useful artifact and lifecycle data but is not a complete institutional inventory. Register ownership is expressed as functional labels; it does not establish named accountable owners or actual independent functions.

**Gaps and response.**
- Add accountable owner roles, lifecycle dates, validation date/scope, approved uses, prohibited uses, materiality rationale, change history and related findings to the inventory.
- Add explicit business/model-risk impact, severity rationale, revision-bound evidence, closure criteria, closure evidence, due date and residual-risk acceptance authority to findings.
- Add closure criteria and review dates to the risk register. Link each risk to relevant finding IDs and control evidence.
- Use function names as proposed responsibilities only; do not invent reviewers, committees, stakeholders or sign-offs.

### 4.11 Findings management and remediation tracking

**Public principle.** Governance documentation should make recommendations, responses, exceptions and remediation trackable. Closure should be supported by sufficient evidence and should not erase residual limitations.

**Why it matters.** “Fixed” can refer to a code defect, an export control, a historical evidence problem or a full risk closure. Those states are not interchangeable.

**CreditGuard evidence.**
- Both registers are populated and include evidence, recommendation, functional ownership and status.
- MR-11 records prior exposure of final-test outcome-summary metadata and test identifiers. Exporter remediation is integrated through PR #51 and PR #54; a real-data regenerated artifact from workflow 46275575811 passed current boundary checks (artifact 15316430427; SHA-256 `a9f0c17d6d2b762868ba522c0246ad7601cd3d0c6e42f17f1be784080fc6668f`).
- The current MR-11 findings row says “Remediated”, while RSK-010 remains open and the model card/other governance reports withhold strict untouched-test attestation because historical artifacts/copies remain.

**Status.** The technical exporter/attestation remediation is integrated and verified on its identified release revision. The residual historical-copy disposition and strict attestation are **open**. Do not close the entire residual governance issue based solely on current-run scans.

**Gaps and response.** Split the record into (a) technical export control remediation and (b) residual historical artifact/copy disposition and attestation. Attach exact current-run hashes, historical-copy inventory/disposition evidence, reviewer conclusion where genuinely obtained, closure criteria and date. Until then, describe the technical control as remediated and the strict attestation as withheld.

### 4.12 End-to-end reproducibility and release integration

**Principle applied.** Traceable inputs and outputs support development, validation and documentation. Component evidence must not be mistaken for a complete repeatable lifecycle.

**CreditGuard evidence.**
- The release contains training, sidecar, validation, governance and monitoring components.
- PR #63 proposes a DVC/Make clean-checkout data-to-report path, but is open and unmerged.
- An earlier PR #63 head, `0997efbf74e02a5c97af78e419d729387616cfb1`, had a clean-checkout failure at `make train` (run 46282447128). Its logs showed `validate_test_boundary()` rejecting flattened `final_test_row_identifiers_found` keys inside the prior `test_boundary_validation.json` summary. That was a validator/report interaction, not evidence that model training metrics failed.
- The current PR #63 branch includes a validator self-scan repair and regression coverage for valid summaries, malformed/lookalike fields and prohibited export evidence. The current exact head is `fd14b75893bbeee2464accd37d616a95333d98a8` (status snapshot: 1 December 2026). At that head, all seven component checks passed: training run 46688032287, monitoring run 46688032400, independent validation run 46688032279, sidecar/conceptual-challenge run 46688032384, DQ/missingness run 46688032425, candidate/fairness run 46688032679 and serving validation run 46688032307. CreditGuard CI run 46688032389 passed its reproducibility/tests/data-evidence job; the separate clean-checkout data-to-report job remains in progress.

**Status.** PR #63 remains open at head `fd14b75893bbeee2464accd37d616a95333d98a8` (latest workflow status checked 1 December 2026). At this exact head, all seven component workflows passed: model training [46688032287](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032287), monitoring simulations [46688032400](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032400), independent validation [46688032279](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032279), sidecar/conceptual challenge [46688032384](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032384), candidate/fairness diagnostics [46688032679](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032679), DQ/missingness [46688032425](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032425) and serving API validation [46688032307](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032307). CreditGuard CI [46688032389](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032389) passed its reproducibility/tests/data-evidence job; the separate clean-checkout data-to-report job remains in progress. End-to-end integration acceptance is not yet established. Full lifecycle integration is **under review / not verified**; no end-to-end success is claimed.

**Gaps and response.** Complete the current exact-head fresh-checkout run, inspect every generated provenance and report artifact, reconcile their hashes, and review the result before merge. This documentation mapping does not alter the open integration work.

## 5. Findings and risk-register quality review

The existing registers provide a useful base but do not yet implement a fully closed-loop findings process.

| Register | Present strengths | Gaps found in the release snapshot | Recommended improvement |
|---|---|---|---|
| `docs/findings_register.csv` | ID, area, finding, evidence, severity, recommendation, functional owner and status | No separate impact field, explicit severity rationale, due date, closure criteria, closure evidence or residual-risk acceptance authority. Evidence may reference paths/runs without consistently binding a source commit. | Add impact, rationale, revision/artifact-bound evidence, owner role, due date, closure criteria, closure evidence, disposition, residual risk and dated review. |
| `docs/risk_register.csv` | Risk, cause, impact, qualitative likelihood/severity, control, residual risk, functional owner and status | No explicit linked finding IDs, dated review, closure criteria, closure evidence or risk-acceptance authority. | Cross-link to findings; record review date, treatment decision, measurable closure criteria and who can accept residual risk in the project context. |
| `docs/model_inventory.yaml` | Model IDs, names/types, version, artifact and manifest hashes, validation metrics, calibrated/approval/test flags | No accountable named owner, formal materiality classification, last validation date/scope, change history, or complete approval/use history. | Extend as a project inventory while clearly leaving institutional ownership and materiality unassigned. |

All existing High/Medium/Low/Critical labels are **project-level qualitative assessments**, not formal institutional model-risk ratings, supervisory classifications or externally validated severity grades. No numerical risk score or probability of loss is implied.

### 5.1 Material register items

| Item | Current assessment | Recommended closure evidence |
|---|---|---|
| Random Forest generalisation gap (IV-006 / RSK-003) | Open. Mean train-minus-held-out-CV AUC gap 0.1422 over five folds; cause not established. | Reproducible fold-level review, alternative explanations, sensitivity analyses on authorized training/validation evidence, and documented disposition. No retuning based solely on the current gap. |
| DQ-01 duplicate-group profile (IV-002 / RSK-002) | Open accepted limitation. 17 larger groups / 55 rows concentrated in training; no cross-split group leakage; performance impact unmeasured. | Training-only group profile and influence evidence, repeated-seed diagnostics, explicit acceptance or redesign rationale. Do not manufacture quotas. |
| Small subgroup support (IV-005 / RSK-004) | Open. MARRIAGE=3 has n=91; 18 subgroup calibration profiles withheld. Subgroup intervals are record-bootstrap, not group-cluster bootstrap. | Minimum support policy, cluster-aware uncertainty where feasible, multiple-comparison caveat and legally appropriate future assessment. |
| Historical/geographic representativeness (IV-001 / RSK-001) | Open. Taiwan 2005 cohort; no suitable timestamp for out-of-time test. | Newer target-population data with documented sampling frame and temporal holdout, plus stability analysis. |
| Missingness stress (IV-003 / RSK-006) | Blocked by undefined serving missing-value contract. | Approved feature-by-feature missingness policy, production-equivalent tests, then bounded validation challenge. |
| Calibration and threshold use (IV-004 / RSK-005) | Blocked / not performed. Scores raw; no calibrator, operating threshold, risk band or real champion approved. | Authorized calibration experiment, independent review, decision-cost and policy specification, approval record, model/manifest hashes, and threshold-specific subgroup assessment. |
| Final-test evaluation (RSK-009) | Blocked. Acceptance values null; no frozen champion/calibrator and no signed one-time authorization. | Pre-registered non-null acceptance criteria, frozen candidate package, authorized evaluation, one-time gate evidence, independent report and documented decision. |
| MR-11 historical copies (MR-11 / RSK-010) | Current export control remediated; residual historical copy disposition and strict attestation remain open. | Historical artifact inventory, retained/withdrawn copy decisions, current artifact checks, independent attestation, dated closure record. |
| End-to-end reproducibility (RSK-008) | Open. PR #63 is unmerged; all seven component workflows passed, but the exact-head clean-checkout data-to-report job remains in progress. | Exact-head successful fresh-checkout run, complete artifact hashes and a reviewed integration merge. |
| MDA-003 — provenance | Partly addressed. Provenance is distributed across hashes and manifests rather than one complete evidence graph. | Bind source, data, split, model, prediction, diagnostic and report hashes into a single traceable evidence chain. |
| MDA-005 — experiment tracking | Open, low in the project register. Mock-client tests exist, but persisted tracking-store replay is not demonstrated. | Demonstrate local tracking-store replay, artifact portability and provenance integrity on a clean checkout. |
| MDA-006 — specification verification | Open, low in the project register. No authoritative external production specification has been supplied against which all feature, label and policy semantics can be verified. | Keep the project specification explicit; verify source-dataset definitions and transformations against authoritative dataset documentation. Do not represent an absent production specification as a passed control. |

The register also marks MDA-001 (clean-process portability), MDA-002 (split integrity) and MDA-007 (producer/consumer handoff) as closed. This review does not reopen those items absent contradictory evidence; their closure remains limited to the scope and revision-bound evidence recorded in the respective findings.

## 6. Practical review conclusions

1. The strongest current controls are the explicit non-use boundary, feature/sidecar separation, duplicate-group-aware partitioning, frozen artifact provenance, independent calculation package, MR-11 export validator and fail-closed calibration/final-test gates.
2. The most important residual risks are representativeness, the Random Forest CV gap, subgroup support and uncertainty, missingness policy, uncalibrated scores, unapproved thresholds, withheld test attestation and incomplete end-to-end reproducibility.
3. The technical validation package is useful evidence of analytical challenge, but single-owner authorship means it does not create actual organizational independence.
4. The release should continue to be treated as an educational demonstration. A deployable API or passing component tests cannot override the explicit model-use restriction.

## 7. Primary source references

1. Federal Reserve, SR 26-2, *Revised Guidance on Model Risk Management*, 17 April 2026: https://www.federalreserve.gov/supervisionreg/srletters/SR2602.htm
2. Federal Reserve / OCC / FDIC, *Revised Guidance on Model Risk Management*, 17 April 2026: https://www.federalreserve.gov/frrs/guidance/supervisory-guidance-on-model-risk-management.htm
3. OCC Bulletin 2026-13, *Model Risk Management: Revised Guidance*, 17 April 2026: https://occ.gov/news-issuances/bulletins/2026/bulletin-2026-13.html
4. Federal Reserve, *Bank Holding Company Supervision Manual*, Section 2126.0, September 2026: https://www.federalreserve.gov/publications/files/bhc-2124-2127.pdf#page=42
5. FDIC, *Agencies Issue Revised Model Risk Guidance*, 17 April 2026: https://www.fdic.gov/news/press-releases/2026/agencies-issue-revised-model-risk-guidance
6. CFPB, Regulation B, 12 CFR § 1002.2, current version effective 21 July 2026: https://www.consumerfinance.gov/rules-policy/regulations/1002/2026-07-21/2/
7. CFPB, Regulation B, 12 CFR § 1002.6, current version effective 21 July 2026: https://www.consumerfinance.gov/rules-policy/regulations/1002/2026-07-21/6/
8. CFPB, Regulation B, 12 CFR § 1002.9 and Official Interpretations, current version effective 21 July 2026: https://www.consumerfinance.gov/rules-policy/regulations/1002/2026-07-21/9/ and https://www.consumerfinance.gov/rules-policy/regulations/1002/2026-07-21/interp-9/

## 8. Repository evidence index

- Model card: [`docs/model_card.md`](model_card.md)
- Inventory: [`docs/model_inventory.yaml`](model_inventory.yaml)
- Findings register: [`docs/findings_register.csv`](findings_register.csv)
- Risk register: [`docs/risk_register.csv`](risk_register.csv)
- Model limitations: [`docs/assumptions_and_limitations.md`](assumptions_and_limitations.md)
- Architecture: [`docs/PROJECT_ARCHITECTURE.md`](PROJECT_ARCHITECTURE.md)
- Validation methodology: [`docs/VALIDATION_METHODOLOGY.md`](VALIDATION_METHODOLOGY.md)
- Validation report: [`reports/validation_report.md`](../reports/validation_report.md)
- Validation addendum: [`reports/INDEPENDENT_VALIDATION_ADDENDUM.md`](../reports/INDEPENDENT_VALIDATION_ADDENDUM.md)
- Current artifact refresh: [`reports/current_artifact_validation_refresh.md`](../reports/current_artifact_validation_refresh.md)
- Conceptual challenge: [`reports/conceptual_challenge_integration.md`](../reports/conceptual_challenge_integration.md)
- Monitoring plan: [`docs/monitoring_plan.md`](monitoring_plan.md)
- Calibration handoff: [`docs/CALIBRATION_HANDOFF.md`](CALIBRATION_HANDOFF.md)
- Final-test boundary implementation: [`src/common/test_boundary.py`](../src/common/test_boundary.py) and [`src/validation/gates.py`](../src/validation/gates.py)


## 5. Documentation workstream and separately scoped research

The mapping above assesses the **integrated release baseline** at release/creditguard-integrated SHA 148928a3e38ebf7b5ca73a3399b589fcf6f1effc. The separate public-documentation branch changes reviewer-facing materials only; it does not alter model code, baseline metrics, validation outputs or use decisions.

As of 1 December 2026:
- **PR #63** is the open DVC/Make clean-checkout integration proposal. PR #63 remains open at head `fd14b75893bbeee2464accd37d616a95333d98a8` (latest workflow status checked 1 December 2026). At this exact head, all seven component workflows passed: model training [46688032287](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032287), monitoring simulations [46688032400](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032400), independent validation [46688032279](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032279), sidecar/conceptual challenge [46688032384](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032384), candidate/fairness diagnostics [46688032679](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032679), DQ/missingness [46688032425](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032425) and serving API validation [46688032307](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032307). CreditGuard CI [46688032389](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032389) passed its reproducibility/tests/data-evidence job; the separate clean-checkout data-to-report job remains in progress. End-to-end integration acceptance is not yet established. It remains **under review / not verified**.

The detailed reviewer package is available through the [model-risk review memorandum](../reports/model_risk_review_brief.md), [technical defense](CREDITGUARD_TECHNICAL_DEFENSE.md), [capability map](MODEL_RISK_CAPABILITY_MAP.md), and [lifecycle governance](model_lifecycle_governance.md).

**Model-use disposition remains NOT APPROVED FOR REAL LENDING USE.**
