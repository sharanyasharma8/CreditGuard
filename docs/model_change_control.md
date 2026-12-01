# CreditGuard model change control

**Policy status:** project change-control standard (proposed)  
**Effective snapshot:** 1 December 2026  
**Model-use disposition:** **NOT APPROVED FOR REAL LENDING USE**

This standard applies to every candidate or model version in the CreditGuard inventory. It covers both changes to the statistical model and changes to the systems and controls that deliver, constrain or monitor its outputs. It complements the [lifecycle governance standard](model_lifecycle_governance.md) and the [monitoring and escalation standard](monitoring_and_escalation_standard.md).

A change request is required before a changed artifact, feature contract, threshold, calibration, serving path or monitoring control is treated as current. No change in this document authorizes lending use, final-test access or calibration.

## 1. Change-control objectives

- Know exactly **what changed, why, when, by whom, and from which version**.
- Predict whether the change can affect data meaning, scores, ranking, uncertainty, decisions, subgroup outcomes, security, resilience or the ability to detect deterioration.
- Classify the change before implementation, then reassess using observed results.
- Use the smallest defensible validation scope, but never reduce scope merely to avoid finding defects.
- Preserve the former artifact, evidence, restrictions and rollback path.
- Treat combined and cumulative changes as a whole; a series of individually small changes may become material.

## 2. Change classes

The class is assigned based on the reasonably foreseeable impact, not the size of the code diff. Apply the **highest** class triggered by any changed component, dependency or combined effect.

| Class | Meaning | Minimum treatment |
|---|---|---|
| **A — Administrative** | Documentation or metadata correction with no effect on data, calculations, model behavior, decisions, controls or runtime | Peer review; confirm no semantic effect; update version history and relevant documents. No model revalidation. |
| **B — Controlled maintenance** | Isolated technical or operational maintenance with evidence that model inputs, scores, ranking, decisions and control behavior are unchanged | Targeted regression, parity, security or operational test as relevant; record evidence and owner acceptance. Partial control verification, not full model revalidation. |
| **C — Material component change** | A bounded change to a model dependency, input contract, monitoring control, calibration/decision component or operational behavior that can alter risk or evidence, while model conceptual design may remain unchanged | Approved change request; targeted independent challenge / partial revalidation of affected components and dependencies; update inventory, model card, findings, risks and operating controls as needed. |
| **D — Fundamental / model-impacting change** | A change to the intended use, target, population, data-generating process, feature meaning, preprocessing, model family, training design or other core assumptions; or a bundle of changes whose combined effect is uncertain | Treat as a new model version or redevelopment. Full revalidation before approval for use, including conceptual soundness, data, implementation, outcomes, uncertainty, subgroup and operational readiness as applicable. Existing approval does not transfer. |

“Full revalidation” means a risk-appropriate end-to-end review of every material model component and its use context; it does not mean blindly rerunning tests that cannot answer the risk question. “Partial revalidation” means independently testing the changed component **and every affected dependency** while explicitly retaining the earlier validated evidence that remains valid. A change may require a new validation opinion even when it does not require full redevelopment.

## 3. Classification method

Before work starts, the requester and model owner complete the [model change request](governance_templates/model_change_request.md).

1. Identify the current model ID/version, source commit, model artifact, manifest, feature contract, calibration, threshold, serving and monitoring versions.
2. Describe the before/after state in operational terms, including data population, field semantics, output, decision and control impact.
3. Identify dependencies and affected users/processes. Include downstream systems and interfaces.
4. Score the change against purpose/use, input semantics, model calculations, output distribution, decision impact, subgroup outcomes, data integrity, security, resilience and monitoring/control effectiveness.
5. Assign a provisional A/B/C/D class and explain why a higher class is not warranted. The owner and validation reviewer may increase the class; unresolved disagreement defaults to the higher class.
6. Define tests and independent challenge **before implementation**. State which existing evidence remains valid and why.
7. Reclassify after implementation if outputs, metrics or failure modes differ from expectations.
8. Approve implementation, validation, deployment and use as separate gates. Emergency containment is not a general waiver.

If there are multiple changes in one release, assess their joint effect. For example, a new data source, feature recoding and hyperparameter search are a D-level change even if each code commit is small. Any change to intended use, customer population, target, decision function or legal entity starts at Class D.

## 4. Change-category matrix

The examples below define the project's default starting class, not automatic approvals. A change may be raised to D where interactions or use impact are not bounded.

### 4.1 Source datasets and labels

- **Material change:** source/provider replacement; new geography, time period or population; refresh that changes population or outcome prevalence; target/label definition, observation window, sampling frame, eligibility or inclusion/exclusion change; material change in missingness, coverage, data rights or lineage.
- **Risk:** population shift, target leakage, selection bias, label error, changed outcome timing, hidden sample-selection effects or invalid generalisation claims.
- **Testing / validation:** source-to-source reconciliation; lineage and data-rights review; schema/value/range/missingness checks; distribution and target-profile comparison; sampling and representativeness assessment; temporal split / out-of-time validation where timestamps support it; duplicate, leakage and target-window tests; sensitivity by key population.
- **Documentation:** source owner/version, extraction and observation windows, refresh date, rights, data dictionary, transformations, exclusions, label semantics, quality report, baseline comparison and limitations.
- **Approval:** data owner, model owner and validation reviewer; compliance/privacy/legal review where source rights or customer data are implicated; delegated use authority for the new model version.
- **Revalidation:** **D / full** for a new source, population, target, label rule or materially changed sample. **C / partial** may be appropriate for a non-semantic provider format migration if a complete record-level reconciliation proves data equivalence.

### 4.2 Feature definitions and feature selection

- **Material change:** add/remove/replace a predictor; change meaning, unit, source field, observation window, category semantics, proxy, lag, aggregation, missing-value meaning or feature eligibility; change protected/sensitive attribute handling or scoring inclusion.
- **Risk:** changed score meaning, leakage, proxy/discrimination risk, instability, feature availability mismatch, changed subpopulation coverage or loss of comparability.
- **Testing / validation:** data dictionary comparison; canonical-order and schema tests; unit/property tests for transformations; leakage/time-window review; missingness and range analysis; feature distribution / correlation / VIF and dependence review; ablation and sensitivity tests; outcome, subgroup and calibration analysis where use is affected.
- **Documentation:** feature lineage, business definition, source field, units, permitted values, timing, transformation, rationale, exclusions, sensitivity results and change log; update model card.
- **Approval:** data owner and model owner; independent validation review for any new/removed/recoded scoring input; compliance/legal review for protected or regulated variables.
- **Revalidation:** **D / full** when feature meaning or scoring inputs change; **C / targeted** for additive telemetry or a reordered field contract if strict parity demonstrates unchanged mapping and scores. A feature-order bug that changes mapping is D.

### 4.3 Preprocessing and data transformations

- **Material change:** imputation/defaults, scaling, clipping/winsorization, encoding, category pooling, outlier handling, duplicate allocation, feature selection, train/test split protocol, transformation fit scope, or preprocessing/library behavior that changes fitted values.
- **Risk:** leakage, altered feature distributions, changed missing-value behavior, unstable scores, changed rank ordering, or training/serving skew.
- **Testing / validation:** fold-local fit audit; train/serve parity; exact feature-order checks; transformation unit/property tests; before/after feature and score comparison; stress missing, malformed, out-of-range and unseen categories; split/group isolation and leakage checks; independent recomputation where feasible.
- **Documentation:** preprocessing graph, fit scope, fitted parameters, category mappings, fallback/rejection behavior, software versions and reproducible examples.
- **Approval:** model owner and data/development owner; independent validator signs off on affected data and implementation tests.
- **Revalidation:** **D / full** for a semantic transform, split strategy or missing-value rule change; **B/C** for a library patch proven to preserve exact behavior, depending on the scope and control impact.

### 4.4 Model algorithms and architecture

- **Material change:** switch model family; change objective/loss, link function, architecture, ensemble structure, feature interaction treatment, regularization form or inference method; replace estimator implementation.
- **Risk:** different inductive bias, overfit behavior, interpretability, calibration, sensitivity, subgroup performance, numerical stability or failure modes.
- **Testing / validation:** full development protocol on approved data; benchmark against prior candidate and simple baseline; conceptual review; hyperparameter selection boundary; outcomes and uncertainty analysis; feature dependence, sensitivity and subgroup analysis; implementation and score-parity tests.
- **Documentation:** algorithm rationale, assumptions, design alternatives, parameters, library versions, limitations, training and inference implementation, new artifact manifest and evidence.
- **Approval:** model owner and development owner submit; independent validator performs full review; delegated use authority makes a new version-specific decision.
- **Revalidation:** **D / full**. A change to an inference library/engine that preserves the same fitted model may be B/C only if prediction parity and runtime controls are demonstrated.

### 4.5 Hyperparameters and model configuration

- **Material change:** change tree depth, number of estimators, regularization, learning rate, class weighting, sampling, stopping criteria, loss, calibration-related settings, candidate-selection tolerance, search space or any value that can materially affect fitted parameters or outputs.
- **Risk:** altered complexity, variance, ranking, calibration, overfit, subgroup errors or model-selection bias; tuning on validation/test outcomes can contaminate evidence.
- **Testing / validation:** record search space and selection protocol before run; train-only/group-aware CV; nested or otherwise controlled model selection as appropriate; fixed validation assessment; uncertainty and subgroup review; hyperparameter sensitivity; verify no final-test access.
- **Documentation:** exact config diff, random seeds, search results, fold-level evidence, selected parameter rationale, source revision and artifact hashes.
- **Approval:** model owner approves experiment scope before run; independent validation reviews the selection boundary and new evidence before a use decision.
- **Revalidation:** **D / full** for any retrained candidate whose parameters or output change. A documentation-only parameter explanation is A. A seed-only rerun that creates a new fitted artifact is not a metadata-only change; at least C and normally D if model outputs materially differ.

### 4.6 Training procedures and sample construction

- **Material change:** new split, resampling, weights, folds, seed, sampling, target construction, feature selection, CV objective, optimization, data augmentation, training cutoff, leakage controls, refit protocol or automated retraining.
- **Risk:** altered effective population, leakage, selection bias, instability, changed uncertainty and irreproducible or incomparable model artifacts.
- **Testing / validation:** training-data lineage and split audit; duplicate/group boundary and leakage tests; fold construction review; rerun reproducibility; compare candidate distributions and metrics; sensitivity to seed / sampling; validate stopping and refit boundaries; confirm reserved-test isolation.
- **Documentation:** pipeline graph, split manifest, data and fold hashes, training configuration, seeds, experiment logs, code/environment versions, artifact and report digests.
- **Approval:** model owner authorizes training design; independent validation reviews controls and results; delegated authority approves new version/use.
- **Revalidation:** **D / full** where target, sample, weighting, split or training method changes; **C / targeted** for a verified execution-only repair with identical data/config and prediction parity. Never use the reserved test to tune.

### 4.7 Calibration methodology

- **Material change:** introduce, remove, refit or replace a calibration mapping; change fitting data/window, cross-fitting, calibration model, regularization, calibration frequency or calibration acceptance criteria.
- **Risk:** probabilities may become systematically optimistic/pessimistic; downstream risk bands, expected loss, cut-offs and subgroup decisions may change.
- **Testing / validation:** fit only on the authorized calibration/training process; out-of-sample or cross-fit reliability evaluation; Brier/log loss, calibration intercept/slope and reliability plots; uncertainty and segment-level calibration; compare before/after scores; assess policy consequences and serving serialization.
- **Documentation:** calibrator type/version, fitted data/window, provenance, calibration inputs/outputs, fit/holdout separation, diagnostics, limitations, owner handoff and hashes.
- **Approval:** calibration owner and model owner; independent validation opinion; delegated use authority approves any probability/decision use. Key provisioning and signed handoff remain owner-controlled.
- **Revalidation:** **D / full decision-use validation** for a new calibration method or fitted calibrator; targeted calibration revalidation may be sufficient for a narrowly scoped refit under an already approved, stable process, but only if the approved policy explicitly allows it. CreditGuard currently has no real calibrator and no authorized real-data calibration.

### 4.8 Operating thresholds and decision policy

- **Material change:** set or change a score cutoff, risk band, acceptance rule, override rule, abstention zone, referral path, decision costs or treatment of borderline cases.
- **Risk:** same scores can drive different approvals, declines, losses, customer outcomes, subgroup disparities and adverse-action obligations. A threshold is a policy component, not merely a model hyperparameter.
- **Testing / validation:** document policy objective and authorized business costs; derive threshold on approved non-test data; quantify confusion matrix, expected cost and uncertainty; test sensitivity around the cutoff; compare subgroup selection, TPR/FPR, calibration and reason-code behavior at the actual policy; assess operational and legal requirements; lock and hash the policy.
- **Documentation:** threshold owner/rationale, decision table, loss/cost assumptions, alternatives, group metrics, override controls, customer-impact assessment, effective date and rollback.
- **Approval:** authorized business/policy owner, model owner, independent validation, and compliance/legal where relevant. Validation does not choose the business threshold.
- **Revalidation:** **C / partial model-policy validation** when the model is unchanged but the policy changes; **D / full** if threshold changes are bundled with a changed model, target, population, calibration or intended use. CreditGuard has no approved operating threshold or decision policy.

### 4.9 Serving infrastructure, API and deployment

- **Material change:** replace runtime/framework/serialization; change feature mapping, validation, coercion, missing-value behavior, precision, ordering, concurrency, timeout, fallback, routing, cache, authorization, logging or artifact loading.
- **Risk:** implementation divergence, silent score changes, incorrect model version, insecure access, data leakage, stale scoring, outage or failure to enforce a restriction.
- **Testing / validation:** schema contract and negative tests; clean-process artifact load; golden-record prediction parity; repeated/reordered requests; numeric precision bounds; missing/extra/out-of-range values; security/privacy checks; fail-closed and fallback tests; latency/error/load tests; rollback drill; deployed model/config hash verification.
- **Documentation:** architecture and API contract, version mapping, configuration, dependencies, threat/privacy assessment, deploy/rollback steps, test evidence and operational owner.
- **Approval:** implementation owner and model owner; security/privacy/operations sign-off as relevant; independent validation challenges any changed scoring semantics or policy wiring; use authority confirms continued conformity with approved conditions.
- **Revalidation:** **B** for a pure infrastructure change with demonstrated score and policy parity; **C** if resilience, security, input handling or control behavior changes; **D** if features, scores, calibration or decisions change or parity cannot be established.

### 4.10 Monitoring methodology, baselines and alert rules

- **Material change:** change metric definition, sample eligibility, segmentation, baseline window, binning, reference population, label-maturity rule, sample sufficiency, alert threshold, severity mapping, escalation route or alert suppression.
- **Risk:** blind spots, false alarms, missed deterioration, non-comparable time series, biased subgroup analysis or unintended automated model action.
- **Testing / validation:** reproduce metrics on fixtures with known results; test missing/low support, delayed labels, outliers and new categories; assess sensitivity and false-alert burden on historical/simulated data; confirm no-data is inconclusive; verify alert route and audit log; compare old/new classifications side by side.
- **Documentation:** metric specification/formula, baseline source and date, sample windows, exclusions, threshold source/rationale, limitations, test evidence, version and escalation playbook.
- **Approval:** monitoring owner and model owner; independent validation challenges material statistical methodology or thresholds; delegated use authority approves any use restriction or policy action. No monitoring alert may trigger automatic retraining or threshold changes.
- **Revalidation:** **C / partial control validation** for a metric, baseline or threshold change; **D / full monitoring redesign review** if the new methodology is the primary control for a high-impact use or changes model inputs/decisions. Monitoring-only change is not automatically a model retrain.

## 5. Revalidation scope guide

| Change class / impact | Minimum independent work | Previous evidence that may remain valid |
|---|---|---|
| A — Administrative | Verify statement is truly non-semantic; documentation/reference check | All model evidence, if no underlying fact changed |
| B — Controlled maintenance | Targeted regression, parity, security or deployment verification; inspect exact changed dependency | Conceptual and outcome evidence if inputs, artifact, use and outputs remain identical |
| C — Material component | Independent review of affected component plus upstream/downstream interfaces, outcomes and relevant subgroups; update validation opinion | Unaffected evidence may be carried forward only with an explicit validity rationale |
| D — Fundamental | Full revalidation of purpose/use, data, conceptual design, implementation, outcomes, uncertainty, subgroup, calibration/policy and implementation readiness as applicable | Prior version evidence remains historical comparator only; it does not approve the new version |

A validation reviewer must state the revalidation scope, what was not repeated, why carried-forward evidence remains relevant, and residual uncertainty. “No change in AUC” alone is not evidence of parity or safety.

## 6. Required approvals and version release

For every Class B-D change:
1. **Before implementation:** owner accepts the change request and its class/test plan. Class C/D plans require validation input before implementation when practical.
2. **After implementation:** developer supplies diff, tests, hashes and actual-vs-expected comparison; no test result is inferred from a workflow name.
3. **Validation:** independent reviewer records partial/full scope and findings. Developer cannot self-approve.
4. **Release:** implementation owner verifies exact artifact/config/monitoring versions and rollback. Model owner confirms restrictions are carried forward.
5. **Use decision:** delegated approver decides whether the new version may be used, for what purpose and under what conditions. The prior version's decision is not silently inherited.

Every version record should include: model ID, semantic version, parent version, source commit, data/split/config hashes, artifact digest, dependency/runtime versions, feature contract, calibration and threshold versions, validation report, findings and risks, approval decision, effective date, and rollback reference.

## 7. Emergency change and rollback

An emergency patch may be applied only to contain an active integrity, security, resilience or customer-harm risk. It must:
- fail closed or revert to a documented safe state when possible;
- have a defined scope, reason, owner, expiry and compensating controls;
- not introduce a new feature, model, calibration or decision policy under the label of maintenance;
- preserve pre/post hashes and test logs;
- receive retrospective independent review and the required partial/full revalidation before normal use resumes.

If equivalence cannot be demonstrated, classify the patch as at least C and keep use restricted. Emergency remediation does not waive a legal requirement or create an automatic approval.

## 8. CreditGuard change-control examples

| Proposed change | Initial class | Reason / next step |
|---|---|---|
| Correct a misspelling in a documentation paragraph, with no fact changed | A | Review and update history only |
| Upgrade a monitoring report library while preserving calculations and outputs | B | Golden fixture and report parity, dependency/security review |
| Add PSI for a newly monitored non-scoring diagnostic field | C | Test metric and missing/unseen-category behavior, document baseline; independent monitoring-control review |
| Change PSI bins, alert bands or outcome sample rules | C | Revalidate monitoring classifications and alert burden; thresholds remain provisional until evidence-based review |
| Define a serving missing-value default/imputation rule | D | Changes input semantics and score behavior; serving owner contract, stress and full affected model/validation review required |
| Replace the UCI source with a new lender dataset | D | Different population/rights/label/data-generating process; new development and full validation |
| Change PAY_1 encoding or add AGE-derived features | D | Changes scoring inputs and potentially legal/fairness interpretation; full validation and compliance review |
| Change Random Forest depth or retrain with new seeds | D | New fitted artifact and model behavior; training-only search, fresh independent validation and new approval |
| Fit a real calibration map | D | New probability semantics; gated handoff and calibration/decision-use validation required |
| Introduce a 0.5 or any other operating cutoff | C at minimum | Decision policy impact; cannot be inferred from a probability model; requires policy rationale and subgroup/legal assessment |
| Move the same verified artifact to a different API runtime with unchanged scores | B/C | Parity, input contract, security and failure testing; elevate if behavior differs |
| Add auto-retraining after a PSI alert | D | Changes training and model governance behavior; prohibited without a separately approved lifecycle design |

## 9. CreditGuard-specific controls and current restrictions

- The model inventory lists three fitted candidates (Logistic Regression, Random Forest and XGBoost), version 0.1.0. The controlled training archive is SHA-256 `8c55a6120edb20ba06135f20638a72c38d00097556d7d33601daa3e2d4074449`.
- Random Forest is identified only as a development candidate by the current selection logic. It is not an approved production champion.
- No actual calibration, threshold, risk band, real-lending approval or final-test metric exists. The trusted calibration key store is empty and the real handoff unsigned.
- The current monitoring thresholds are explicitly provisional. Changing them is a monitoring-control change; do not treat the configured values as empirically calibrated limits.
- MR-11, DQ-01, IV-001–IV-006 and RSK-001–RSK-010 remain subject to the linked findings/risk register statuses. A change does not close them unless closure evidence is separately recorded.
- The reserved test partition remains gated. No change request may use test outcomes to tune, compare or select a candidate. The final-test gate must be satisfied separately before a one-time authorized evaluation.

**Current disposition remains NOT APPROVED FOR REAL LENDING USE.** This document creates no approval, signature or authority to change it.

## 10. Authoritative references

- Federal Reserve, **SR 26-2 — Revised Guidance on Model Risk Management**, 17 April 2026: https://www.federalreserve.gov/supervisionreg/srletters/SR2602.htm
- Federal Reserve / OCC / FDIC, **Interagency Revised Guidance on Model Risk Management**, 17 April 2026, especially Sections III–VI on risk, development/use, validation/monitoring, governance/controls: https://www.federalreserve.gov/frrs/guidance/supervisory-guidance-on-model-risk-management.htm
- OCC, **Bulletin 2026-13 — Model Risk Management: Revised Guidance**, 17 April 2026: https://www.occ.gov/news-issuances/bulletins/2026/bulletin-2026-13.html
- OCC, **Bulletin 2025-26 — Model Risk Management: Clarification for Community Banks**, 6 October 2025: https://www.occ.gov/news-issuances/bulletins/2025/bulletin-2025-26.html

The cited supervisory material describes risk-based sound principles and scope. The classes, examples, approvals, validation triggers and emergency controls above are proposed CreditGuard project policy, not universal regulatory requirements.
