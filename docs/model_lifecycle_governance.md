# CreditGuard model lifecycle governance

**Policy status:** project governance standard (proposed for this educational repository)  
**Effective snapshot:** 1 December 2026  
**Current disposition:** **NOT APPROVED FOR REAL LENDING USE**

This document defines how a CreditGuard model is registered, assessed, validated, restricted, monitored, changed and retired. It extends, rather than repeats, the technical evidence assessment in the [public guidance mapping](PUBLIC_MODEL_RISK_GUIDANCE_MAPPING.md), [review brief](../reports/model_risk_review_brief.md) and [technical defense](CREDITGUARD_TECHNICAL_DEFENSE.md).

It is an operating framework for the repository. It is not a regulatory compliance attestation, legal opinion, external validation, or evidence that an approval committee or independent reviewer exists.

## 1. Governance principles

1. **Purpose before performance.** Register the intended use, target, population, decision context and prohibited uses before evaluating model results. A model is not fit for a use merely because it has a high ROC-AUC.
2. **Risk-based depth.** Scale challenge and control effort to inherent model risk, exposure, purpose, complexity, data constraints and the consequences of misuse. Reassess materiality when use changes.
3. **Evidence before status.** Every lifecycle transition must cite immutable evidence: source revision, model/data versions, configuration, artifact digests, test outputs, findings and decision record.
4. **Challenge is not approval.** Development, validation, implementation readiness and use approval are distinct activities. A validation opinion informs an authorized decision; it does not itself authorize use.
5. **No silent changes.** Any changed source, definition, transform, model, calibration, threshold, serving behavior or monitoring control must be assessed under [model change control](model_change_control.md).
6. **Restrictions travel with the artifact.** The model card, inventory, serving metadata, monitoring configuration and user-facing documentation must carry the same use restrictions and version.
7. **No evidence by implication.** A successful unit test, component workflow, artifact load, simulated monitor or report generation is not evidence of a full end-to-end run, live monitoring, independent institutional validation or approval.

## 2. Roles and separation of duties

These are **functional roles**, not named appointments. A single-person educational project can document the roles and demonstrate technical separation, but it cannot create organizational independence by assigning different labels to the same person.

| Role | Accountable activity | Minimum evidence / boundary |
|---|---|---|
| Model owner | Accountable for purpose, inventory accuracy, risk acceptance proposals, monitoring, review scheduling and use recommendations | Named owner in a real operating environment; model ID/version, intended use, materiality, current status and unresolved findings |
| Model developer | Data selection, feature design, training, experiments, implementation and technical documentation | Reproducible development record; declares conflicts; cannot approve their own model |
| Data owner / steward | Source authority, data lineage, definitions, rights, quality, representativeness and retention | Source/version, extraction date, schema, quality report, transformation and access evidence |
| Independent validator / challenger | Objective challenge of design, data, implementation, outcomes and limitations | Competence and independence statement, scoped test plan, reproducible evidence, findings and opinion; no development ownership of the version being validated |
| Model-risk approver / use authority | Accepts, rejects or conditions use within delegated authority | Recorded decision, scope, model version, conditions, expiry/review trigger and approver authority |
| Implementation / service owner | Deployment integrity, access, input/output controls, release, rollback and operational resilience | Artifact and configuration hashes, parity/security tests, deployment record, rollback evidence |
| Monitoring owner | Indicator production, data sufficiency, alert triage, investigation and escalation | Baseline, run logs, exclusions, alert case, investigation and closure evidence |
| Compliance / legal / privacy advisers | Review applicable legal, customer, privacy and decision-process requirements | Entity/product/jurisdiction-specific advice; does not replace model validation |
| Records custodian | Durable retention, access control, version history and retirement archive | Repository/record location, hashes, retention and access/disposition log |

A real deployment should identify individuals and delegated authorities in the inventory and decision records. Do not use a developer's self-review as independent validation. Internal audit, where present, evaluates whether governance controls operate effectively; it should not be treated as a substitute for routine development or validation.

## 3. Risk tier and review depth

At proposal, before development begins, the owner records an initial materiality assessment. Consider:

- **Purpose:** exploratory analysis, advisory support, customer-impacting decisions, financial reporting, regulatory or risk measurement.
- **Exposure:** population / volume, balances or decisions affected, and potential loss or customer impact.
- **Inherent model risk:** methodological complexity, assumptions, data quality, stability, opacity, estimation uncertainty and dependence on external sources.
- **Use and substitutability:** human discretion, override controls, availability of a safe fallback, model output's influence on the final decision.
- **Interdependence:** shared data, feature pipelines, vendors, upstream models and common operational dependencies.

The project may use Low / Moderate / High materiality as a triage aid, but each rating needs a written rationale. These labels are not regulatory grades. Reassess whenever purpose, population, exposure or decision influence changes. A model with no live exposure may still need strong controls before its first proposed use.

## 4. Lifecycle stages and mandatory gates

A model may move forward only when the stage's evidence is complete and the accountable decision is recorded. A conditionally approved model remains restricted to the explicitly approved scope. If an exit criterion is not met, the state remains at the current stage or moves to **blocked**, **suspended** or **retired** as appropriate.

| Stage | Required work and evidence | Decision / exit condition |
|---|---|---|
| 0. Proposal and registration | Model ID; sponsor and owner; purpose; target; unit of analysis; population; intended and prohibited uses; data sources; method family; dependencies; materiality rationale; planned controls; initial risks | Register as **proposed / under development**. No output may be used for a business decision. Reject or return if purpose, ownership or data authority is unclear. |
| 1. Development | Approved development plan; source lineage and rights; data dictionary; target and sampling rationale; feature contract; preprocessing; split and leakage controls; training-only fitting; experiment/configuration record; candidate comparisons; limitations; reproducible artifact and hashes | Developer attests to scope and reproducibility; owner accepts the package for assessment. Store a new immutable candidate version. This is not a use approval. |
| 2. Initial assessment | First-line review of conceptual rationale, data suitability, assumptions, implementation, performance, stability, sensitivity, uncertainty, subgroup evidence, privacy/legal dependencies and proposed controls | Decide whether evidence is sufficient for independent validation, needs remediation, or is not viable. Record unresolved limitations and validation questions before validation begins. |
| 3. Independent validation | Scoped validation plan; validator independence/competence statement; conceptual-soundness challenge; data and process verification; independent implementation checks; outcomes analysis; benchmarking / sensitivity; limitations; findings with severity rationale and closure criteria | Validation opinion: satisfactory, satisfactory with conditions, unsatisfactory, or insufficient evidence. The opinion is not approval. Material unresolved issues must be visible to the use authority. |
| 4. Approval and use restriction | Final validation opinion; inventory and model card; open findings / residual risks; proposed use and exclusions; business rationale; calibration/threshold evidence if relevant; legal/compliance assessment; owner recommendation; compensating controls | Authorized decision-maker records **approved**, **approved with restrictions**, **not approved**, or **suspended** for an exact version and use. Conditions, expiry/review trigger, permitted users and prohibited uses are explicit. No approval by silence. |
| 5. Implementation and release readiness | Frozen artifact and manifest; code/config/environment hashes; independent score parity; schema and range handling; access/security testing; failure/fallback tests; approved calibration and policy wiring; deployment/rollback plan; monitoring data contract, baseline and alert owners; operator instructions | Implementation owner demonstrates that deployed behavior matches the approved version and conditions. Release gate confirms no unresolved critical blocker. Deployment readiness is not a substitute for model approval. |
| 6. Use and ongoing monitoring | Per-batch input/integrity checks; distribution and score monitoring; delayed-label outcomes; calibration; subgroup metrics where valid; service metrics; incident/override logs; baseline and threshold provenance; investigation tickets | Continue only within approval conditions. Alerts create an investigation, not an automatic model change. Critical integrity failures trigger fail-closed controls; material deterioration may trigger restrictions or suspension. |
| 7. Periodic review | Confirm purpose, population, exposure, owner, version, current data relevance, performance, calibration, subgroup evidence, drift, findings, overrides, incidents, changes, third-party dependencies, controls and fallback remain appropriate | Reaffirm current status, impose/modify restrictions, require targeted/full revalidation, or recommend redevelopment/retirement. Review decision and next trigger/date are logged in inventory. |
| 8. Modification / redevelopment | Approved change request, impact and materiality classification, versioned implementation, test plan, partial/full revalidation as required, updated risk/finding records, release and rollback evidence | Treat the changed artifact as a new immutable version. It cannot inherit the previous version's approval unless the approving authority expressly accepts the documented non-material change and evidence. |
| 9. Retirement and archival | Retirement rationale; stop-scoring date; downstream inventory; access/route revocation; final operational status; open finding/risk disposition; artifact, config, code and report hashes; retained data/logs subject to policy; replacement mapping; retention and retrieval test | Mark version **retired** and prevent further use. Preserve the record needed to reconstruct what was used, when, why and under which decision. Retirement does not erase unresolved findings or legal retention duties. |

### 4.1 Minimum approval record

An approval record must bind:
- model ID, version, source commit, artifact and manifest digests;
- use case, legal entity / product / population, users and prohibited uses;
- validation report revision, opinion, findings and evidence references;
- calibration version and threshold / policy version, if applicable;
- approval decision, approver identity and delegated authority;
- explicit conditions, compensating controls, monitoring plan and rollback;
- effective date, expiry / next review date or event trigger;
- conditions that automatically suspend or invalidate approval.

Approval does not transfer to another version, population, jurisdiction, product or decision rule by default. A material use extension is a change request.

### 4.2 Lifecycle state vocabulary

Use one controlled state for each model version in the inventory:

- **Proposed:** recorded, not yet developed.
- **In development:** active development; no independent assessment or decision use.
- **Pending assessment:** development package frozen for initial review.
- **Pending validation:** initial assessment complete; independent challenge not complete.
- **Validated with limitations:** validation opinion recorded; no automatic approval.
- **Approved with restrictions / Approved:** exact version and permitted use are recorded by an authorized decision-maker.
- **Blocked / Suspended:** a prerequisite, incident or deterioration prevents some or all use.
- **Retired:** scoring has stopped and the evidence archive is retained.

Do not use “validated” as shorthand for “approved,” “production-ready” or “fit for every use.”

## 5. Monitoring, periodic review and event triggers

Monitoring is a lifecycle control, not a release badge. The model owner owns the monitoring plan; the monitoring operator owns evidence production and triage; the validator challenges methodology and material exceptions; the use authority decides restrictions.

At minimum:
- integrity, schema, range, artifact identity and serving parity are checked at every scoring batch/release;
- feature/population and score distributions are reviewed on a cadence justified by volume and exposure;
- performance, calibration and subgroup outcomes are assessed only when appropriately matured labels and adequate support exist;
- material alerts, customer-impacting incidents, unexplained overrides, data-source changes and use changes trigger out-of-cycle review;
- no-data, low-support, stale-baseline or delayed-label conditions are reported as **not assessable / inconclusive**, never green.

The [monitoring and escalation standard](monitoring_and_escalation_standard.md) specifies indicators, provisional alert bands, response steps and evidence requirements.

### 5.1 Review frequency

Set frequency in the approval record based on materiality, use, data arrival, label delay, model volatility and control reliability. A practical starting design is:
- operational/input integrity: each batch or release;
- distribution and score review: monthly where volume supports stable estimates, otherwise by an appropriately sized batch or quarterly;
- labelled performance/calibration/subgroup review: when labels mature, with a quarterly or semi-annual reporting cycle where enough observations accrue;
- governance status and open findings: at least quarterly for an actively used high-impact model;
- comprehensive periodic review: set a justified interval in the approval decision, shortened by material change, deterioration or incident.

These are **proposed operating defaults**, not supervisory intervals. The revised interagency guidance says timing and scope vary with model purpose, methodology, changes, data limits and practical constraints. OCC Bulletin 2025-26 (6 October 2025) specifically clarifies that community-bank guidance does not require annual model validation. A periodic review may be narrower than full revalidation; do not turn a calendar review into a cosmetic re-sign-off.

## 6. Findings, risks and evidence linkage

The existing registers remain the authoritative issue records:
- `docs/model_inventory.yaml`: model identity, version, artifact, metrics, approval status and lifecycle pointers;
- `docs/findings_register.csv`: validation and control findings, evidence, severity, recommendation, functional owner and status;
- `docs/risk_register.csv`: cause, impact, likelihood, severity, control, residual risk, owner and status;
- `docs/model_card.md`: intended use, data, performance, limitations and public restriction;
- validation reports and workflow artifacts: supporting evidence, not substitutes for a register decision.

Each new finding should carry an ID, evidence link and source revision. A risk should link to the finding(s) that create or evidence it. Closure requires: (a) remediation merged/integrated, (b) test evidence on the integrated revision, (c) independent verification when material, and (d) explicit closure rationale. A code fix alone does not close the residual risk. Accepted risk requires an authorized owner, rationale, compensating controls, review trigger and expiry; it must not be silently converted to “closed.”

The current CSV schemas do not consistently separate severity rationale, impact, due date, closure criteria, closure evidence and review date. Until those columns are formally adopted, record the missing details in the linked issue/review record or a dated evidence note; do not imply that the register already captures them.

## 7. Apply the gates to CreditGuard

### 7.1 Current stage

**Current lifecycle state: restricted educational development / pre-approval.** The three candidate pipelines have been developed, versioned and subjected to a meaningful but bounded train/validation assessment and conceptual challenge. Core validation code, data lineage, calibration security controls, serving components and monitoring interfaces are present. This is not a transition to approved use.

- The inventory records Logistic Regression, Random Forest and XGBoost as fitted development candidates, version 0.1.0. The training artifact is run 46134589735 / artifact 15260620104; clean-process verification run 46135028121 reproduced the 6,000 validation predictions per candidate.
- The registered comparison identifies Random Forest as a **development candidate** under the stated tolerance and simplicity order. It is not a production champion.
- Validation metrics are raw and uncalibrated. No approved calibrator, operating threshold, risk band or real-use decision exists.
- The local/CI monitor compares governed batches and runs deterministic simulations. It has no live data connection, live telemetry or production monitoring obligation currently operating.
- The final-test partition remains unopened. MR-11's current exporter remediation was verified, but historical copies and the independent untouched-test attestation remain unresolved.
- The end-to-end clean-checkout data-to-report run is not established by component checks. PR #63 remains a separate integration dependency as recorded in the review materials.

### 7.2 Open conditions and lifecycle decisions

| Condition / evidence | Lifecycle consequence | Required next evidence |
|---|---|---|
| Historical 2005 Taiwan sample; no suitable timestamp for out-of-time validation (IV-001 / RSK-001) | Population and temporal suitability not established for contemporary or other-market use | A new intended-use case and representative, legally sourced, time-stamped data; temporal and external validation |
| DQ-01: 17 repeated feature groups / 55 rows concentrated in training; metric impact unmeasured (IV-002 / RSK-002) | Retain as an open representativeness limitation | Training-only or group-aware influence analysis with uncertainty; do not invent group allocation quotas |
| Random Forest mean train-minus-held-out-CV AUC gap 0.1422 (IV-006 / RSK-003) | Generalisation concern remains unexplained; no tuning based on this finding | Scoped, pre-approved train/validation diagnostics and documented cause/uncertainty analysis |
| Subgroup support and dependence limitations; MARRIAGE=3 has n=91; current subgroup intervals do not preserve duplicate clusters (IV-004/IV-005; RSK-004/RSK-007) | No fairness or decision-policy conclusion | Approved use-specific policy, adequate support, cluster-aware uncertainty and appropriate legal/compliance review |
| Missing-value behavior not specified and tested (IV-003 / RSK-006) | Missingness stress and implementation readiness blocked | Serving-owned input contract, rejection/default behavior, tests and independent challenge |
| Raw probabilities; no real calibrator or threshold (IV-004 / RSK-005) | No probability, risk-band or decision use; no champion | Owner-controlled calibration handoff, reliability assessment, policy/cost rationale, frozen threshold and independent review |
| Final test authorization criteria remain null / absent approval (RSK-009) | Final-test evaluation stays blocked | Pre-registered criteria, frozen model/calibrator/policy, owner-controlled signed authorization and one-time evaluation protocol |
| MR-11 historical exports exposed aggregate test outcomes and identifiers; new exporter path verified, historical copies unresolved (MR-11 / RSK-010) | Strict untouched-test attestation withheld | Historical-copy inventory/disposition and independent review of regenerated artifact 15316430427 |
| Full clean-checkout workflow not verified (RSK-008; PR #63) | End-to-end reproducibility not established | Green exact-head CI and inspection of one clean-checkout acquisition-to-report run with hashes reconciled |
| Tracking-store replay not demonstrated (MDA-005); production specification unavailable (MDA-006) | Provenance / specification claims remain bounded | Persisted tracking-store replay and authoritative source specification or requirements-to-config mapping |

### 7.3 Current use restriction

**NOT APPROVED FOR REAL LENDING USE.** Permitted activity is limited to educational analysis, model-development demonstrations, validation-method demonstrations and technical review. Prohibited activity includes underwriting, eligibility, approval/decline, limit setting, pricing, collections, customer risk bands or any production decision. The restriction remains in force across all three candidate artifacts, API/serving components and monitoring outputs.

No person has signed an approval in this framework. Functional roles and templates are proposed governance design, not appointments or institutional decisions.

## 8. Required records and working templates

Use the reusable files under [`docs/governance_templates/`](governance_templates/):
- [Model change request](governance_templates/model_change_request.md)
- [Periodic model review](governance_templates/periodic_model_review.md)
- [Monitoring exception and escalation](governance_templates/monitoring_exception_escalation.md)
- [Model validation sign-off](governance_templates/model_validation_signoff.md)
- [Model-use restriction](governance_templates/model_use_restriction.md)
- [Model retirement](governance_templates/model_retirement.md)

Templates are structured working records for evidence and decision capture, not pre-filled approvals. The [template guide](governance_templates/README.md) explains how to link records to the inventory, findings, risks, model card and immutable artifacts.

## 9. Public sources and interpretive boundary

The documents were checked on 1 December 2026. The primary references are:

1. **Federal Reserve SR 26-2 — Revised Guidance on Model Risk Management (17 April 2026).** The letter conveys the revised joint guidance and supersedes SR 11-7 (4 April 2011) and SR 21-8 (9 April 2021). Applicability notes that it is expected to be most relevant to Federal Reserve-regulated banking organizations above $30 billion in assets. [Original letter](https://www.federalreserve.gov/supervisionreg/srletters/SR2602.htm).
2. **Interagency Revised Guidance on Model Risk Management (17 April 2026).** Covers model-risk materiality, development and use, validation and monitoring, governance and controls, inventory, documentation and third-party products. It states that practices should be tailored to size, complexity and model-risk profile and that the guidance is non-prescriptive. [Federal Reserve Regulatory Service version](https://www.federalreserve.gov/frrs/guidance/supervisory-guidance-on-model-risk-management.htm).
3. **OCC Bulletin 2026-13 — Model Risk Management: Revised Guidance (17 April 2026).** Rescinds OCC Bulletin 2011-12 and the listed OCC model-risk issuances, describes the scope of the revised guidance and its community-bank qualification. [Original bulletin](https://www.occ.gov/news-issuances/bulletins/2026/bulletin-2026-13.html).
4. **OCC Bulletin 2025-26 — Model Risk Management: Clarification for Community Banks (6 October 2025).** Explains that validation frequency and nature should be tailored to exposure, business activities and model complexity/use; it says the guidance should not be interpreted to require annual validation for community banks. [Original bulletin](https://www.occ.gov/news-issuances/bulletins/2025/bulletin-2025-26.html).
5. **FDIC — Agencies Issue Revised Model Risk Guidance (17 April 2026).** Confirms the joint agency issuance and FDIC rescissions. [Original release](https://www.fdic.gov/news/press-releases/2026/agencies-issue-revised-model-risk-guidance).

The supervisory guidance is not an enforceable checklist or universal operating manual. Applicability to a real legal entity depends on charter, regulator, activities, size, jurisdiction and use. Project rules in this document are proposals for CreditGuard and should be adapted—not attributed to a regulator or institution.
