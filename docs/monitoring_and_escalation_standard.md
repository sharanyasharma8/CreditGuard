# CreditGuard monitoring and escalation standard

**Policy status:** proposed operational standard for this repository  
**Effective snapshot:** 1 December 2026  
**Model-use disposition:** **NOT APPROVED FOR REAL LENDING USE**

This standard defines what a monitoring result means, what must be recorded, who investigates, and when restrictions should be considered. It complements the [lifecycle governance standard](model_lifecycle_governance.md), [change-control standard](model_change_control.md), current [monitoring plan](monitoring_plan.md), and [governed batch input contract](monitoring_input_contract.md).

The current implementation is a local/CI batch-monitoring prototype using deterministic simulated scenarios. It is not a live monitoring system. The rules below describe the target operating process for a future, separately approved use; they do not authorize production scoring.

## 1. Monitoring objectives and operating principles

Monitoring should detect whether:
- scored inputs remain complete, valid, timely and consistent with the approved feature contract;
- the current population and feature distributions remain comparable with a governed reference population;
- model outputs remain stable and consistent with expected score behavior;
- outcomes, once mature, remain consistent with validated discrimination and calibration;
- material subgroup deterioration or changed decision outcomes are not hidden by aggregate performance;
- serving, security, availability, version and logging controls continue to operate;
- assumptions and restrictions recorded at approval remain true.

**Alert is a request to investigate, not a verdict.** A statistical alert alone does not prove model failure, unfairness, a legal violation, or a need to retrain. A green distribution metric does not establish performance, calibration or suitability.

**No evidence is not a pass.** If labels have not matured, sample support is inadequate, a baseline is stale, an indicator is not applicable or data are unavailable, record **not assessable / inconclusive** and the reason.

**Do not automate model changes.** Alerts must not trigger automatic retraining, feature changes, calibration, threshold changes, approval, rejection or customer decisions. Only an authorized decision-maker may impose or remove a model-use restriction.

## 2. Responsibilities and data flow

| Role | Monitoring responsibility |
|---|---|
| Model owner | Owns the approved monitoring plan, indicator applicability, risk interpretation, use recommendation and periodic review |
| Data / batch owner | Supplies complete governed input batches, row counts, label maturity, feature definitions and source lineage |
| Monitoring operator | Runs checks, preserves reports/logs/hashes, records alerts and notifies owners; does not change the model or policy |
| Model developer / implementation owner | Investigates data, feature, code, model artifact, serving, performance and reproducibility causes; preserves before/after evidence |
| Independent validation reviewer | Challenges material statistical indicators, root-cause analysis, threshold changes and proposed remediation; verifies closure when warranted |
| Use authority | Decides whether use continues, is restricted, suspended or reinstated; records the specific scope and conditions |
| Compliance / legal / privacy | Advises where customer outcomes, protected attributes, data processing or a regulated decision are implicated |

For any real use, assign named individuals and backup contacts in the approval record. A single operator may execute a technical monitor, but should not independently close a material alert or approve continued use after a serious incident.

### 2.1 Batch and baseline controls

Every reference/current batch pair must be traceable to:
- model ID and immutable model version;
- artifact, manifest, serving configuration and feature-contract hashes;
- reference and current observation windows, extraction times and row counts;
- exact feature names/order, units, ranges, category domains and source versions;
- the batch-generation job, code revision and input digest;
- scoring timestamps, label-availability timestamps and label definition where applicable;
- exclusion counts and reasons (missing, non-finite, out-of-range, unmatured, duplicate, unknown category);
- baseline approval, effective date, population scope and known limitations.

The reference baseline must be appropriate to the approved use and held stable while comparisons are made. Replacing or rolling a baseline can conceal drift and is a Class C change under [model change control](model_change_control.md). A new population or use context may require Class D redevelopment/revalidation. Do not refit reference quantile bins on the current batch and call the result comparable.

## 3. Monitoring indicators

The following indicator catalogue is a minimum design. Use only the metrics that match the model, data and approved decision context. Store numerator, denominator, window, support, point estimate, uncertainty interval where suitable, baseline, exclusions, status, threshold provenance and trend—not just a color.

### 3.1 Input data quality and integrity

| Indicator | Definition / evidence | Interpretation and response |
|---|---|---|
| Schema / feature contract | Required fields, names, order, types, units, allowed values and model version match the approved contract | Any unexpected scoring field, missing required field, wrong order/semantics, unknown model or hash mismatch is a hard control failure: stop or reject the batch, preserve evidence and escalate |
| Missing / non-finite share | Missing, NaN, infinite and otherwise invalid values by feature and row; include denominator and exclusions | Rising rates can change score coverage and population. Separate missing from out-of-range and distinguish input rejection from successful imputation; no imputation behavior may be assumed |
| Range / category validity | Out-of-domain values, unknown categories and invalid encodings by feature | Unseen categories and out-of-range values may indicate source/schema drift or a broken transform; fail closed where behavior is not explicitly approved |
| Freshness / timeliness | Batch age, event-to-score delay, delayed labels and stale reference windows | Stale or incorrectly aligned data make other metrics unreliable; mark downstream outcome metrics inconclusive |
| Duplicate / key integrity | Duplicate row IDs, duplicate batch records, join cardinality and key/membership checks | Unexpected duplicates, missing joins or label misalignment can bias metrics; quarantine batch until reconciled |
| Data coverage | Population counts, channel/source proportions, missing source coverage and eligible population counts | Detects silent exclusions or sample-frame changes not visible in per-feature PSI |

Track each feature separately; a small aggregate defect rate can hide a critical failure in one feature.

### 3.2 Population and feature drift

Recommended diagnostics:
- **PSI** on continuous features and model score, using bins fixed from the reference window and a documented smoothing rule.
- **Kolmogorov–Smirnov (KS)** effect size for continuous distributions, with p-value reported descriptively and not treated as a stand-alone safety threshold.
- **Jensen–Shannon divergence (JSD)** for suitable categorical/ordinal variables, with consistent category domains and explicit unseen-category handling.
- Reference/current counts, missingness and quantiles (e.g. median, tail percentiles) alongside each statistic.

A drift statistic signals a change in the observed distribution. It does not explain the cause, establish harm, or establish whether the model remains accurate. Investigate feature semantics, source process, population mix, data collection, policy and seasonality. If a drifted feature is central to model behavior, prioritize it even when aggregate score drift is modest.

### 3.3 Prediction distribution and score stability

Monitor:
- score/PD histogram and fixed quantiles;
- mean, median, tail shares and zero/one/extreme-score rates;
- PSI for score distribution and relative change in mean score;
- scoring volume, approval/decline/referral share only where an approved policy actually emits those decisions;
- score repeatability for frozen test records after a code/runtime change;
- change in ranking, score dispersion and segment-level score distributions.

An abrupt change can result from population mix, feature pipeline, model version, preprocessing, numerical precision or serving defaults. Do not interpret a mean-score change as a default-rate change unless mature labels support that conclusion.

### 3.4 Discrimination and ranking performance

When outcomes have matured under the approved observation/label window, compute:
- ROC-AUC and PR-AUC, with sample counts and uncertainty;
- change from the approved baseline (absolute point change, not just relative percentage);
- confusion matrix and ranking/lift diagnostics only at an approved threshold, if one exists;
- performance by time cohort, product/channel and material population segments where valid.

Report prevalence alongside PR-AUC; PR-AUC depends on event prevalence. Use consistent label windows and exclude or separately report censored/unmatured rows. AUC can stay stable while calibration or error costs deteriorate; do not monitor discrimination alone.

### 3.5 Calibration and probability reliability

Where the model is approved to emit probabilities and outcomes are mature, monitor:
- Brier score and log loss;
- calibration intercept and slope, with convergence and support diagnostics;
- reliability plot / observed event rate by pre-defined score bands;
- observed event prevalence minus mean predicted probability (or the signed gap convention defined in the metric specification);
- segment-level calibration and uncertainty.

A single slope is not sufficient. Inspect intercept, non-linearity, tails, sample support and changes by time/segment. Calibration deterioration may justify a use restriction even when ranking performance is stable. Do not recalibrate automatically on the monitoring window; a calibration change is subject to the change-control standard.

### 3.6 Subgroup and decision-outcome monitoring

For an approved use, identify legally and operationally relevant groups and intersections before monitoring. Depending on the decision, monitor:
- group counts, label prevalence and feature support;
- selection / approval / referral rates, with the exact decision rule and denominator;
- TPR, FPR, false-negative and false-positive rates at the **actual approved threshold and decision policy**;
- calibration and score distribution by group;
- differences and ratios with uncertainty and sample-size warnings;
- missingness, rejection, overrides and manual-review rates by group.

Never substitute an assumed 0.5 cutoff or synthetic decision for a recorded policy decision. Do not collapse small groups into a single “other” category without a documented rationale. Distinguish descriptive disparity from a legal or fairness conclusion. Consider clustered observations and repeated accounts when choosing resampling units. If support is inadequate, say so; do not silently omit a subgroup or treat an unstable point estimate as decisive.

CreditGuard currently has no approved threshold or decision policy; subgroup diagnostics therefore remain exploratory. The current MARRIAGE category 3 group has only 91 observations, and current subgroup bootstrap intervals do not preserve duplicate clusters. These results do not support fairness certification.

### 3.7 Model stability and conceptual assumptions

Where meaningful, track:
- coefficient/parameter or feature-importance changes across authorized versions;
- model output parity on a frozen golden dataset;
- sensitivity of scores/ranks to plausible input perturbations;
- stability of major feature-group contributions;
- challenger/benchmark gaps;
- recurring outlier, override and manual review patterns;
- change in the model's operating environment or assumptions.

Feature importance or permutation changes are descriptive, not causal. A new fit is a model change, not routine monitoring. Never refit or tune using an outcome-monitoring alert without an approved change request and data-use boundary.

### 3.8 Operational, security and control monitoring

Monitor:
- API error rate, timeout and availability;
- p50/p95/p99 latency and queue/backlog delay;
- scoring volume and failure/rejection rate;
- loaded model/artifact/manifest hash and version;
- dependency/runtime changes and deployment drift;
- access-control, authorization, secrets and audit-log failures;
- stale baseline/configuration, missing monitor run and report delivery failures;
- fallback invocation, manual override and incident events.

A wrong artifact, unauthorized policy, failed restriction enforcement, loss of input/output traceability or security breach is a control incident even if statistical metrics look normal.

## 4. Threshold governance: evidence before color

### 4.1 Threshold categories

Maintain three distinct categories in every monitoring report:

1. **Empirically supported limits:** estimated from relevant historical or validation data and justified with sample size, uncertainty, expected natural variability, impact and false-alarm analysis. They must be reviewed and approved for the stated use. They are context-specific—not universal.
2. **Provisional / illustrative limits:** configuration values selected for prototype demonstration or initial triage without sufficient production or representative validation evidence. They are not approval criteria.
3. **Hard integrity controls:** objective conditions such as schema mismatch, invalid model hash, unauthorized version, corrupted input, failed signature or broken restriction. These can justify immediate fail-closed handling without statistical calibration.

A threshold can only move from provisional to empirically supported after the owner records the baseline, data window, metrics, method, uncertainty, support, sensitivity and false-positive/false-negative trade-off, and an independent reviewer challenges it. A chosen PSI/KS/JSD value is not made empirical merely because it is widely quoted.

### 4.2 Current CreditGuard configuration

Every configured alert below is **provisional** in the current repository. None is an empirically established production control limit.

| Indicator in current config | Amber convention | Red convention | Important boundary |
|---|---:|---:|---|
| Feature / score PSI | ≥ 0.10 | ≥ 0.25 | Reference-fitted quantile bins; prototype only |
| Missing / non-finite / out-of-range input share | > 1% | > 5% | Current combined defect-share convention; per-feature breakdown still matters |
| Relative change in mean predicted default probability | > 15% | > 30% | Score-distribution screen, not realized default rate |
| Labelled ROC-AUC drop | > 0.02 | > 0.04 | Only when mature labels are available |
| Calibration slope | Outside [0.85, 1.15] | Outside [0.70, 1.30] | Range test; red takes precedence |
| Labelled prevalence minus mean-score absolute gap | > 3 percentage points | > 8 percentage points | Illustrative prior-shift / calibration screen |
| Increase in subgroup TPR gap | > 3 percentage points | > 6 percentage points | Requires approved group fields and actual recorded serving decisions |
| API error rate | > 1% | > 5% | Requires separately supplied and validated operational aggregates |
| API p95 latency | > 300 ms | > 1,000 ms | Requires separately supplied and validated operational aggregates |

The monitor uses configurable reference/current finite-sample floors of 100 for PSI, KS and JSD applicability. These are **computation-support safeguards**, not evidence that 100 observations are enough to assess a model, subgroup or decision. KS and JSD currently have no configured alert threshold. The p-value from KS is descriptive and is not a safety decision.

These prototype conventions are recorded in `config/monitoring_thresholds.yaml` and `docs/monitoring_plan.md`. They must not be presented as calibrated for the 2005 Taiwan source, an applicant population or any production environment. The current monitor reports advisory alert colors and does not automatically fail a CI run, reject a model, alter policy or retrain.

### 4.3 How to set future empirical limits

For each proposed alert:
1. Define the metric precisely, including units, sign, denominator, binning, label window and exclusions.
2. Select a representative, approved baseline and sufficient observation history. Document seasonality and population mix.
3. Estimate normal variation using appropriate sampling/uncertainty methods; distinguish statistical significance from business materiality.
4. Assess both false alarms and missed deterioration using historical back-testing, simulation or controlled scenarios. Record limitations if only synthetic evidence exists.
5. Set amber/red action bands linked to concrete human response. Decide whether a breach should trigger investigation, use limitation or only additional reporting.
6. Obtain owner approval and independent challenge; record effective date and next review.
7. Reassess after population, feature, label, model, policy, monitoring method or business exposure changes.

Do not choose limits by looking at one validation point estimate, copying a common PSI threshold, or tuning an alert to make a dashboard green.

## 5. Monitoring cadence and report content

The monitoring plan sets cadence according to model materiality, volume, label delay and operational exposure. The following are practical starting points, not regulatory minima:

| Activity | Proposed cadence | If the data are insufficient |
|---|---|---|
| Input integrity and artifact/version checks | Every scoring batch and deployment | Block/quarantine invalid batch or release |
| Data quality, coverage and drift | Per sufficiently sized batch; consolidated monthly where traffic permits | Carry forward “inconclusive”; do not pool incompatible populations |
| Score distribution and operational metrics | Per batch / daily for high-volume services; monthly for low-volume | State the observation window and counts; investigate missing telemetry |
| Discrimination, calibration and subgroup outcomes | After label maturity; review quarterly or semi-annually where adequate support accrues | Report label maturity/support and do not claim green |
| Findings, incidents, overrides and restrictions | Monthly operational tracking; quarterly governance review for an actively used material model | Escalate overdue/high-impact cases |
| Full periodic model review | Interval justified and recorded at approval; bring forward on material change or incident | Do not let the calendar review substitute for event-driven action |

A monitoring report should show: model/version and hashes; baseline/current period; rows and effective support; missing/unseen/invalid counts; labels matured and not matured; each indicator with definition, point value and uncertainty; threshold provenance; subgroup support; trend; alert IDs; exclusions; incidents; current restrictions; owner actions and deadlines; and the reviewer/decision record. Preserve machine-readable outputs and a human-readable summary.

## 6. Alert severity and escalation

Alert status should reflect both metric evidence and impact. The operating owner may escalate above the metric's color when several weak signals align, the model is highly exposed, a vulnerable segment is affected or an integrity control is compromised.

### 6.1 Severity levels and response targets

These response targets are **proposed CreditGuard operating SLAs**, not supervisory deadlines.

| Level | Example trigger | Immediate response | Investigation / decision |
|---|---|---|---|
| **S0 — Critical control failure** | Wrong model/hash/version; schema or feature mapping mismatch; corrupted or unauthorized inputs; restriction bypass; test-boundary violation; security breach; material output/parity failure | Stop/quarantine affected batch or route; fail closed or rollback to an approved safe state; notify model owner and use authority immediately | Preserve logs/hashes; identify affected period/population; determine customer/data impact; no restart until owner and independent reviewer verify remediation and the authorized decision-maker records reinstatement |
| **S1 — Material deterioration / red** | Provisional red metric; confirmed performance or calibration decline; severe subgroup outcome issue; repeated operational failure; unexplained override spike | Acknowledge within 1 business day; notify model owner, monitoring owner and use authority; increase monitoring / apply pre-authorized limits | Triage and initial impact assessment within 2 business days; root-cause plan and use recommendation within 5 business days where evidence permits. Restrict or suspend if deterioration is credible, unexplained, sustained or affects a material group |
| **S2 — Warning / amber** | Provisional amber metric, new drift pattern, weakening support or moderate service deterioration | Acknowledge within 5 business days; create an alert case and owner | Investigate within 10 business days or record why more time/data are needed. Continue only within existing restrictions and increase scrutiny where warranted |
| **S3 — Informational / inconclusive** | Emerging trend, sample below floor, delayed labels, monitor not run, metric not applicable or threshold absent | Record the condition, support and reason; no green/pass claim | Obtain data or document limitation; escalate to S2/S1 if it persists, hides a material risk or affects a decision |

Time targets start when the alert is available to the designated monitoring owner. If an owner or approver is unavailable, use the documented backup path; do not treat silence as acceptance.

### 6.2 Investigation workflow

1. **Log:** create an alert ID and capture alert time, model/version, run ID, baseline/current windows, indicator, value, threshold provenance, severity and detection source.
2. **Triage:** check integrity and monitor correctness first. Confirm sample size, label maturity, exclusions, model/config hashes, schema, timestamps, source and reference baseline.
3. **Reproduce:** rerun the same metric on the same inputs and code revision. Keep original and rerun artifacts; do not overwrite the alert.
4. **Localize:** decompose by feature, channel, time cohort and permitted subgroup; inspect source changes, missingness, unseen categories, policy/serving changes and model-version changes.
5. **Assess impact:** distinguish population shift from data defect, performance deterioration, calibration error, subgroup/decision impact, operational failure and measurement error. State what remains unknown.
6. **Recommend:** continue with enhanced monitoring, restrict scope/volume, disable a component, rollback, suspend or retire. State the rationale and alternative controls.
7. **Decide:** the authorized use decision-maker records the action, affected version/population, effective time, owner, conditions, expiry/review date and communication.
8. **Remediate and verify:** use a change request for model, calibration, threshold, serving or monitoring changes. Independent reviewer verifies material remediation. Keep alert open until closure criteria are met.
9. **Close:** document root cause, impact, actions, residual risk, closure evidence, approver and any risk/finding register updates. Do not close only because the metric moved back inside a band.

### 6.3 Evidence required in an alert case

- original monitoring output and raw input/reference file digests;
- exact model, manifest, code, dependency, feature, calibration, threshold and monitor versions;
- reference/current windows, population counts, labels matured, exclusions and support by subgroup;
- metric definition, calculation, comparison baseline and threshold status (empirical / provisional / hard control);
- trend and feature/segment decomposition;
- reproduction result and diagnostic logs;
- source / pipeline / serving / policy change history;
- customer or decision impact assessment, if a real use exists;
- investigation findings, unknowns, severity rationale, immediate controls and residual risk;
- model owner recommendation, independent review where material, authorized decision and communication;
- linked finding/risk IDs, change request, remediation PR/commit and closure test evidence.

Use the [monitoring exception and escalation template](governance_templates/monitoring_exception_escalation.md).

## 7. When use should be restricted

A restriction is not a punishment for an alert; it is a control matched to the credible risk. Use restrictions should be considered or applied when:
- data lineage, feature mapping, model identity or artifact integrity is uncertain;
- a required input is missing or invalid and its behavior is not approved;
- a critical control or security boundary fails;
- a validated performance/calibration limit is persistently or materially breached;
- material subgroup harm or decision disparity is identified or cannot be assessed under a high-impact use;
- actual model behavior materially differs from approved evidence;
- the use, population, product, jurisdiction or threshold has changed without approval;
- required monitoring cannot run or its baseline/labels are unreliable for a material period;
- a significant finding is overdue and its residual risk exceeds the approved tolerance;
- the intended use depends on an unapproved calibrator, operating threshold or model version.

Possible actions, from narrow to broad:
1. quarantine one invalid batch;
2. stop scoring for affected data/source/segment;
3. restrict volume, product, population or user group where this is lawful and operationally defensible;
4. disable the changed feature, policy or model route only if a validated fallback exists;
5. rollback to a previously approved version, never merely the previous artifact;
6. suspend all use until remediation and approval;
7. retire the model if remediation is not viable.

A model must not be moved into use just because the alert clears. Reinstatement requires a documented root cause, corrected evidence, necessary partial/full revalidation, confirmation that approval conditions are met and a new recorded decision. The [model-use restriction template](governance_templates/model_use_restriction.md) captures scope and expiry.

## 8. CreditGuard current monitoring position

The repository currently demonstrates:
- an independent local/CI monitor accepting governed reference/current CSV or Parquet batches;
- 21 ordered model features, emitted probability, model-version and UTC scoring-time contract;
- input quality, PSI, KS and Jensen–Shannon diagnostics, score shift, delayed-label outcome checks, subgroup TPR checks when actual decisions are supplied, and optional API metric aggregates;
- seven deterministic simulated scenarios described in the monitoring plan;
- explicit `simulated: true` labeling and advisory alert behavior.

It does **not** demonstrate:
- live customer or account data, production ingestion or a production monitoring connection;
- a live alert delivery / incident-management route or named operational owner;
- empirical production baselines, empirically supported limits or an approved alert policy;
- live, mature outcomes, decision thresholds or production subgroup decisions;
- automatic API telemetry export to the monitor;
- monitoring approval for a production champion.

The API log is metadata-only and does not contain all 21 feature values; the monitor consumes prepared governed batches rather than a live prediction-log feed. Operational error/latency metrics are separately supplied aggregates, not auto-scraped telemetry. The local prototype's seven simulations are test scenarios, not observations of real drift or performance deterioration.

**Current disposition remains NOT APPROVED FOR REAL LENDING USE.** Because no real use is approved, the above is a prototype capability description and not a claim that a production monitoring obligation is being met.

## 9. Links to the governance record

- Model identity / current status: [`docs/model_inventory.yaml`](model_inventory.yaml)
- Intended use, model and limitations: [`docs/model_card.md`](model_card.md)
- Findings and remediation: [`docs/findings_register.csv`](findings_register.csv)
- Residual risks and controls: [`docs/risk_register.csv`](risk_register.csv)
- Batch schema and privacy boundary: [`docs/monitoring_input_contract.md`](monitoring_input_contract.md)
- Current implementation and provisional configuration: [`docs/monitoring_plan.md`](monitoring_plan.md), [`config/monitoring_thresholds.yaml`](../config/monitoring_thresholds.yaml)
- Lifecycle and change triggers: [lifecycle governance](model_lifecycle_governance.md), [change control](model_change_control.md)

A monitoring exception that changes model parameters, features, calibration, thresholds, serving behavior or monitoring methodology must create a change request. Findings/risk status changes must be separately reflected in the authoritative registers.

## 10. Public guidance

The sources below were checked on 1 December 2026:

- Federal Reserve, **SR 26-2 — Revised Guidance on Model Risk Management**, 17 April 2026: https://www.federalreserve.gov/supervisionreg/srletters/SR2602.htm
- Federal Reserve / OCC / FDIC, **Interagency Revised Guidance on Model Risk Management**, 17 April 2026, Section V (validation and monitoring) and Section VI (governance and controls): https://www.federalreserve.gov/frrs/guidance/supervisory-guidance-on-model-risk-management.htm
- OCC, **Bulletin 2026-13 — Model Risk Management: Revised Guidance**, 17 April 2026: https://www.occ.gov/news-issuances/bulletins/2026/bulletin-2026-13.html
- OCC, **Bulletin 2025-26 — Model Risk Management: Clarification for Community Banks**, 6 October 2025: https://www.occ.gov/news-issuances/bulletins/2025/bulletin-2025-26.html

The interagency guidance discusses ongoing monitoring, outcome analysis and escalation while recognizing that monitoring frequency and scope depend on model purpose, methodology, exposure, changes and data constraints. These proposed indicators, response targets, classes and thresholds are CreditGuard project standards, not universal supervisory cut-offs or deadlines.
