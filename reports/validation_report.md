# CreditGuard Model-Risk Assessment & Governance Report

**Report date:** 29 November 2026  
**Release evidence base:** `release/creditguard-integrated` @ `5d4e37ac82b4b46651bd14ad5b9a340d0139b0f1`  
**Disposition:** NOT APPROVED FOR REAL LENDING USE  
**Classification:** Educational development and validation case study; not a production model approval.

---

## Document control

| Attribute | Value |
|---|---|
| Model inventory ID | CG-DEFAULT-PD-001 |
| Evidence snapshot schema | 1 |
| Builder | `scripts/build_validation_report.py` |
| Report format | Markdown and PDF generated from same evidence context |
| Model/data test boundary | Final-test records not accessed |
| Account owners | Accounts 1–5 |


# Contents

- 1. Executive summary
- 2. Model purpose, intended use and prohibited uses
- 3. Scope, independence statement and methodology
- 4. Data quality, lineage and representativeness
- 5. Model development and registered candidate-selection rationale
- 6. Performance and calibration
- 7. Explainability and conceptual soundness
- 8. Fairness and subgroup assessment
- 9. Sensitivity and stress testing
- 10. Effective challenge and replication
- 11. Serving implementation and operational controls
- 12. Findings, severity and remediation
- 13. Limitations and ongoing monitoring
- 14. Governance, ownership and approvals
- 15. Regulatory and model-risk reference framework
- 16. Evidence provenance and reproducibility
- 17. Final disposition and conditions for revalidation

# 1. Executive summary

**Verdict: NOT APPROVED FOR REAL LENDING USE.** CreditGuard is an educational model-development and validation case study. No production champion, approved calibrator, operating threshold, owner authorization or final-test conclusion is established. No lending decision, underwriting recommendation, credit limit, pricing, adverse-action or customer eligibility use is permitted.

The strongest tested candidate on the frozen validation sample is XGBoost by ROC-AUC (0.7884); the prior successful registered-selection run identified **Random Forest** as the *development candidate* because it fell within the registered 0.005 ROC-AUC tolerance of the best candidate, passed the raw calibration-slope diagnostic band, and was simpler than XGBoost. That candidate result is provisional: it came from PR #38 head `293da8532cb4`, not the current PR head `0a9186650086`. The latest current-head diagnostic workflow failed lint before tests and output generation. It is not a production champion.

The validation sample contains 6,000 observations and 1,327 observed defaults (22.12%). Validation ROC-AUCs were 0.7162 (Logistic Regression), 0.7836 (Random Forest) and 0.7884 (XGBoost). The group-bootstrap estimates are bound to the same dataset, split, validation labels and prediction artifact; results are shown in Section 6. The Random Forest has a mean train-fold / validation-fold AUC gap of 0.1422, indicating a generalization concern.

The data comprises 30,000 Taiwan credit-card records with monthly history from 2005. No observation-date column is present in the analytical dataset; no out-of-time validation or contemporary geography validation is available. Zero measured missing values were found in the historical source file, but this does not establish current-population completeness or robustness to missingness.

**Conditions before reconsideration:** (1) current-head Account 5 decision/fairness diagnostics must complete on the exact integrated revision; (2) the model, calibration and threshold owners must approve a hash-bound model/calibrator/manifest and risk policy; (3) final-test criteria and authorization must be approved before the one-time final-test evaluation; (4) representative, current and out-of-time data and a fair-lending review must be supplied; and (5) production security, monitoring, privacy, retention and operational controls must be approved and evidenced. Until then, the model remains not approved.

### Decision snapshot

| Dimension | Assessment |
|---|---|
| Discrimination on historical validation | Useful development signal; not transportable proof |
| Calibration | Raw slope diagnostic only; no calibrator fitted or approved |
| Candidate | Prior-head provisional development candidate = random_forest; no champion |
| Fairness | Threshold-free subgroup diagnostics only; current threshold-dependent review incomplete |
| Data | Historical Taiwan cohort; no out-of-time test |
| Final test | Not accessed; acceptance limits unresolved |
| Serving | API and synthetic Docker tests pass; real model/calibrator authorization absent |
| Overall | **Not approved for real lending use** |


# 2. Model purpose, intended use and prohibited uses

CreditGuard estimates the probability of the source dataset's binary outcome, `default payment next month`, from a prepared 21-feature input vector. This is a supervised binary classification case study. The source dataset contains 30,000 records and 23 explanatory variables before the project removes ID and sensitive attributes from the model matrix; the model matrix contains 21 predictive features.

**Permitted purpose:** educational development, engineering demonstrations, model-risk analysis, reproducible portfolio evidence, and controlled synthetic API tests. The development candidate may be used for further research under the project controls, but not as an approved production champion.

**Prohibited uses:** real lending or underwriting, approval/decline decisions, pricing, credit-limit assignment, applicant ranking, adverse-action explanation, customer treatment, collections, portfolio provisioning, regulatory capital or regulatory reporting, or any automated/manual credit decision affecting a person. The data and validation evidence are not representative enough to support those uses.

The target horizon is a one-month default-payment label from a historical Taiwan cohort. The model does not estimate a causal credit-risk effect, a loss-given-default measure, exposure at default, expected credit loss, profitability, or an institution-specific risk appetite. A predicted probability is not a decision threshold, risk band or affordability assessment.


# 3. Scope, independence statement and methodology

This report synthesizes Account 2 data-quality evidence, Account 4 serving and artifact-compatibility evidence, Account 5 independent validation artifacts, and Account 1 release/governance state. It is built from machine-readable evidence files with SHA-256 checks and source run/commit metadata. The generator does not fit models, fit calibration mappings, access final-test rows, or recalculate Account 2/4/5 analysis methods.

The model development evidence uses controlled training run **46134589735** and canonical artifact **15260620104**. Data preparation evidence comes from run **46147611839**, artifact **15264840781**. Independent validation challenge outputs and the group bootstrap use their recorded source runs and exact artifacts; validation-sidecar row keys and split hashes are cross-checked against the training and data-engineering outputs. Serving verification is from exact serving head `fd1a4e2bf20e3812548be53c1725be7b42b1404b` and merged PR #10. The input-quality stress run is bound to Account 2's exact PR #36 head.

The reporting workstream is independent of model fitting and does not change analytical methods. However, repository evidence alone cannot establish organizational independence, reviewer authority or influence; those require a formal governance record. The report therefore describes the technical independence of the evidence path and does not claim an independent model-risk function has approved the model.

**Methods consumed:** pre-existing training CV; frozen validation prediction metrics; raw calibration-slope diagnostic; row/duplicate-group bootstrap; subgroup probability diagnostics; grouped permutation, partial dependence and repayment-code direction probes; duplicate-group type challenge; synthetic monetary/input schema stress; and serving synthetic API/Docker tests. No final test data, calibration fit, threshold selection or model retraining was performed by this synthesis.


# 4. Data quality, lineage and representativeness

The source is the UCI Machine Learning Repository's *Default of Credit Card Clients* dataset. UCI describes it as a Taiwan credit-card-default study and provides 30,000 instances and 23 features. The source's explanatory notes identify monthly repayment, bill-statement and payment-amount histories from April through September 2005. The supplied processed analytical table has 30,000 rows and 25 columns including ID and target; the source contains 23 explanatory variables plus an ID field and target. ID is an identifier, not a predictor; SEX and MARRIAGE are held outside the scoring matrix, leaving 21 model predictors.

| Data characteristic | Observed evidence |
|---|---:|
| Total observations | 30,000 |
| Columns including ID and target | 25 |
| Predictors before sensitive-feature removal | 23 |
| Measured missing cells in source | 0 |
| Invalid target values | 0 |
| Default outcome | 6,636 (22.12%) |
| Non-default outcome | 23,364 (77.88%) |
| Source duplicate rows after first (ID excluded) | 35 |
| Rows in duplicate groups (ID excluded) | 70 |
| Observation date available | No |

The random stratified group allocation produced 18,000 training, 6,000 validation and 6,000 final-test rows. The validation group bootstrap contains 5,977 unique groups (23 repeated pairs / 46 rows; remaining 5,954 singleton groups). Group identities are kept within one split; no duplicate group crosses train, validation or test in the split manifest. The final-test partition has not been opened for model performance evaluation.

**DQ-01:** The training-only audit found 17 repeated-feature groups of size at least three, containing 55 rows (0.31% of training). These groups include 13 groups with conflicting targets across 41 rows. Their observed default rate is 30.91%, compared with 22.12% for the training partition (a 8.79 percentage-point difference). The grouping is a descriptive DQ-01 concentration signal, not evidence of cross-split leakage. No predictive-performance or fairness impact is established.

The split is stratified and group-aware but random, not temporal. The dataset has no observation/record date field in the analytical table. It therefore cannot support out-of-time validation, population stability across eras, contemporary US population validity, or institution-specific representativeness. The lack of missing cells in the historical source does not remove those limits.


# 5. Model development and registered candidate-selection rationale

Three model classes were trained: Logistic Regression, Random Forest and XGBoost. The training run records five-fold validation metrics and an untouched final-test split. The candidate selection rule in `config/validation_criteria.yaml` was registered before final-test access: primary training CV negative log loss, validation ROC-AUC tolerance of 0.005 from the best, raw calibration slope between 0.9 and 1.1, then registered simplicity order Logistic Regression, Random Forest, XGBoost.

The prior successful candidate-comparison artifact shows XGBoost ranked first on CV log loss and highest on validation ROC-AUC. Random Forest and XGBoost both fell within the 0.005 AUC tolerance and passed the raw calibration-slope diagnostic band. The registered simplicity rule therefore selected Random Forest as a **development candidate**. Logistic Regression did not meet the AUC tolerance. This selection is not a production-champion declaration. The candidate artifact predates later PR #38 changes to fairness methods and AGE ablation; the latest current PR #38 head failed its workflow before tests and evidence were regenerated. For this reason the selected candidate is recorded as provisional and must be revalidated on the current integrated implementation.

| Registered rule | Value |
|---|---:|
| Primary CV metric | Negative log loss |
| Validation ROC-AUC tolerance | 0.005 |
| Raw calibration slope band | 0.90–1.10 |
| Simplicity order | Logistic Regression, Random Forest, XGBoost |
| Candidate selected in prior successful run | Random Forest (provisional) |
| Production champion declared | No |
| Operating threshold selected | No |


# 6. Performance and calibration

The following metrics are drawn from the completed Account 5 machine-readable group-type challenge output, which is bound to the same training/data artifacts and validation predictions. They describe the frozen 6,000-row historical validation set only.

| Candidate | CV log loss +/- SD | Val. ROC-AUC | PR-AUC | Brier | Val. log loss | Raw cal. slope |
|---|---:|---:|---:|---:|---:|---:|
| Logistic | 0.4652 +/- 0.0047 | 0.7162 | 0.4976 | 0.1457 | 0.4681 | 0.9697 |
| Random Forest | 0.4266 +/- 0.0096 | 0.7836 | 0.5504 | 0.1345 | 0.4282 | 1.0094 |
| XGBoost | 0.4254 +/- 0.0085 | 0.7884 | 0.5567 | 0.1332 | 0.4249 | 1.0157 |

The duplicate-group bootstrap uses 1,000 cluster resamples (seed 42, 95% intervals) with `duplicate_group_id` as the sampling unit. It contains 5,977 validation groups. For Random Forest, ROC-AUC is 0.7836, with group-bootstrap interval 0.7681 to 0.7982. XGBoost ROC-AUC interval is 0.7732 to 0.8027. The pairwise comparison is not proof of superiority; these intervals overlap.

The Random Forest five-fold CV mean training ROC-AUC is 0.9267 while mean fold validation ROC-AUC is 0.7845, a gap of 0.1422. Its training log loss (0.3270) is lower than validation fold loss (0.4266). This is a material generalization challenge. XGBoost has a smaller train/validation gap in the same training provenance, but it is not selected by the registered simplicity rule in the prior run.

**Calibration:** the candidate-selection run reports raw-score calibration intercept/slope diagnostics; Random Forest slope is 1.0094 and intercept -0.0024. This is a diagnostic regression on uncalibrated probabilities. No Platt or isotonic calibrator was fitted, persisted, approved or bound to the serving artifact. A slope within the registered band does not by itself establish calibration adequacy across populations or risk ranges. No threshold-dependent confusion matrix or decision cost is certified.

| Candidate | Metric | Estimate | 95% duplicate-group bootstrap interval |
|---|---|---:|---:|
| logistic_regression | roc_auc | 0.7162 | [0.6979, 0.7342] |
| logistic_regression | pr_auc | 0.4976 | [0.4686, 0.5296] |
| logistic_regression | ks | 0.3863 | [0.3594, 0.4166] |
| logistic_regression | brier_score | 0.1457 | [0.1403, 0.1515] |
| random_forest | roc_auc | 0.7836 | [0.7681, 0.7982] |
| random_forest | pr_auc | 0.5504 | [0.5216, 0.5802] |
| random_forest | ks | 0.4394 | [0.4180, 0.4710] |
| random_forest | brier_score | 0.1345 | [0.1292, 0.1401] |
| xgboost | roc_auc | 0.7884 | [0.7732, 0.8027] |
| xgboost | pr_auc | 0.5567 | [0.5284, 0.5858] |
| xgboost | ks | 0.4445 | [0.4241, 0.4769] |
| xgboost | brier_score | 0.1332 | [0.1279, 0.1389] |


# 7. Explainability and conceptual soundness

The validation workstream uses grouped permutation importance, one-way partial dependence and ordinal repayment-code direction probes. The methods challenge model behaviour; they do not establish causality or policy appropriateness.

| Candidate | Most influential group | AUC reduction (mean +/- SD; 5 permutations) |
|---|---|---:|
| logistic_regression | repayment_status | 0.1674 +/- 0.0063 |
| random_forest | repayment_status | 0.1666 +/- 0.0026 |
| xgboost | repayment_status | 0.1692 +/- 0.0026 |

Grouped permutation importance measures the drop in validation AUC when a declared group of correlated variables is permuted together. Repayment-status history is consistently the dominant group across the three candidates. Payment amounts, credit profile and bill amounts contribute less under this particular perturbation design. These are predictive-attribution signals, not causal effects.

Partial-dependence tables vary `LIMIT_BAL`, `AGE` and `PAY_1` over specified grids while averaging model predictions over the observed validation feature distribution. The profiles are model-specific and not necessarily monotonic; correlated feature combinations may be implausible. The ordinal direction challenge contains 156 pairwise adjacent-code comparisons across models and repayment-status variables; 35 are marked as directional violations in the generated table. PAY values are source codes for historical repayment status, not literal months in every case; their interpretation must follow the UCI variable documentation.

Conceptual limitations remain: target definition is one-month default payment; the data has no complete time dimension for temporal validation; PAY status codes and unusual categories require source-aware treatment; there is no causal explanation of why a customer defaults; and the selected feature patterns may be institution- and era-specific. Protected attributes SEX and MARRIAGE are excluded from the model feature matrix, but excluding them does not prove fairness or remove proxy effects.


# 8. Fairness and subgroup assessment

The following threshold-free subgroup metrics are from the earlier PR #38 validation-extension artifact at head `293da8532cb4dd7679486679fddca5f025b966ab` (run 46186557552). That artifact reported SEX, MARRIAGE and four AGE bands using validation labels for descriptive diagnostics, with 1,000 bootstrap resamples and a small-group warning below 100 observations. It reports subgroup sample counts, default rates, ROC-AUC and Brier score. It does **not** select an operating threshold or constitute a fairness certification, and it is not current-head validation.

| Candidate | Attribute | Groups | Subgroup n range | ROC-AUC range | Brier range | Small-cell warning |
|---|---|---:|---:|---:|---:|---|
| logistic_regression | AGE_BAND | 4 | 573–2249 | 0.6908–0.7444 | 0.1375–0.1621 | None flagged |
| logistic_regression | MARRIAGE | 3 | 91–3133 | 0.6859–0.7213 | 0.1407–0.1573 | Group 3 (n<100) |
| logistic_regression | SEX | 2 | 2402–3598 | 0.6891–0.7471 | 0.1414–0.1521 | None flagged |
| random_forest | AGE_BAND | 4 | 573–2249 | 0.7680–0.7965 | 0.1285–0.1484 | None flagged |
| random_forest | MARRIAGE | 3 | 91–3133 | 0.7373–0.7855 | 0.1294–0.1501 | Group 3 (n<100) |
| random_forest | SEX | 2 | 2402–3598 | 0.7701–0.7972 | 0.1291–0.1426 | None flagged |
| xgboost | AGE_BAND | 4 | 573–2249 | 0.7726–0.8068 | 0.1276–0.1493 | None flagged |
| xgboost | MARRIAGE | 3 | 91–3133 | 0.7822–0.7950 | 0.1286–0.1437 | Group 3 (n<100) |
| xgboost | SEX | 2 | 2402–3598 | 0.7757–0.8014 | 0.1279–0.1412 | None flagged |

The MARRIAGE=3 validation subgroup has only 91 observations (20 defaults); its estimates have wide uncertainty. Group differences in AUC or Brier may reflect sample composition, label uncertainty, data-generating processes or model errors; they do not alone establish disparate treatment, disparate impact or legal compliance. The assessment does not determine whether protected attributes or proxies are appropriate for any specific credit decision.

Threshold-dependent selection rate, TPR, FPR, precision, demographic-parity difference and equalized-odds difference are not accepted as final conclusions here. The earlier successful PR #38 run produced threshold-grid outputs on a previous branch head, but the latest PR #38 revision changed fairness methods to add explicit cluster-bootstrap DP/EO gaps and AGE ablation. Its current-head workflow failed lint before diagnostic generation. Earlier threshold-grid values are therefore not presented as current-head evidence. The fairness finding remains open until Account 5 completes the exact-current-head methods, then Account 1 integrates the reviewed outputs.


# 9. Sensitivity and stress testing

The current Account 2 input-quality stress run exercised 55 synthetic validation-shaped scenarios over 600 synthetic rows, including missing/invalid values, schema differences and duplicate group structures. The baseline accepted 600 rows and rejected 0. The API contract is strict: exactly 21 expected features, invalid/missing values rejected with HTTP 422, no imputation and no numeric-string coercion. This supports an input contract, not predictive robustness under missingness.

- Validation-shaped synthetic input baseline: **600 accepted / 0 rejected** out of 600 rows.
- Synthetic input contract scenarios: **55**; duplicate-group-preservation checks: **55 / 55 passed**.
- Repeat-group structure in the synthetic validation fixture: 100 repeated groups and 200 rows in those groups.
- The tests establish request validation and rejection behavior, not a predictive-performance robustness response to missingness. No imputation or model refit was performed.

The Account 5 earlier extension reports five-repeat multiplicative perturbations to monetary features, reproduced in the table above as a sensitivity-only diagnostic. It does not introduce alternative labels, population shifts or economic shocks. That extension is from the previous PR #38 head and does not validate the subsequently changed methods. The missingness work does not refit a model or generate predictions. No stress scenario is a forecast of real-world performance. No final-test records were accessed.

The duplicate-group challenge compares model behavior on 5,954 validation singleton rows with 23 repeated-pair groups (46 rows). Repeated pairs have a different observed default rate (16/46) than singleton rows (1,311/5,954) and much wider instability, but the repeated-pair sample is very small. The output explicitly cautions that this is descriptive fixed-validation behavior, not causal effect, fairness evidence or generalization guarantee.


# 10. Effective challenge and replication

Evidence of effective challenge includes independent parsing and verification of validation sidecars, exact row/hash alignment, prediction parity in clean processes, group-bootstrap comparison, subgroup probability diagnostics, grouped permutation, partial dependence, repayment direction probes and duplicate-pair challenge. The clean-environment artifact verification reports successful loading of the three SHA-bound candidate pipelines and reproduction of frozen validation predictions without importing development-only scoring code. The API compatibility workflow separately loaded the canonical model artifacts through the serving model loader and checked API parity on newly generated synthetic inputs.

The independent logistic challenger was explicitly **not run** because the validation pass did not authorize model fitting or retraining. Calibration fitting, threshold selection, champion selection and final-test assessment were also not performed. No effective-challenge output is equivalent to a second independent model fit or a production sign-off.

The group-bootstrap resampling keeps all observations with the same duplicate group ID together. Its interval widths are similar to the row-bootstrap intervals in this sample; that is consistent with only 23 repeated pairs among 6,000 validation observations. It does not prove independence or address unrecorded dependence.


# 11. Serving implementation and operational controls

Account 4 integrated a FastAPI serving layer with verified model-manifest and checksum checks, exact feature-order/range validation, X-API-Key authentication, rate limiting, structured request IDs, bounded batch requests, Prometheus counters and metadata-only prediction event logging with HMAC customer-reference digests. The serving container runs as non-root UID 10001. The API does not include development code in the runtime image. Readiness is designed to fail closed unless model and calibration artifacts and the approval marker are valid.

The serving workflow passed on tested source head `fd1a4e2bf20e3812548be53c1725be7b42b1404b` and PR #10 was merged. A controlled 160-request in-process FastAPI TestClient check using a disposable synthetic sklearn model recorded 160 successful requests, 0.00% errors, peak concurrency 8, throughput 396.837 req/s, and p50/p95/p99 latency 18.337/29.722/39.376 ms. These are synthetic in-process observations, not network load tests, production capacity or service-level objectives.

Operational blockers remain: the trusted supervisor key store is empty; no real calibration manifest is approved; risk-band and model-threshold values remain unapproved; the API currently supports a configured static API key without credential expiry metadata (rotation is an operational responsibility); deployment-specific secret management, proxy identity, retention/deletion, backup controls and live monitoring are not evidenced. The model API has not been deployed to a real customer environment.


# 12. Findings, severity and remediation

The consolidated findings register contains 10 distinct records. Duplicate observations from several workstreams have been reconciled into a single finding when they describe the same control or limitation. The register distinguishes observed model/data diagnostics, limitations, governance blockers and unverified assumptions. Severity reflects the impact on the proposed real-lending use, not the likelihood that a production incident has occurred. All findings remain open; no undocumented owner acceptance or remediation is inferred.

| # | Level | Type | Finding | Status |
|---:|---|---|---|---|
| 01 | Crit. | Governance blocker | No approved production model, calibration mapping or operating threshold | Open - blocks use |
| 02 | Crit. | Governance blocker | Final-test acceptance limits and one-time authorization remain unresolved | Open - final test gate closed |
| 03 | High | Evidence limitation / control gap | Latest candidate and threshold-fairness evidence is not validated at the current PR head | Open - evidence refresh required |
| 04 | High | Limitation | Historical Taiwan dataset does not establish current-population or out-of-time validity | Open - known limitation; no formal risk acceptance |
| 05 | Med. | Observed data characteristic / limitation | Large repeated-feature groups are concentrated in training and have conflicting outcomes | Open - documented limitation; formal risk acceptance not evidenced |
| 06 | Med. | Observed model diagnostic | Random Forest shows a material in-fold to cross-validation gap | Open - remediation/rebuttal required |
| 07 | High | Evidence limitation | Threshold-free subgroup results do not support a fairness pass/fail conclusion | Open - fairness conclusion withheld |
| 08 | Med. | Limitation | Input rejection policy is tested, but predictive missingness robustness is not measured | Open - robustness limitation |
| 09 | Med. | Operational limitation | Monitoring thresholds are provisional and there is no production telemetry | Open - production monitoring not established |
| 10 | High | Control gap / unverified assumption | Serving operational controls are not production-authorized | Open - no production approval |

The most significant blockers are the absence of approved model/calibration/threshold and final-test authorization; the lack of current-head validated threshold-dependent subgroup outputs; historical and non-representative data; and the generalization gap in the Random Forest. The required remediation actions and accountable roles are specified in `docs/findings_register.csv`.


# 13. Limitations and ongoing monitoring

The model is not currently monitored in production. The project contains a monitoring runner and a governed-batch synthetic integration, but there is no live production telemetry, validated baseline, alert routing or escalation evidence. The existing monitoring configuration is marked `provisional`, not approved. Its PSI, input-quality, predicted default rate, ROC-AUC, calibration, subgroup and API limits are illustrative triggers only. They must not be represented as production limits or model acceptance criteria.

Once the model is separately approved for a controlled deployment, the monitoring plan should collect aggregate, access-controlled input quality and drift statistics; model-score distribution; outcome-based performance/calibration when labels mature; subgroup metrics under approved legal/compliance governance; API availability/latency/error measures; model and data version identifiers; and override/complaint outcomes. Frequency should be daily for operational health, weekly for input quality/drift, monthly for outcome/performance when mature labels are available, and quarterly for independent model-risk review, subject to owner approval.

Any severe shift, invalid input spike, calibration deterioration, subgroup risk signal, data lineage break, manifest mismatch, or security/operational incident should trigger containment and owner review. No automated threshold should change the decision policy or retrain a model. Model changes, data changes, calibration changes, cutoff changes and reapproval must follow formal change control.


# 14. Governance, ownership and approvals

The governance pack records role-based owners, not invented personal approvals. Account 1 is the release integration and approval authority; Account 2 owns data preparation/quality; Account 4 owns serving implementation; Account 5 owns independent validation analyses; Account 3 owns evidence synthesis/reporting. The business model owner, calibration approver, fair-lending/compliance reviewer and formal model-risk approver must be identified and approve the intended use before real lending use.

| Required approval / decision | Current evidenced state |
|---|---|
| Development candidate disposition | Random Forest provisionally selected on prior PR #38 head only |
| Production champion | Not declared |
| Calibration method and exact artifact pair | Not approved; no calibrator fitted by validation |
| Operating threshold | Not selected / approved |
| Risk-band cut-offs | Not approved |
| Supervisor trusted signing keys | None provisioned in repository trust store |
| Final-test acceptance thresholds | Three material acceptance limits remain null |
| Final-test evaluation | Not accessed; blocked pending authorization |
| Fairness/threshold review | Current-head analysis incomplete; PR #38 unmerged |
| Production deployment | Not performed |
| Production monitoring and retention | Not implemented/validated in live environment |

The existing serving readiness control is the correct operational default: remain not-ready until an exact model/calibrator pairing and manifests are approved. Do not flip `serving_approved` or add trust keys merely to make a deployment start.


# 15. Regulatory and model-risk reference framework

Regulatory references were verified against official agency pages on 29 November 2026. **Federal Reserve SR 26-2 (17 April 2026)** issued revised interagency model-risk guidance and expressly superseded SR 11-7. **OCC Bulletin 2026-13 (17 April 2026)** issued the revised interagency guidance and replaced prior model-risk issuances; the OCC rescinded-issuances register identifies OCC Bulletin 2011-12 as replaced by OCC 2026-13. Thus SR 11-7 and OCC 2011-12 remain useful historical background, but are not the current guidance as of this report date.

SR 26-2 indicates that the revised guidance is expected to be most relevant to Federal Reserve-regulated banking organizations with more than $30 billion in total assets. The guidance describes a risk-based approach tailored to an institution's model risk profile, scale and complexity and emphasizes effective challenge, independent review, validation and ongoing monitoring. This case study uses those concepts as a governance reference only; the repository does not establish that CreditGuard is a regulated banking model, that any particular institution is within scope, or that the project complies with supervisory guidance or any law.

Official sources:

- Federal Reserve, [SR 26-2: Revised Guidance on Model Risk Management (17 April 2026)](https://www.federalreserve.gov/supervisionreg/srletters/sr2602.htm).
- Federal Reserve / FDIC / OCC, [Revised Guidance attachment to SR 26-2](https://www.federalreserve.gov/supervisionreg/srletters/sr2602a1.pdf).
- OCC, [Bulletin 2026-13: Model Risk Management - Revised Guidance](https://www.occ.treas.gov/news-issuances/bulletins/2026/bulletin-2026-13.html).
- OCC, [Rescinded OCC Bulletins register](https://www.occ.gov/news-events/news-and-events-archive/rescinded-issuances/rescinded-occ-bulletins.html) (OCC 2011-12 listed as replaced by OCC 2026-13).

This report does not claim regulatory compliance, regulatory validation, legal advice or an examiner's view. Federal Reserve SR 11-7 and OCC Bulletin 2011-12 are cited only as historical references; SR 26-2 supersedes SR 11-7 and OCC Bulletin 2026-13 rescinds/replaces OCC 2011-12 as of the report date.


# 16. Evidence provenance and reproducibility

This report is generated from the evidence manifest and the exact upstream artifacts recorded within it. The evidence pack deliberately contains aggregate tables, diagnostic JSON and governance configuration, not row-level customer features, labels, model predictions, model binaries or secrets. All files listed in the pack are SHA-256 verified by the builder before use.

| Source | Run / artifact | Verified source revision / disposition |
|---|---|---|
| Model training | 46134589735 / 15260620104 | archive SHA `8c55a6120edb20ba06135f20638a72c38d00097556d7d33601daa3e2d4074449`; training source `db0e12a2dc0d18d7a3befe2028992bbcc001ecd5` |
| Data engineering | 46147611839 / 15264840781 | archive SHA `16d5becb2cd61f3465dab719b6f45b59d2d775a78df8a990660045aa615b33ca`; merged PR #7 |
| Independent validation extension | 46186557552 / 15279608518 | archive SHA `0a186f4bb835d83520bc4e75598d2f7357021c26c9775f51561c3b20d0d29c42`; previous PR #38 head; validation-only no-refit outputs |
| Group bootstrap | 46159379686 / 15268583012 | archive SHA `1939bea8608d9ba5c251e7db02e26995fe64b7392a29f2b96215dc444ba3901b`; run completed, 1,000 group resamples |
| Missingness / input quality | 46185313799 / 15279362001 | archive SHA `3cf752bb0ca26a6483cb4e6479a5174d03d1085af7fe1193083652dfd61c667a`; PR #36 merged |
| Serving synthetic load | 46182682971 / 15277524039 | archive SHA `c9efc341a9fc1eff8c016447e23b7bfb9394c863dd78d55f46cd3cee1f00d4d2`; tested serving head in merged PR #10 |
| Candidate decision (preliminary) | 46186557557 / 15279703131 | archive SHA `1065b32515e778fc987f69b1cf244a32e31f122e980f22ce26896a28852fdacd`; prior PR #38 head only, later latest-head run failed |

The report builder fails if required evidence is missing, hashes change, model/data/split hashes conflict, the manifest is bound to a different release SHA, or Account 5's latest branch status differs from the recorded state. It does not silently fall back to another report or cached output. The report includes a SHA-256 register for every machine-readable input file. The release branch's exact current workflow has no consolidated validation workflow run; this report links the component workflow runs at their respective tested heads and records that limitation.

### Evidence-file hash register

| Evidence path | SHA-256 |
|---|---|
| `data/data_quality_summary.json` | `8477bc10549edcff433348057a400be9f507430d24b8d7e4ff2c32ce11bc488f` |
| `data/validation_sidecar_manifest.json` | `6e3f875e8f369e7e7cb038f14b230fdbd1f6738cbc6e5fbce29ac8af73414bc4` |
| `decision_preliminary/candidate_comparison.json` | `d06403b39c0652eb29285a3de443d83adcad64e1d9f2c6a04dccbbd6ba578e1f` |
| `decision_preliminary/model_decision_diagnostics.json` | `5c2865ff623611bbe797dae5b206799dd43eca9968d4ab936aa7ab15c2ea15c5` |
| `decision_preliminary/threshold_fairness_gaps_prior_head.csv` | `782825b1651ada21baddc210119211a074f5ddecb2c0744d051bde060617aa9d` |
| `governance/monitoring_thresholds.yaml` | `e4c69b8df7947b9bb40e13f6fc0c14c882a4159576a665675059fa51759678f8` |
| `governance/trusted_supervisor_keys.json` | `48b5404cd1cc5f8898283812a2cb236fc8f6a1e249a6f4f74a625e16e2e4aa29` |
| `governance/validation_criteria.yaml` | `31162fd0e26a5c89b06a79926317227ad89055639324183116f9fd004b594613` |
| `group_bootstrap/real_data_validation_group_bootstrap.csv` | `67dc177d69d18cc9ebe64d54bfd2b09743185177421486c4144fc682833579f7` |
| `group_bootstrap/real_data_validation_group_bootstrap.json` | `e1814b55bb54594f72cc605ab6994859b583e917da47d9c96d11e4012e06d838` |
| `group_bootstrap/real_data_validation_group_vs_row_bootstrap.csv` | `8aa89e8cf10a310bda201e13f1f0161e1746a9711df486bf9931a075795a5fc4` |
| `missingness/missingness_stress.json` | `ea02ac5b3ab03c5568fff7f8dab837f37dfec0aa3ee3e2fde3f2cf35af593752` |
| `serving/synthetic_load.json` | `a8733072f4168c82cc10bbb46742308ed53e42962738bf56b3934daa9bbc6d3b` |
| `training/model_cv_comparison.csv` | `b0954b575e480cf1b0b2f4102698f151a330fb859837c7019cbba139525cb28d` |
| `training/split_manifest.json` | `da8600ee1cb741323e342bc4ec47f5662c86ee6435de642e2f08742f85969d2e` |
| `training/training_run_provenance.json` | `b53c446175b5d61b550e55f2e97c51384fac512223251d045e2f4d106577d7d2` |
| `validation/feature_challenge.json` | `e3c1d19b226f2e6ca73fd54981728fa0701a7a3ac91c2b626626a0c7fa35c048` |
| `validation/group_type_challenge.json` | `87bc99af581acc44bc855fe15c3b1e6c88723e88bb6c2493b2cc9a3f7bd63c48` |
| `validation/group_type_metrics.csv` | `bd675152aa010e8565d5f12cf4a27c0c9b39762b9bbcb0bbe0c1a2a532c24dd8` |
| `validation/grouped_permutation_importance.csv` | `f0047911613403b799c949c55d565311d4a6be1f64667fffc059e6b24c14cffb` |
| `validation/monetary_input_sensitivity.csv` | `05549c949d4d6fd3fd4c361224c88e2caea0de93024877dde8ee4d40ff8b519e` |
| `validation/partial_dependence.csv` | `a4f4c52512a369e60c2fa601fd6cb46e7af0d15c077c32c21baba477d11983f9` |
| `validation/repayment_direction_challenges.csv` | `020e9f1e17cec5e4ba40e5411c54b115963ead49543881eef50eb81253aa535e` |
| `validation/subgroup_probability_metrics.csv` | `8a097a172fbb9b24cf5a9fdf8f2bba1b7d10fef4d4dfdb8c7e1019613b89d560` |


# 17. Final disposition and conditions for revalidation

**Final disposition: NOT APPROVED FOR REAL LENDING USE.** The technical artifacts demonstrate that CreditGuard can produce reproducible development candidates, perform validation diagnostics and serve a synthetic model bundle under automated tests. They do not establish a sufficiently representative, calibrated, fair, independently approved or operationally controlled model for customer-impacting credit decisions.

Before changing this disposition, the owners must complete and evidence the following gates:

1. Repair and complete Account 5 candidate/fairness diagnostics on the exact current source head; integrate the reviewed outputs and regenerate this report from the updated release SHA.
2. Confirm the target population, geography, product, time horizon and intended use; obtain representative data and out-of-time / external validation.
3. Resolve the generalization and DQ-01 challenges; document any formally accepted residual limitations with accountable owner approval.
4. Complete threshold-dependent fairness analysis under the approved threshold and applicable fair-lending governance; assess small cells and uncertainty.
5. Select and approve a model, calibration method, calibration artifact and operating/risk-band thresholds with hash-bound documentation and independent challenge.
6. Define and register final-test acceptance criteria before opening final-test data; obtain the supervisor authorization; evaluate the final test once under a controlled process.
7. Complete security, retention, privacy, operational readiness, production monitoring, incident response and change-management approvals.

No approval can be inferred from a green CI run, a development candidate, a passing synthetic test, an AUC value, a non-empty artifact, a report generated by this script or this report's completion. A change in disposition requires a new signed governance decision and a new evidence snapshot.
