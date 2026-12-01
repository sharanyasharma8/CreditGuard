# Model change request

**Change ID:** [unique ID]  
**Status:** Draft / Submitted / Under review / Approved / Rejected / Blocked / Closed  
**Request date:** [UTC date]  
**Requester / role:** [person and role]  
**Model ID / current version:** [inventory ID and version]  
**Proposed successor version:** [version or “to be assigned”]  
**Parent source commit / artifact SHA-256:** [exact values]

## 1. Change description

**Category/categories:** Source data / Feature / Preprocessing / Algorithm / Hyperparameter / Training procedure / Calibration / Operating threshold / Serving / Monitoring / Other

**Why is the change needed?**  
[State the observed problem, evidence, intended benefit and consequence of not changing.]

**Current state → proposed state:**  
[Describe semantic and operational differences. Include config/feature/schema diff.]

**Affected use, population, products, users and systems:**  
[Include downstream dependencies, APIs, policies, reports and logs.]

## 2. Materiality and classification

**Provisional class:** A / B / C / D  
**Rationale:** [Explain behavior, data, decision, subgroup, operational and control impact. Explain why a higher class is not required.]

**Potential impacts:** [Scores/ranking, calibration, decision rates, subgroup outcomes, data leakage, reproducibility, privacy/security, resilience, monitoring coverage.]

**Combined / cumulative changes considered:** [List related recent and planned changes.]

**Reserved-test boundary:** [Confirm test outcomes will not be used for tuning, selection or threshold setting. Any proposed test access requires the separate signed gate.]

## 3. Validation and implementation plan

| Test / review | Owner | Data or fixture | Pass / decision criterion and provenance | Evidence link |
|---|---|---|---|---|
| [e.g. schema and lineage reconciliation] | | | | |
| [e.g. train/serving parity or golden-record comparison] | | | | |
| [e.g. outcome / calibration / subgroup analysis] | | | | |
| [e.g. security, latency, rollback or monitor test] | | | | |

**Required independent validation:** None / Targeted partial / Full  
**Scope and rationale:** [Identify changed components, dependencies and previous evidence to be carried forward. Explain why retained evidence remains valid.]

**Documentation to update:** [Inventory, model card, findings/risk registers, model card, validation report, monitoring plan, runbook, API contract, etc.]

**Rollback / fallback:** [Version, integrity verification, trigger, operator, test and limitations.]

## 4. Risks, findings and restrictions

**Existing finding IDs:** [IDs and current status]  
**Existing risk IDs:** [IDs and current status]  
**New risks/findings expected:** [Description, impact, severity rationale, owner and closure evidence]  
**Temporary restriction / compensating control:** [Scope, start, expiry and owner]

## 5. Decision record

| Decision gate | Person / role | Decision | Date | Evidence / rationale |
|---|---|---|---|---|
| Model owner classification and scope | | | | |
| Data / service owner input | | | | |
| Independent validation plan | | | | |
| Independent validation opinion after execution | | | | |
| Release / implementation readiness | | | | |
| Authorized use decision | | | | |

**Decision:** Approved for implementation only / Approved for validation / Rejected / Blocked / Approved for restricted use / Not approved for use

**Conditions and prohibited activity:** [Explicit version/use scope; state whether calibration, threshold, final test and production use remain blocked.]

**Final source commit / artifact / config hashes:** [Populate after implementation.]  
**Validation report / finding closure links:** [Exact links.]  
**Next review / expiry:** [Date or event trigger.]

> Approval to implement is not approval to use. An authorized use decision is required after validation and implementation gates. CreditGuard's current restriction remains **NOT APPROVED FOR REAL LENDING USE** unless a separate, genuine authorized decision changes it.
