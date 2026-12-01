# Monitoring exception and escalation record

**Alert ID:** [unique ID]  
**Status:** Open / Triaged / Investigating / Restricted / Remediating / Pending verification / Closed  
**Detected at (UTC):** [timestamp]  
**Model ID / version:** [inventory ID and version]  
**Monitoring run / code / config hashes:** [exact IDs and digests]  
**Detection owner / backup:** [name and role]  
**Severity:** S0 Critical / S1 Red / S2 Amber / S3 Informational or inconclusive

## 1. Alert details

**Indicator and precise definition:** [metric, units, sign and denominator]  
**Observed value:** [value, interval and support]  
**Threshold:** [value and source; empirical / provisional / hard control / none]  
**Reference window / baseline version:** [dates, population, hashes]  
**Current window:** [dates, population, hashes]  
**Rows / effective support:** [include subgroup counts where relevant]  
**Missing, invalid, excluded and immature labels:** [counts and reasons]  
**Why this matters:** [model use, impacted features/segments/decisions]

## 2. Integrity and reproducibility triage

- [ ] Model ID/version/artifact hash is expected.
- [ ] Schema, feature order, units and category domain are correct.
- [ ] Reference baseline is approved, stable and relevant.
- [ ] Input row counts, keys, timestamps and joins reconcile.
- [ ] Label window is mature and aligned, or metric is marked inconclusive.
- [ ] Exclusions and finite-sample support are recorded.
- [ ] Same code/config/input rerun reproduces the alert.
- [ ] No unauthorized threshold, calibration, policy or feature change occurred.

**Original output and rerun evidence:** [links and digests]

## 3. Investigation

**Likely cause(s):** [Data/source / population / feature pipeline / model / calibration / policy / serving / monitoring bug / operational / unknown]

**Feature, cohort and subgroup decomposition:** [evidence; avoid unsupported causal claims]  
**Trend / prior alerts:** [IDs and comparisons]  
**Impact assessment:** [scores, decisions, customer or operational impact; state if unknown]  
**Root cause confidence:** High / Medium / Low / Not established  
**Unknowns / further evidence required:** [owner and date]

## 4. Immediate action and escalation

**Immediate containment:** [None / Quarantine batch / Disable route / Rollback / Restrict scope / Suspend]  
**Affected records, dates, products or segments:** [exact scope]  
**Fallback and validation:** [only a previously approved fallback; evidence]  
**Notified:** [model owner, monitoring owner, use authority, validation, legal/security as relevant, timestamp]  
**Response SLA and any delay:** [target, actual, reason]

**Recommended use action:** Continue / Continue with enhanced monitoring / Restrict / Suspend / Retire  
**Reason and risk trade-off:** [explain whether evidence supports the action]

## 5. Decision and closure

| Decision / review | Person and role | Decision / rationale | Date |
|---|---|---|---|
| Monitoring owner triage | | | |
| Model owner recommendation | | | |
| Independent challenge | | | |
| Authorized use decision | | | |

**Change request / finding / risk IDs:** [links]  
**Remediation commit and test evidence:** [exact revision, hashes and results]  
**Closure criteria:** [objective proof required]  
**Closure evidence and residual risk:** [links]  
**Closed by / date:** [authorized record]  
**Next monitoring / review trigger:** [date or event]

Do not close an alert merely because the metric returned inside a band. Keep it open or mark it inconclusive when the cause or impact cannot be established.
