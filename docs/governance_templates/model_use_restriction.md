# Model-use restriction / suspension record

**Restriction ID:** [unique ID]  
**Model ID / version(s):** [exact versions and hashes]  
**Decision date / effective time (UTC):** [timestamp]  
**Status:** Proposed / Active / Extended / Narrowed / Lifted / Superseded  
**Decision authority:** [actual name, role and delegation evidence]  
**Trigger:** Validation finding / Monitoring alert / Data integrity / Incident / Unmet approval condition / Change / Other

## 1. Restriction decision

**Reason and evidence:** [finding/alert IDs, report, hashes, facts and uncertainty]  
**Risk if use continues:** [impact, exposure, affected decisions/population]  
**Scope affected:** [all use, model version, route, product, population, segment, input source, user or period]

**Allowed activity:** [e.g. offline research, controlled test only, previously approved fallback]  
**Prohibited activity:** [explicitly state actions/users/outputs that cannot be used]  
**Permitted alternatives:** [only verified and separately approved alternatives; otherwise “none”]

## 2. Control implementation

| Control | Owner | Effective time | Verification evidence |
|---|---|---|---|
| Stop / quarantine / disable route | | | |
| Access / artifact / policy restriction | | | |
| Notify affected users / operators | | | |
| Preserve logs / batches / hashes | | | |
| Fallback / rollback (if approved) | | | |

**Compensating controls:** [monitoring, manual review, limits, fallback and limitations]  
**Known gaps:** [what cannot be blocked or measured]

## 3. Conditions to lift or narrow

1. [Root cause established and documented.]
2. [Remediation merged and verified on the exact integrated revision.]
3. [Targeted or full independent revalidation completed as required.]
4. [Relevant findings/risks updated and residual risk accepted by an authorized person.]
5. [Monitoring and operational controls proven.]
6. [New use decision explicitly recorded.]

**Expiry / review date or event:** [date; restriction does not expire automatically]  
**Escalation path if conditions are not met:** [role / trigger]

## 4. Decision and review history

| Action | Person / role | Decision and rationale | Date / evidence |
|---|---|---|---|
| Initial restriction | | | |
| Implementation verification | | | |
| Independent review | | | |
| Extension / narrowing / lifting | | | |

**Lift / modification decision:** [exact scope and effective time, or “Not lifted”]  
**Residual risk / next review:** [details]

A restriction can be narrowed or lifted only by the authorized decision-maker after the required evidence. A metric returning to normal or a code change alone does not reinstate use.
