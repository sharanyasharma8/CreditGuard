# Model retirement and archival record

**Retirement record ID:** [unique ID]  
**Model ID / version(s):** [inventory IDs and exact versions]  
**Owner / retiring authority:** [actual names, roles and delegation]  
**Retirement decision / effective stop time (UTC):** [timestamp]  
**Status:** Proposed / Scheduled / Stop-use in progress / Retired / Archive verified

## 1. Retirement rationale

**Reason:** Superseded / Poor performance / Changed purpose / Unmanageable risk / Data or vendor unavailable / Security / Operational / Other  
**Evidence and decision rationale:** [monitoring, validation, incident, business or risk evidence]  
**Replacement model / process:** [ID/version and separate approval, or “none”]  
**Open findings / risks:** [IDs, residual impact and disposition; do not erase unresolved issues]

## 2. Stop-use verification

| Control | Scope / downstream system | Owner | Completed at (UTC) | Evidence |
|---|---|---|---|---|
| Stop new scoring / disable endpoint or job | | | | |
| Remove scheduled batch / queue / routing | | | | |
| Revoke service credentials and user access | | | | |
| Remove from approved model / policy mappings | | | | |
| Notify operators and affected users | | | | |
| Confirm no shadow/manual use remains | | | | |

**Last scoring time / batch ID:** [ ]  
**Residual outputs or decisions that remain in downstream systems:** [ ]  
**Customer / legal / contractual follow-up where applicable:** [ ]

## 3. Archive and retention

| Item | Immutable location / reference | Hash or identifier | Access / retention rule | Verified |
|---|---|---|---|---|
| Source code and commit | | | | |
| Training data reference / lineage | | | | |
| Model artifact and manifest | | | | |
| Preprocessing / calibration / threshold | | | | |
| Validation and monitoring reports | | | | |
| Approval, restriction and change records | | | | |
| Findings, risks, incidents and exceptions | | | | |
| Deployment and rollback record | | | | |

Record data retention, legal hold and deletion requirements separately; an archive does not authorize retention beyond applicable policy. Do not archive secrets or unnecessary personal data. Verify that a future reviewer can retrieve the evidence without changing it.

## 4. Final disposition

**Inventory state changed to:** Retired  
**Retirement date:** [ ]  
**Replacement mapping:** [ ]  
**Archive verification / retrieval test:** [evidence]  
**Residual risk acceptance / escalation:** [authorized decision and expiry]  
**Owner attestation:** [actual person, role and date]  
**Independent verification (if warranted):** [actual reviewer and evidence]

Retirement stops future use; it does not invalidate historical outputs, waive retention duties or close historical findings automatically.
