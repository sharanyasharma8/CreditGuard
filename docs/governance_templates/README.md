# Governance templates

These are reusable working records, not decorative sign-off forms. Complete the evidence fields, cite exact revisions/artifact digests, identify the accountable decision-maker and link existing finding/risk IDs. Do not leave a required item blank: write **Not applicable** with a reason or **Not available** with an owner and due date.

## Templates

| Template | Use it when | Main output |
|---|---|---|
| [Model change request](model_change_request.md) | Before changing data, features, preprocessing, model, calibration, threshold, serving or monitoring | Class A-D decision, impact/test plan, approvals and new version record |
| [Periodic model review](periodic_model_review.md) | At the interval and event triggers defined in the approval record | Continued-suitability review, restrictions, new findings and next review |
| [Monitoring exception and escalation](monitoring_exception_escalation.md) | Any metric alert, control failure, missing run, inconclusive measure or adverse trend | Alert case, investigation, use recommendation and closure evidence |
| [Model validation sign-off](model_validation_signoff.md) | At completion of an initial or change-triggered independent validation | Scoped validation opinion and conditions; not use approval |
| [Model-use restriction](model_use_restriction.md) | Before or immediately after a decision to limit, suspend or reinstate use | Exact permitted/prohibited use, scope, owner, expiry and release conditions |
| [Model retirement](model_retirement.md) | When a model/version is permanently withdrawn or replaced | Verified stop-use and archive record |

## Record linkage rules

1. Use the stable model ID from `docs/model_inventory.yaml`; do not invent a new ID to avoid inheriting unresolved findings.
2. Every decision identifies the exact model version, source commit, artifact and configuration hashes. For a model change, link parent and successor versions.
3. Use existing `finding_id` and `risk_id` values from the CSV registers; create new records only through the repository's established review process. Never overwrite historical evidence.
4. Link the current model card and relevant validation/monitoring reports. A template does not replace those source records.
5. Keep evidence and decisions in version control or an access-controlled record store with durable links. Do not commit private signing keys, customer data or confidential personal information.
6. Leave approver/reviewer fields blank until the actual authorized person completes them. A developer's self-attestation is not an independent validation opinion.

## Status vocabulary

Use **Draft**, **Submitted**, **Under review**, **Approved**, **Approved with conditions**, **Rejected**, **Blocked**, **Suspended**, **Closed** or **Retired** only with the meaning defined in the lifecycle standard. “Validated” does not mean “approved.” A finding can be closed only when its closure criteria and evidence are recorded.
