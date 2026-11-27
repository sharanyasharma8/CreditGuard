# Model Monitoring Plan

Status: planned. No production model, prediction log or monitoring job exists yet.

There is no genuine production traffic in this educational project. All generated monitoring examples must be labelled simulated.

| Area | Metric | Initial frequency | Initial convention | Status |
|---|---|---|---|---|
| Input distribution | PSI per input feature | Weekly | Amber >= 0.10; red >= 0.25 | Provisional |
| Model score | PSI of score | Weekly | Amber >= 0.10; red >= 0.25 | Provisional |
| Input quality | Missing/out-of-range share | Daily | Amber > 1%; red > 5% | Provisional |
| Predicted default rate | Relative change from reference | Weekly | Amber > 15%; red > 30% | Provisional |
| Discrimination | ROC-AUC drop after labels arrive | Monthly | Amber 0.02; red 0.04 | Provisional |
| Calibration | Calibration slope | Monthly after label delay | Amber outside 0.85–1.15; red outside 0.70–1.30 | Provisional |
| Subgroup performance | TPR gap increase | Quarterly | Amber 0.03; red 0.06 | Provisional |
| API operations | Error rate and p95 latency | Continuous | See monitoring thresholds configuration | Provisional |

These are starting conventions, not universal statistical laws. Justify thresholds with validation evidence before production-like interpretation.

Amber: investigate, document and monitor. Red: notify the designated owner, assess restrictions and consider revalidation. Revalidation triggers include a red alert, intended-use change, input-feature change or 12 months since last validation.

Performance and calibration require outcomes. Do not imply simulated labels are real. Operational owners, escalation contacts and retention rules must be agreed before implementation.
