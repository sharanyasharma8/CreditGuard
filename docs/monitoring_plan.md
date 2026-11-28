# CreditGuard Monitoring Plan

**Current state:** Design only. There is no approved production deployment or live telemetry. This plan becomes operational only after separate model, calibration, threshold, security and deployment approvals.

## Monitoring objectives and data contract

Monitor input quality and schema validity, feature and score drift, outcome performance, calibration, subgroup outcomes, operational availability and model/data version integrity. Each monitoring record must identify a UTC observation window, data source, model version, feature schema version, calibration/threshold version and population coverage. Sensitive subgroup fields must be access-controlled and used only under approved fair-lending/privacy governance.

## Frequency and responsibility

| Control | Frequency after approval | Owner role | Minimum evidence |
|---|---|---|---|
| API health, readiness, 4xx/5xx, p95 latency | Continuous collection; daily review | Serving operations | Metrics export, availability record, incident/ticket IDs |
| Input schema, missing/invalid/rejection share | Daily | Data operations / serving | Row counts, reject reasons, slice coverage, feature schema version |
| Feature distribution and PSI | Weekly | Model monitoring owner | Reference/current distribution, bins, PSI by feature and population |
| Prediction distribution/default-score rate | Weekly | Model owner | Score quantiles, predicted default share, version and population |
| Outcome ROC-AUC/PR-AUC/Brier/log loss | Monthly when mature labels are available; otherwise mark unavailable | Independent monitoring / validation | Cohort definition, matured outcomes, confidence intervals |
| Calibration slope/intercept, reliability, prevalence gap | Monthly/quarterly depending on label maturity | Calibration owner | Recalibration analysis; separate approval before change |
| Subgroup coverage, AUC/Brier and threshold-based error gaps | Monthly/quarterly | Fair-lending/compliance + validation | Group sample sizes, intervals, privacy checks, approved threshold |
| Model, feature and calibration manifest drift | On every release and daily integrity check | Model operations | SHA-256 manifest, artifact registry, release approval record |
| Independent review and inventory refresh | Quarterly and on material change | Model-risk approver | Findings closure, change log, annual/periodic review |

## Provisional trigger catalogue

The repository's existing monitoring configuration is marked `provisional`; values below are operational simulation starting conventions only, not model-risk acceptance criteria or approved production alert limits.

| Measure | Amber trigger | Red trigger | Qualification |
|---|---:|---:|---|
| PSI | >= 0.10 | >= 0.25 | Feature/score drift investigation; calculate from stable reference bins |
| Missing / out-of-range share | > 1% | > 5% | Measure rejection and population coverage; do not silently impute |
| Predicted default rate relative change | > 15% | > 30% | Compare with a stable approved baseline |
| ROC-AUC decline | > 0.02 | > 0.04 | Only with matured valid labels and cohort comparability |
| Calibration slope | Outside [0.85, 1.15] | Outside [0.70, 1.30] | Recalibration requires independent approval; red indicates immediate review |
| API error rate | > 1% | > 5% | Service-level operational screen only |
| API p95 latency | > 300 ms | > 1000 ms | Must be replaced with approved SLO after load testing |

## Escalation and action

Amber: open monitoring case, verify data pipeline and denominator, compare with relevant population segments, notify model owner and monitoring owner, and document resolution. Red: stop automated use / disable the affected model or decision path under an approved fallback procedure, notify model-risk and compliance, preserve all inputs/artifacts/metrics, and begin incident review. Do not change thresholds, recalibrate, retrain, or introduce imputation as an automatic response.

Material changes to population, feature definitions, transformations, data vendor, model artifact, calibration, threshold, risk band, API schema or monitoring rules require documented impact analysis, revalidation proportional to risk, owner approvals and a new inventory version.

## Current implementation caveat

The serving API has Prometheus metrics and a synthetic governed-batch monitoring compatibility test, but no live production telemetry, alert routing or demonstrated end-to-end monitoring operation. The plan is therefore prospective. Thresholds must be approved before activation.
