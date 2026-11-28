# Changelog

## 2026-11-28 — partial integration and evidence-led release documentation

- Data preparation, grouped train/validation sidecars and DQ-01 export, plus the monitoring prototype, are merged into `release/creditguard-integrated` (PRs #7, #12 and #13).
- Training, calibration, independent validation and FastAPI serving still have placeholders on the partial release branch; complete implementations remain on specialist PRs.
- PR #16 was merged into `release/creditguard-integrated` at `63e7809`. It standardizes Python 3.11 development CI, direct dependencies, `pip check`, resolved environment capture, data-sidecar/DQ evidence and 30-day artifact retention. PR CI 46151521047 passed; the post-merge release run 46154017681 is pending.
- Corrected controlled training run 46134589735 and clean-process verifier 46135028121 verify standalone model loading and validation prediction reproduction; full MLflow tracking-store replay remains unverified.
- PR #14 was merged into the model-development evidence branch at `e78a626` after report-integrity check 46153932784 passed. Updated training artifact review, README, architecture, local runbook, weighted completion scorecard, environment/CI matrix and solo-project audit.
- Current verified engineering score: **45/100**. PR #16 post-merge CI passed on `63e7809`; the score was reduced after the newest PR #10 head failed dependency and serving-helper checks. The 90% gate is not met.

This is not a full release. No real calibration, champion selection, final-test result, serving approval or live monitoring is claimed.

## Historical baseline

The original repository began as an acquisition/EDA and scaffold baseline. The current engineering work is split between a partial integration branch and specialist PRs; historical commits remain in Git history.
