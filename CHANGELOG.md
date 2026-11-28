# Changelog

## 2026-11-28 — partial integration and evidence-led release documentation

- Data preparation, grouped train/validation sidecars and DQ-01 export, plus the monitoring prototype, are merged into `release/creditguard-integrated` (PRs #7, #12 and #13).
- Training, calibration, independent validation and FastAPI serving still have placeholders on the partial release branch; complete implementations remain on specialist PRs.
- PR #16 standardizes Python 3.11 development CI, direct dependencies, `pip check`, resolved environment capture, data-sidecar/DQ evidence and 30-day artifact retention. Its updated head passed run 46151521047.
- Corrected controlled training run 46134589735 and clean-process verifier 46135028121 verify standalone model loading and validation prediction reproduction; full MLflow tracking-store replay remains unverified.
- Updated training artifact review, README, architecture, local runbook, weighted completion scorecard and solo-project audit.
- Current verified engineering score: **45/100**. The 90% gate is not met.

This is not a full release. No real calibration, champion selection, final-test result, serving approval or live monitoring is claimed.

## Historical baseline

The original repository began as an acquisition/EDA and scaffold baseline. The current engineering work is split between a partial integration branch and specialist PRs; historical commits remain in Git history.
