# Changelog

## 2026-11-28 — partial integration and evidence-led release documentation

- Data preparation, grouped train/validation sidecars and DQ-01 export, plus the monitoring prototype, are merged into `release/creditguard-integrated` (PRs #7, #12 and #13).
- Training, calibration, independent validation and FastAPI serving still have placeholders on the partial release branch; complete implementations remain on specialist PRs.
- PR #16 was merged into `release/creditguard-integrated` at `63e7809`. It standardizes Python 3.11 development CI, direct dependencies, `pip check`, resolved environment capture, data-sidecar/DQ evidence and 30-day artifact retention. PR CI 46151521047 and post-merge release CI 46154681904 both passed.
- Corrected controlled training run 46134589735 and clean-process verifier 46135028121 verify standalone model loading and validation prediction reproduction; full MLflow tracking-store replay remains unverified.
- PR #14 was merged into the model-development evidence branch at `e78a626` after report-integrity check 46153932784 passed. Updated training artifact review, README, architecture, local runbook, weighted completion scorecard, environment/CI matrix, solo-project audit and final release checklist.
- PR #17 was merged into `main` at `d373785`; its post-merge CI 46154822420 passed. PR #18 was closed without merging; its neutral standards and scaffold-test requirements were incorporated into PR #17. PR #23 final reconciliation merged at `fc52b6a`; post-merge main CI 46155860027 passed Ruff and 12 tests. The solo-project audit preserves workflow-authored provenance and notes that historical content remains in Git history.
- PR #10 current head `ebcacb9` passed general CI 46155570850 and serving validation 46155570691. The corrected controlled artifact 15260620104 was hash-verified and all three fitted pipelines passed API/offline probability parity tests; the separate Docker demo passed using a synthetic fixture. Its identity calibration is test-only, not real approval.
- Current verified engineering score: **50/100**. The serving score now credits corrected model-load/API parity separately from the synthetic Docker smoke; no real calibration approval is implied. The 90% gate is not met.

This is not a full release. No real calibration, champion selection, final-test result, serving approval or live monitoring is claimed.

## Historical baseline

The original repository began as an acquisition/EDA and scaffold baseline. The current engineering work is split between a partial integration branch and specialist PRs; historical commits remain in Git history.
