# CreditGuard

**Evidence-led model-risk assessment of credit-default prediction models.**

CreditGuard is a single-owner educational portfolio project examining how credit-risk models should be developed, independently challenged, assessed and governed. It uses the public UCI *Default of Credit Card Clients* dataset (Taiwan, 2005) to demonstrate a model-risk review process—not simply a model-training exercise.

This project is designed to showcase skills relevant to model risk management: data and feature controls, model development, independent performance assessment, uncertainty analysis, conceptual challenge, subgroup diagnostics, model-risk findings, reproducibility and clear communication of limitations.

> **Scope and independence:** CreditGuard is an independently maintained educational case study built from public data. It does not use private customer records or represent an institution's model, validation function or lending policy. It is not a production lending system, formal regulatory validation or an institutional second-line opinion. The project demonstrates challenge through separated code, evidence and review controls, without claiming external institutional independence.

> **Repository navigation:** GitHub's default branch is `main`; the fuller integrated implementation baseline is `release/creditguard-integrated`. These branches have diverged and should not be treated as identical snapshots. Use the release branch to inspect the current integrated application components and this README on either branch as the portfolio entry point. Open pull requests and component branches are not represented as merged release functionality.

## Project at a glance

| Item | Scope |
|---|---|
| Dataset | UCI Default of Credit Card Clients; 30,000 historical observations |
| Predictive inputs | 21 ordered model features; source ID is lineage-only |
| Protected attributes | SEX and MARRIAGE retained outside the scoring matrix for descriptive subgroup analysis |
| Development candidates | Logistic Regression, Random Forest and XGBoost |
| Split | 18,000 training / 6,000 validation / 6,000 reserved test |
| Core controls | Group-aware splitting and cross-validation, fold-local preprocessing, artifact manifests, row-keyed sidecars and checksum verification |
| Current use disposition | **Not approved for real lending use** |

## What the project demonstrates

| Model-risk capability | Evidence in the repository |
|---|---|
| Data quality and lineage | Source audit, documented 21-feature contract, deterministic duplicate-aware splitting, row-keyed train/validation sidecars and DQ-01 review |
| Model development | Three candidate pipelines, group-aware cross-validation, training-fold preprocessing and portable fitted artifacts |
| Independent performance assessment | Frozen validation predictions, ROC-AUC, PR-AUC, Brier score, confidence intervals and provenance checks |
| Effective challenge | Duplicate-group uncertainty analysis, grouped permutation, partial dependence and bounded input sensitivity are in the release evidence; the separately scoped statsmodels challenger and extended analysis are integrated through PR #58, with exact-head evidence in artifact 15315963626 |
| Fairness and subgroup risk | Descriptive SEX, MARRIAGE and age-band analysis, small-sample flags and separate candidate/fairness diagnostics |
| Model governance | Model card, model inventory, findings register, risk register, approval boundaries and evidence-linked reporting |
| Reproducibility | Pinned artifact identities, SHA-256 manifests, clean-process model loading and CI-backed data/validation workflows |

## Frozen validation performance snapshot

The table below reports the raw, uncalibrated validation results for the three controlled candidate artifacts. Group-bootstrap intervals use 1,000 duplicate-group resamples with seed 42.

| Candidate | ROC-AUC | Group-bootstrap 95% CI | PR-AUC | Brier |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.7162 | 0.6979–0.7342 | 0.4976 | 0.1457 |
| Random Forest | 0.7836 | 0.7681–0.7982 | 0.5504 | 0.1345 |
| XGBoost | 0.7884 | 0.7732–0.8027 | 0.5567 | 0.1332 |

These are descriptive results, not a production ranking or approval. The original raw-metric calculation is preserved from the historical frozen validation review; the later independent refresh verified that the corrected model artifact, validation predictions, labels and split-membership hashes matched the reviewed evidence. That refresh did not claim to recompute the original raw metrics. The group-bootstrap interval-width comparison is also retained as a sensitivity assessment: group-based intervals were not uniformly wider than row-bootstrap intervals.

## Key assessment conclusions

- XGBoost has the highest raw validation ROC-AUC and PR-AUC in this snapshot; Random Forest is close.
- A separate registered candidate-assessment workstream identifies Random Forest as a **development candidate** under its documented simplicity rule. This is not a production champion decision.
- The validation partition contains 6,000 observations, including 1,327 defaults (22.12%).
- The Random Forest training-versus-held-out-CV gap is a material generalisation signal (mean ROC-AUC gap 0.1422 across five folds); its cause has not been established.
- All larger repeated-feature groups in the reviewed split were assigned to training. This is a documented representativeness limitation, not observed cross-split leakage.
- Subgroup results are descriptive and threshold-free. Small groups and record-bootstrap intervals limit fairness conclusions.
- Missingness stress is blocked pending a defined serving missing-value policy. Calibration fitting, operating-threshold selection, champion approval and final-test evaluation have not been performed.

## Model-use decision

**Not approved for real lending use.** CreditGuard has no approved calibrator, operating threshold or production champion. No row-level final-test records or final-test performance metrics were used. However, aggregate final-test outcome-summary metadata and test row identifiers were present in upstream split/data-quality exports and were redacted from the distributable governance evidence copy. Original source hashes are retained. The upstream split/EDA exporters were corrected in merged PRs #51 and #54. Release CI run 46275575811 regenerated the real UCI exports and passed the boundary scan; uploaded artifact 15316430427 (SHA-256 a9f0c17d6d2b762868ba522c0246ad7601cd3d0c6e42f17f1be784080fc6668f) was inspected. It contained train/validation-only split-index rows, no test rows in the duplicate-group audit, and no test outcome values or identifiers in the boundary-scanned data/report exports. The strict untouched-test attestation remains withheld pending independent reviewer sign-off and disposition of historical downstream copies (MR-11). The dataset is historical and geographically specific, has no suitable observation timestamp for out-of-time validation, and cannot establish present-day or institution-specific performance.

## Source baseline

This branch is the integrated implementation baseline for the data, candidate-development, validation, calibration-security, serving and monitoring components. Candidate/fairness diagnostics (PR #48), statistical monitoring diagnostics (PR #50), exporter controls (PR #51/#54) and conceptual-challenge work (PR #58) are integrated. PR #63 is an open integration change that adds the DVC/Make acquisition-to-report lifecycle and local evidence validation against this release. On an earlier PR head, CI run 46282447128 reproduced a validator false positive: the prepared-boundary summary was scanned as an export and its boolean scan-result fields were misclassified as data identifiers. The current PR implementation accepts only those exact scan-result fields when they are JSON boolean false, scans all evidence directories, and includes regression coverage. The full clean-checkout lifecycle is not yet verified on the current head.

## Repository map

- [System architecture](docs/PROJECT_ARCHITECTURE.md) — component boundaries and end-to-end lifecycle.
- [Validation methodology](docs/VALIDATION_METHODOLOGY.md) — assessment scope, evidence boundaries and limitations.

- [Integrated implementation baseline](https://github.com/sharanyasharma8/CreditGuard/tree/release/creditguard-integrated)
- [System architecture and integration status](https://github.com/sharanyasharma8/CreditGuard/blob/release/creditguard-integrated/docs/PROJECT_ARCHITECTURE.md)
- [Independent validation report](https://github.com/sharanyasharma8/CreditGuard/blob/release/creditguard-integrated/reports/validation_report.md)
- [Independent validation evidence refresh](https://github.com/sharanyasharma8/CreditGuard/blob/release/creditguard-integrated/reports/current_artifact_validation_refresh.md)
- [Model card](https://github.com/sharanyasharma8/CreditGuard/blob/release/creditguard-integrated/docs/model_card.md)
- [Model inventory](https://github.com/sharanyasharma8/CreditGuard/blob/release/creditguard-integrated/docs/model_inventory.yaml)
- [Findings register](https://github.com/sharanyasharma8/CreditGuard/blob/release/creditguard-integrated/docs/findings_register.csv)
- [Risk register](https://github.com/sharanyasharma8/CreditGuard/blob/release/creditguard-integrated/docs/risk_register.csv)
- [Validation methodology](https://github.com/sharanyasharma8/CreditGuard/blob/release/creditguard-integrated/docs/VALIDATION_METHODOLOGY.md)
- [Assumptions and limitations](https://github.com/sharanyasharma8/CreditGuard/blob/release/creditguard-integrated/docs/assumptions_and_limitations.md)

## Reproducibility and release status

The integrated release branch contains the principal data, development, validation, calibration-security, serving and monitoring components. The DVC/Make orchestration and consolidated report builder are under review in PR #63 and are not yet part of the release branch. Component checks do not establish that the complete acquisition-to-report lifecycle passes from a fresh checkout. PR #63 has reproduced and repaired the prepared-boundary self-scan false positive; the exact-head clean-checkout result remains a release gate. No DVC remote is configured, so reproducibility claims are limited to the local CI cache and runner environment. See the [release status assessment](https://github.com/sharanyasharma8/CreditGuard/blob/release/creditguard-integrated/docs/RELEASE_READINESS_SCORECARD.md).

The project intentionally distinguishes verified implementation, historical evidence, pending integration and owner-controlled approval. It does not turn a successful test run into a model-use approval.
