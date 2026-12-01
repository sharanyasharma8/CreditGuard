# CreditGuard — Model Risk Capability Map

## Purpose

This document maps the model-assessment capabilities demonstrated by CreditGuard to the implementation and evidence available in the repository. It describes project evidence and its limits; it is not a claim of formal regulatory compliance, institutional validation or approval for lending use.

## Capability map

| Capability | CreditGuard evidence | Boundary and interpretation |
|---|---|---|
| Data quality and lineage | Source audit, canonical 21-feature contract, deterministic duplicate-aware partitions, row-keyed train/validation sidecars and hash-bound manifests | The source is a historical Taiwan cohort from 2005. It does not support out-of-time validation. |
| Model development | Logistic Regression, Random Forest and XGBoost pipelines; group-aware cross-validation; fold-local preprocessing; portable fitted artifacts | Candidate development does not establish a production champion. |
| Quantitative assessment | ROC-AUC, PR-AUC, Brier score, log loss, confidence intervals, train-versus-held-out-CV analysis and provenance checks | The published raw metrics are frozen historical calculations; later artifact refreshes verified lineage rather than recalculating those metrics. |
| Conceptual soundness and effective challenge | Repayment-direction probes, grouped permutation, partial dependence, training-only ablations, bounded sensitivity and a separately scoped statsmodels comparator | These are diagnostic analyses, not causal evidence or external institutional review. |
| Subgroup risk | Descriptive analysis using separate SEX and MARRIAGE sidecars and age bands, with small-sample flags | The results are descriptive and do not constitute threshold-based fairness certification. |
| Governance | Model card, model inventory, findings register, risk register, model-use restrictions and calibration authorization controls | Project-level qualitative ratings are not formal institutional risk grades. |
| Serving and monitoring | Typed API, artifact-integrity checks, fail-closed readiness, governed batch inputs and simulated drift scenarios | There is no approved production model bundle. Monitoring simulations are not production evidence. |
| Reporting and traceability | Validation report, evidence artifacts, source revisions, hashes and documented limitations | The reports are portfolio evidence, not records of a real model committee decision. |

## Quantitative evidence snapshot

The frozen, raw validation results are:

| Candidate | ROC-AUC | Group-bootstrap 95% CI | PR-AUC | Brier |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.7162 | 0.6979–0.7342 | 0.4976 | 0.1457 |
| Random Forest | 0.7836 | 0.7681–0.7982 | 0.5504 | 0.1345 |
| XGBoost | 0.7884 | 0.7732–0.8027 | 0.5567 | 0.1332 |

The Random Forest training-versus-held-out-CV ROC-AUC gap is 0.1422. Its cause has not been established. This is a material generalisation signal that should remain visible in any candidate discussion.

The repayment-status ablation challenge found validation AUC reductions of 0.0433–0.0625 across candidate models when the PAY_1–PAY_6 group was removed. This indicates predictive dependence in the evaluated data and split; it does not establish causality, data leakage or universal appropriateness.

## What the project does not establish

- External institutional independence or formal regulatory validation.
- Present-day or out-of-time model performance.
- Fairness certification or approval of a decision threshold.
- An approved calibrator, production champion or lending-use decision.
- Evaluation of the reserved final-test partition.
- Generalisation to another country, institution or current customer population.

## Model-use disposition

**NOT APPROVED FOR REAL LENDING USE.**

CreditGuard is a single-maintainer portfolio case study using public historical data. Its validation and governance controls illustrate model-risk reasoning, but a component workflow passing does not establish model-use approval.

## Further reading

- [System architecture](PROJECT_ARCHITECTURE.md)
- [Validation report](../reports/validation_report.md)
- [Conceptual challenge evidence](../reports/conceptual_challenge_integration.md)
- [Validation methodology](VALIDATION_METHODOLOGY.md)
- [Release readiness scorecard](RELEASE_READINESS_SCORECARD.md)


## Separate experimental work — draft PR #68

A draft feature-engineering challenger adds two repayment-history summaries to a Logistic Regression comparison, producing a **23-feature experimental design**. The experiment reports validation metric improvements over its 21-feature Logistic Regression comparator and paired group-bootstrap intervals excluding zero for the four reported metric differences. Its exact-head CI run 46667291712 succeeded on commit a4a3598ce76ec7fa33d39ccddd64c6a4351795c9.

This is an unmerged draft PR, not part of the integrated model inventory, fitted three-candidate artifact, canonical 21-feature contract or production-candidate selection. The 23-feature result is not included in the frozen baseline metrics above and does not establish current-population suitability, calibration, fairness, external generalisation or a champion decision.


## Reproducibility and change status (1 December 2026)

The current release branch contains component-level data, training, validation, challenge and monitoring evidence. It does not yet contain a verified full clean-checkout data-to-report run. PR #63 remains open at current head `fd14b75893bbeee2464accd37d616a95333d98a8` (repository snapshot: 1 December 2026, 16:10:45 UTC). At that exact head, model training [46688032287](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032287), monitoring simulations [46688032400](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032400), independent validation [46688032279](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032279), DQ/missingness [46688032425](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032425), candidate/fairness diagnostics [46688032679](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032679) and serving API validation [46688032307](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032307) passed. Sidecar/conceptual-challenge run [46688032384](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032384) remains in progress at its conceptual-soundness/explainability step. CreditGuard CI [46688032389](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032389) is also in progress: its reproducibility/tests/data-evidence job passed, while the separate clean-checkout data-to-report job is still running. Full end-to-end acceptance remains pending; component passes do not establish a successful clean-checkout run. The end-to-end integration therefore remains **under review / not verified**.

Draft PR #68 is a separate 23-feature Logistic Regression feature-engineering challenger. Its exact-head CI run 46667291712 succeeded on commit `a4a3598ce76ec7fa33d39ccddd64c6a4351795c9`, but the experiment remains unmerged and outside the integrated 21-feature baseline, model inventory candidate set and frozen three-model results.

The governance package contains lifecycle, change-control and monitoring standards plus reusable templates. It is proposed project governance, not evidence that named roles, independent institutional reviewers, approval authorities or live monitoring operations exist.
