# CreditGuard — Model-Risk Portfolio Readiness

**Assessment date:** 29 November 2026  
**Assessment basis:** repository documentation, committed code interfaces, controlled workflow evidence and open integration status.

## Executive assessment

CreditGuard now contains a substantial educational credit-model assessment foundation: controlled data preparation, three fitted candidate pipelines, portable model artifacts, train/validation provenance, independent validation methods, subgroup and sensitivity diagnostics, calibration authorization controls, a serving API and governed monitoring interfaces.

The project is relevant to an entry-level Model Risk Management role because it demonstrates how to challenge a predictive model beyond its headline accuracy: inspect data and split integrity, assess out-of-sample performance and uncertainty, examine subgroup behaviour, challenge feature dependencies, register limitations and state a conservative model-use disposition.

**Portfolio status: strong component evidence; full end-to-end integration is not complete. PR #42's latest recorded clean-checkout attempt failed at the training stage. The release branch itself does not yet include that pipeline integration.**

**Model-use disposition: NOT APPROVED FOR REAL LENDING USE.** This is an educational case study, not an American Express model, institutional validation, regulatory approval or production lending system.

## Verification matrix

| Capability | Current position | Evidence and boundary |
|---|---|---|
| Data acquisition and quality | Implemented and exact-head verified; MR-11 exporter control remediated | UCI acquisition, EDA, 21-feature contract, deterministic duplicate-aware split, row-keyed train/validation sidecars and DQ-01 evidence. The larger repeated-group allocation remains an accepted representativeness limitation. MR-11: exporter remediation is merged through PRs #51/#54. Release run 46275575811 regenerated real UCI outputs; artifact 15316430427 (SHA-256 a9f0c17d6d2b762868ba522c0246ad7601cd3d0c6e42f17f1be784080fc6668f) was inspected. The split index contains train/validation rows only; duplicate-group audit has no test rows; all scanned data/report exports reported no test outcome values or test identifiers. Strict attestation remains withheld pending separate reviewer sign-off and disposition of historical copies. |
| Candidate development | Implemented in release; controlled artifacts verified | Logistic Regression, Random Forest and XGBoost were trained under controlled workflow 46134589735 (artifact 15260620104). Clean-process verification 46135028121 (artifact 15260038480) loaded each fitted pipeline and reproduced 6,000 validation predictions per candidate. |
| Independent validation | Core implementation integrated; further runner integration under review | PR #11 validation foundation is merged. Exact-head checks include CI 46159379563, independent checks 46159379555, sidecar assessment 46159379571 and group-bootstrap review 46159379686. PR #9 is a separate manifest/runner follow-up targeting main and is not part of the release baseline. |
| Candidate comparison and fairness | Integrated in release | PR #48 merged the registered development-candidate comparison and validation-only subgroup diagnostics. It does not select a production champion, approve an operating threshold or certify fairness. |
| Conceptual soundness and effective challenge | Integrated and exact-head verified | PR #58 merged after exact-head CreditGuard CI 46275798388, independent validation 46275798386, candidate/fairness diagnostics 46275798345, group-bootstrap 46275798341 and sidecar/conceptual challenge 46275798494 all passed. Evidence artifact 15315963626 (SHA-256 323a0b56b277df97c6be71b4ede900c742aa8ef019c537931738837a6f30e7f1) records train-only challenger fitting, validation-only scoring and no final-test access. No champion, calibrator, threshold or fairness certification is declared. |
| Calibration governance | Security controls integrated; real calibration blocked | PR #4 and security hardening PR #34 are merged. The trusted-key store is empty and no approved signed handoff exists. No real calibrator or operating threshold has been produced. |
| Serving and monitoring | Serving and monitoring controls integrated; production use disabled | Serving implementation and follow-up checks are merged. Monitoring uses governed batch inputs and simulated scenarios. No approved production champion or serving bundle exists. |
| Findings, risks and model inventory | Registers now populated from current evidence | Model card, inventory, findings register and risk register are documented. Qualitative risk ratings are not regulatory risk grades or institution-approved severity classifications. |
| Consolidated reporting | Evidence report documented; automated integration still under review | The validation report now consolidates existing frozen evidence with explicit provenance caveats. PR #43's opaque report-builder payload was not adopted. PR #42's maintainable report-builder/DVC workflow remains open and the fresh-checkout training lifecycle has not passed. |
| Reproducibility | Component CI is green; clean-checkout lifecycle pending | PR #42's regular CI job passed Ruff, scoped mypy, tests/coverage, serving-container build, DVC acquisition/EDA/preparation and preflight on head 96496d6. The dependent clean-checkout integration job 141348986602 in run 46263297692 **failed** after approximately 29 minutes when `make train` returned exit status 2. The pytest traceback exposes the failed command but not the captured subprocess diagnostic, so the underlying cause is undetermined. Evidence artifact 15312506836 was uploaded. No DVC remote is configured. |

## Quantitative validation snapshot

The frozen raw validation results are:

| Candidate | ROC-AUC | Group-bootstrap 95% CI | PR-AUC | Brier |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.7162 | 0.6979–0.7342 | 0.4976 | 0.1457 |
| Random Forest | 0.7836 | 0.7681–0.7982 | 0.5504 | 0.1345 |
| XGBoost | 0.7884 | 0.7732–0.8027 | 0.5567 | 0.1332 |

These values are raw and uncalibrated. The original metric calculation is preserved from historical frozen validation review; the corrected-artifact refresh verified matching prediction, label and split hashes but did not claim to recalculate those metrics. Group-bootstrap confidence intervals use 1,000 duplicate-group resamples with seed 42.

The Random Forest training-versus-held-out-CV ROC-AUC gap is 0.1422 across five folds. This is a generalisation-risk signal; its cause is not established. The 17 size-three/four repeated-feature groups (55 rows) were allocated to training. This is an accepted representativeness limitation, not observed cross-split leakage.

## Material limitations and approval gates

1. The source is historical and geographically specific, with no suitable observation timestamp for out-of-time validation.
2. The group-size distribution differs across partitions; the impact on model performance has not been measured.
3. Subgroup results are descriptive. The smallest MARRIAGE category contains 91 observations, and subgroup bootstrap intervals do not preserve duplicate clusters.
4. Group-bootstrap intervals are not uniformly wider than row-bootstrap intervals; the small number of repeated pairs limits dependence conclusions.
5. Missingness stress is blocked until the serving missing-value policy is defined and tested.
6. Probabilities remain raw and uncalibrated. There is no approved calibrator, operating threshold, risk band or production champion.
7. The final-test partition has not been evaluated. No row-level test records or final-test performance metrics were used; aggregate test outcome-summary metadata and test row identifiers were present in upstream exports and redacted from the distributable evidence copy. Strict untouched-test attestation remains withheld under MR-11.
8. The full fresh-checkout chain from acquisition through training, independent validation and governance report generation has not yet passed as one integrated run.

## Required next steps

- Correct and independently verify the upstream split/data-quality exporters under MR-11; demonstrate prohibited test metadata is rejected using synthetic regression fixtures without opening final-test outcomes.
- Diagnose the `make train` failure in clean-checkout run 46263297692, then rerun and inspect the complete data-to-report workflow.
- Complete the consolidated report-builder integration and ensure its outputs bind to exact source, split, model, validation and report hashes.
- Resolve the serving missing-value contract before interpreting missingness stress results.
- Maintain the current findings and risk registers as living records with evidence, owner, severity rationale and closure criteria.
- Keep calibration, thresholds, champion selection, final-test access and production use gated behind explicit owner-controlled authorization.
- Consolidate public branch and PR naming around the actual project disciplines; retain the historical audit trail without changing commit authorship.

## Reviewer interpretation

A reviewer should be able to distinguish four states throughout the repository:

- **Verified:** a named artifact, workflow or test passed on an identified revision.
- **Integrated:** the reviewed implementation is present on the release branch.
- **In review:** work exists on an open pull request or component branch.
- **Not run / blocked:** an approval, input contract or evidence prerequisite remains outstanding.

These states are intentionally not collapsed into a single percentage. A green component workflow is not proof of full-system integration, and a validation pass is not a model-use approval.

## Evidence links

- [Controlled candidate training](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46134589735)
- [Clean-process artifact verification](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46135028121)
- [Independent validation CI](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46159379563)
- [Independent validation checks](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46159379555)
- [Train/validation sidecar assessment](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46159379571)
- [Duplicate-group bootstrap review](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46159379686)
- [Candidate and fairness diagnostics PR](https://github.com/sharanyasharma8/CreditGuard/pull/38)
- [Conceptual challenge PR](https://github.com/sharanyasharma8/CreditGuard/pull/45)
- [Governance/report generation PR](https://github.com/sharanyasharma8/CreditGuard/pull/43)
- [Reproducibility pipeline PR](https://github.com/sharanyasharma8/CreditGuard/pull/42)
