# CreditGuard — Model-Risk Portfolio Readiness

**Assessment date:** 1 December 2026  
**Assessment basis:** repository documentation, committed code interfaces, controlled workflow evidence and open integration status.

## Executive assessment

CreditGuard now contains a substantial educational credit-model assessment foundation: controlled data preparation, three fitted candidate pipelines, portable model artifacts, train/validation provenance, independent validation methods, subgroup and sensitivity diagnostics, calibration authorization controls, a serving API and governed monitoring interfaces.

The project's central strength is model-risk reasoning beyond headline accuracy: inspect data and split integrity, assess out-of-sample performance and uncertainty, examine subgroup behaviour, challenge feature dependencies, register limitations and state a conservative model-use disposition.

**Portfolio status: substantial component evidence; full end-to-end integration is not complete. PR #63 remains open at current head `fd14b75893bbeee2464accd37d616a95333d98a8` (repository snapshot: 1 December 2026, 16:10:45 UTC). At that exact head, model training [46688032287](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032287), monitoring simulations [46688032400](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032400), independent validation [46688032279](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032279), DQ/missingness [46688032425](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032425), candidate/fairness diagnostics [46688032679](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032679) and serving API validation [46688032307](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032307) passed. Sidecar/conceptual-challenge run [46688032384](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032384) remains in progress at its conceptual-soundness/explainability step. CreditGuard CI [46688032389](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032389) is also in progress: its reproducibility/tests/data-evidence job passed, while the separate clean-checkout data-to-report job is still running. Full end-to-end acceptance remains pending; component passes do not establish a successful clean-checkout run.

**Model-use disposition: NOT APPROVED FOR REAL LENDING USE.** This is a single-maintainer portfolio case study, not an institutional validation, regulatory approval or production lending system.

## Verification matrix

| Capability | Current position | Evidence and boundary |
|---|---|---|
| Data acquisition and quality | Implemented and exact-head verified; MR-11 exporter control remediated | UCI acquisition, EDA, 21-feature contract, deterministic duplicate-aware split, row-keyed train/validation sidecars and DQ-01 evidence. The larger repeated-group allocation remains an accepted representativeness limitation. MR-11: exporter remediation is merged through PRs #51/#54. Release run 46275575811 regenerated real UCI outputs; artifact 15316430427 (SHA-256 a9f0c17d6d2b762868ba522c0246ad7601cd3d0c6e42f17f1be784080fc6668f) was inspected. The split index contains train/validation rows only; duplicate-group audit has no test rows; all scanned data/report exports reported no test outcome values or test identifiers. Strict attestation remains withheld pending separate reviewer sign-off and disposition of historical copies. |
| Candidate development | Implemented in release; controlled artifacts verified | Logistic Regression, Random Forest and XGBoost were trained under controlled workflow 46134589735 (artifact 15260620104). Clean-process verification 46135028121 (artifact 15260038480) loaded each fitted pipeline and reproduced 6,000 validation predictions per candidate. |
| Independent validation | Core implementation integrated; pipeline runner orchestration under review | PR #11 validation foundation is merged. Exact-head checks include CI 46159379563, independent checks 46159379555, sidecar assessment 46159379571 and group-bootstrap review 46159379686. PR #9 was closed unmerged as superseded by #11. PR #63 includes local-manifest runner and DVC/Make orchestration, but that integration is not yet merged or verified end to end. |
| Candidate comparison and fairness | Integrated in release | PR #48 merged the registered development-candidate comparison and validation-only subgroup diagnostics. It does not select a production champion, approve an operating threshold or certify fairness. |
| Conceptual soundness and effective challenge | Integrated and exact-head verified | PR #58 merged after exact-head CreditGuard CI 46275798388, independent validation 46275798386, candidate/fairness diagnostics 46275798345, group-bootstrap 46275798341 and sidecar/conceptual challenge 46275798494 all passed. Evidence artifact 15315963626 (SHA-256 323a0b56b277df97c6be71b4ede900c742aa8ef019c537931738837a6f30e7f1) records train-only challenger fitting, validation-only scoring and no final-test access. No champion, calibrator, threshold or fairness certification is declared. |
| Calibration governance | Security controls integrated; real calibration blocked | PR #4 and security hardening PR #34 are merged. The trusted-key store is empty and no approved signed handoff exists. No real calibrator or operating threshold has been produced. |
| Serving and monitoring | Serving and monitoring controls integrated; production use disabled | Serving implementation and follow-up checks are merged. Monitoring uses governed batch inputs and simulated scenarios. No approved production champion or serving bundle exists. |
| Findings, risks and model inventory | Registers now populated from current evidence | Model card, inventory, findings register and risk register are documented. Qualitative risk ratings are not regulatory risk grades or institution-approved severity classifications. |
| Consolidated reporting | Evidence report and governance companion documents integrated; automated report generation under review | The validation report consolidates frozen evidence with explicit provenance caveats. Governance companion documents are present on release and were reconciled in merged PRs #60/#61. PR #43 was closed unmerged; its encoded report-builder payload was not adopted. PR #63 contains a maintainable hash-checking Markdown/PDF builder, but the clean-checkout report-generation path remains unverified. |
| Reproducibility | Component workflows partly completed on current head; full clean-checkout not verified | PR #63 remains open at current head `fd14b75893bbeee2464accd37d616a95333d98a8` (repository snapshot: 1 December 2026, 16:10:45 UTC). At that exact head, model training [46688032287](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032287), monitoring simulations [46688032400](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032400), independent validation [46688032279](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032279), DQ/missingness [46688032425](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032425), candidate/fairness diagnostics [46688032679](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032679) and serving API validation [46688032307](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032307) passed. Sidecar/conceptual-challenge run [46688032384](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032384) remains in progress at its conceptual-soundness/explainability step. CreditGuard CI [46688032389](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032389) is also in progress: its reproducibility/tests/data-evidence job passed, while the separate clean-checkout data-to-report job is still running. Full end-to-end acceptance remains pending; component passes do not establish a successful clean-checkout run. No successful fresh-checkout result or DVC remote is yet verified. |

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

- Verify the latest exact-head PR #63 CI, then complete the dependent fresh-checkout data-to-report run: acquisition, EDA, sanitized preparation, training, preflight, core validation, conceptual challenge, candidate/fairness diagnostics and report generation. Inspect cross-component lineage and every output SHA-256 before treating the pipeline as complete.
- Keep the MR-11 export-boundary validators and synthetic regression fixtures in place. Strict untouched-test attestation remains withheld pending independent reviewer sign-off and disposition of historical downstream copies; historical files are not represented as retroactively sanitized.
- Do not claim a shared DVC cache or cross-machine `dvc pull`: no DVC remote is configured.
- Resolve the serving missing-value contract before interpreting missingness stress results.
- Maintain the current findings and risk registers as living records with evidence, owner, severity rationale and closure criteria.
- Keep calibration, thresholds, champion selection, final-test access and production use gated behind explicit owner-controlled authorization.
- Consolidate public branch naming and remove obsolete branch refs with repository administration tools; enable protection for `main` and `release/creditguard-integrated` where appropriate. Preserve historical commit authorship and messages.

## Separate experimental work — draft PR #68

PR #68 proposes a 23-feature Logistic Regression challenger that adds two repayment-history summaries to the 21-feature Logistic Regression comparator. The experiment reports ROC-AUC 0.76159 versus 0.71617, PR-AUC 0.51157 versus 0.49757, Brier 0.13932 versus 0.14569 and log loss 0.44298 versus 0.46815 on the validation partition. Paired duplicate-group bootstrap intervals exclude zero in the favourable direction for all four deltas. Exact-head CI run 46667291712 succeeded on commit a4a3598ce76ec7fa33d39ccddd64c6a4351795c9.

This is a **draft, unmerged research PR**, not an integrated candidate or model version. It does not modify the original 21-feature contract, frozen candidate artifacts, model inventory baseline or candidate selection. It is not independently approved and must not be read as a fourth model in the frozen validation table. Its two engineered features are correlated (0.822), and its validation evidence does not establish out-of-time or external performance, calibration, fairness or lending suitability.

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
- [Independent validation foundation PR](https://github.com/sharanyasharma8/CreditGuard/pull/11)
- [Candidate and fairness integration PR](https://github.com/sharanyasharma8/CreditGuard/pull/48)
- [Conceptual challenge integration PR](https://github.com/sharanyasharma8/CreditGuard/pull/58)
- [PR #63 — current DVC/Make clean-checkout integration proposal (open)](https://github.com/sharanyasharma8/CreditGuard/pull/63)

**Current exact-head evidence — commit `fd14b75893bbeee2464accd37d616a95333d98a8` (status snapshot: 1 December 2026, 16:10:45 UTC):**
- Model training — passed: [run 46688032287](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032287)
- Monitoring simulations — passed: [run 46688032400](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032400)
- Independent validation — passed: [run 46688032279](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032279)
- Candidate/fairness diagnostics — passed: [run 46688032679](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032679)
- DQ/missingness stress — passed: [run 46688032425](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032425)
- Serving API validation — passed: [run 46688032307](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032307)
- Sidecar/conceptual challenge — in progress: [run 46688032384](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032384)
- CreditGuard CI — in progress: [run 46688032389](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032389). The reproducibility/tests/data-evidence job passed; its separate clean-checkout data-to-report job is still running.

Full clean-checkout acceptance is not established. Inspect final provenance/report artifacts and reconcile source, split, artifact, prediction and report hashes before treating the pipeline as complete.

**Historical predecessor-head evidence only — commit `f41e695695cd13a1fde58aaa748cd010011b6939`, not current PR #63 head `a5b23be8ab32bd584585bd61f5489f81a1139f10`:**
- [Earlier CreditGuard CI — failed in Ruff/scoped typing/full unit-suite step; clean-checkout steps skipped](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46281094581)
- [Earlier model-training checks — passed](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46281094702)
- [Earlier independent-validation checks — passed](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46281094557)
- [Earlier sidecar assessment — passed](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46281094493)

Those predecessor-head results do not verify the current PR head. Current-head component and first-job test evidence, plus the active clean-checkout attempt, are recorded above; no full clean-checkout pass is established.
