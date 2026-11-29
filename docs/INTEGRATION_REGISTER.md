# CreditGuard integration register

**Last reviewed:** 29 November 2026  
**Canonical release:** `release/creditguard-integrated` @ `5d4e37ac82b4b46651bd14ad5b9a340d0139b0f1`  
**Purpose:** Record what is integrated, what is verified only on a separate component head, and what is safe to recommend for integration.

This register is a repository-state snapshot, not a model approval or final validation report. Workflow status refers to the exact SHA listed in each row.

## Executive state

The project has a substantial integrated data/model-development foundation and several valuable component workstreams. It is **not yet a complete clean-checkout model-risk assessment lifecycle**.

The highest-value gaps are: a reusable independent-validation input contract; exact-head verification and evidence generation for the conceptual challenge; current, traceable governance reporting; and an end-to-end orchestration path that really runs validation and reporting.

## Component register

| Component | Current ref | Exact head | Verification | Integration decision |
|---|---|---|---|---|
| Integrated foundation | `release/creditguard-integrated` | `5d4e37ac82b4b46651bd14ad5b9a340d0139b0f1` | Release foundation includes data acquisition/preparation, candidate development, guarded calibration and simulated monitoring | Canonical base; retain |
| Candidate selection/fairness | [PR #38](https://github.com/sharanyasharma8/CreditGuard/pull/38) | Latest: `4c2ebb94a268756e33333157b002d551479e2f55`; previous: `dd4b459daf1b6f4e1bf6b12bfaf8592d315fa144` | Previous head `dd4b459` passed four workflows. Latest head adds subgroup calibration, AGE ablation and local-input mode. All four exact-head checks passed: [candidate/fairness diagnostics](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46255815084), [independent validation checks](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46255815101), [CreditGuard CI](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46255815105) and [sidecar assessment](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46255815135). Current diagnostics artifact: `15307488361`. The report committed in the PR still has older provenance and internal labels; update it before merge. | Implementation and exact-head checks are verified; hold merge until report/manifest are regenerated from artifact `15307488361`, public account labels are removed and the updated diff is reviewed |
| Independent validation | [feature/core-independent-validation](https://github.com/sharanyasharma8/CreditGuard/tree/feature/core-independent-validation) | `f6110a1c38479a4f7fd376ef70626dcfd7a29b1d` | No workflow run found for this exact head. The runner consumes pinned training/sidecar artifact IDs and digests. | Hold; run exact-head checks and agree a reusable local-input interface |
| Conceptual challenge | [phase2/conceptual-challenge](https://github.com/sharanyasharma8/CreditGuard/tree/phase2/conceptual-challenge) | `0e45bd4fb1b041d5274cd2fe15a8bdc8ffd654f6` | No workflow run found for this exact head. Runner and tests exist; generated evidence needs exact-head verification. | Hold; run tests/workflow and produce summary/provenance/tables/figures |
| Governance/report generation | [PR #43](https://github.com/sharanyasharma8/CreditGuard/pull/43) | `7981b131320918a0412740671f9df2453e9719ab` | [CI run 46192154608](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46192154608) failed at lint; test and downstream evidence steps were skipped. Report and manifest cite outdated candidate/fairness evidence. | Hold; fix lint, refresh all inputs and provenance, refactor opaque source wrapper, then rerun report tests |
| Reproducibility | [PR #42](https://github.com/sharanyasharma8/CreditGuard/pull/42) | Latest: `8824e6ba27370972e0b6ce438c8b85c9a3b28a89`; previous failed head: `cb915b01dccce8afc91e02a9269423e29bf528c9` | Latest [CI run 46255741439](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46255741439) failed in the combined lint/typecheck/test/coverage gate. Docker, DVC, preflight, notebook and optional clean-checkout stages were skipped. | Hold; resolve the current lint/typecheck/test/coverage gate failure, rerun exact-head CI, then verify Docker, DVC stages, preflight and clean-checkout behavior |
| Serving verification | [PR #44](https://github.com/sharanyasharma8/CreditGuard/pull/44) | `90971ffbde1f888ff3f2edcd8b44fe6d1cf90ab7` | [Serving API workflow](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46217816715), [compatibility workflow](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46217812109) and [general CI](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46217816639) passed on exact head. API suite: 89 passed, 3 skipped; general CI: 493 passed, 3 skipped. | Review and consider integration after MRMG priorities; supporting component only |

## Cross-component dependencies

1. Candidate/fairness and independent-validation evidence depend on the same frozen training artifact, validation sidecars, split manifests and feature contract.
2. Conceptual challenge consumes approved train/validation model artifacts and must emit a stable summary and provenance schema.
3. Governance reporting must consume only verified outputs from the exact source heads/artifacts. It must never reconstruct or invent metrics.
4. Reproducibility orchestration should call the actual validation and report CLIs. It must not contain duplicate model-risk calculation logic.
5. Serving tests are useful control evidence, but synthetic serving throughput is not a production SLO, capacity claim or model-risk approval.
6. Monitoring scenarios remain simulations; they are not evidence of live production monitoring.

## Priority integration sequence

1. Candidate/fairness exact-head checks now pass on `4c2ebb9`; update its committed report and manifest using current artifact `15307488361` (not the older `15281888781`).
2. Run the independent-validation branch at its exact head; agree with the pipeline work on a generic local-input contract.
3. Run the conceptual-challenge tests and workflow on its final exact head; capture all output hashes and findings.
4. Refresh the governance evidence manifest only after Steps 1–3 have fixed final source revisions and artifacts; regenerate Markdown/PDF, model card and registers from those inputs.
5. Fix and verify the reproducibility workflow; wire real validation and report interfaces only after their contracts stabilize.
6. Run the cleanest available fresh-checkout integration and document exactly which stages pass, fail or remain unavailable.
7. Perform final public-documentation and broken-link review.

## Repository and presentation constraints

- The default branch is `main` at `3d317cea2b3809fa43e9b44ccce4241f41125b08`.
- The canonical release is `release/creditguard-integrated` at `5d4e37ac82b4b46651bd14ad5b9a340d0139b0f1`.
- These refs are heavily diverged: comparison reports 513 commits ahead and 131 behind, with merge base `39f164f6409aced822b21426947b708741ce4e28`. Do not merge, rebase or rewrite history as part of presentation cleanup.
- Presentation branch `docs/portfolio-presentation-refresh` is based on an older release snapshot. It is used here as a focused documentation workstream only; this update does not merge it into the code release.
- Every repository branch observed in the current branch listing was unprotected. Changes to protection/rulesets require a separate owner decision.
- Public-facing project materials should describe components and technical responsibilities, not internal task allocation or assistant identities.
- Historical commits and comments should not be rewritten. Correct current README/report/PR text prospectively.

## Submission boundary

This project can be presented as a substantial educational model-risk engineering case study once current evidence and reports are reconciled. It must not be described as a completed formal independent model validation, an approved lending model, an Amex project, a production service or a fully automated clean-checkout lifecycle.

The current model-use disposition remains **NOT APPROVED FOR REAL LENDING USE**.
