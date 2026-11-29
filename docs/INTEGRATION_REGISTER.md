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
| Candidate selection/fairness | [PR #38](https://github.com/sharanyasharma8/CreditGuard/pull/38) | Current documentation head: `d74a87dfdb98faef8235e58cb9a0e445f14adade`; verified diagnostic code head: `7ad4dcdad6b987be4b646a8d21f9175468eb5b70` | On code head `7ad4dcd`, candidate/fairness diagnostics [46256881637](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46256881637), independent validation checks [46256881666](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46256881666) and sidecar assessment [46256881757](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46256881757) passed. General CI [46256881561](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46256881561) passed Ruff and 519 tests (3 skipped) but failed at UCI acquisition with HTTP 502; EDA/preparation stages were not run. Latest artifact: `15308104630`, ZIP SHA-256 `9fc62f92a9fb4719034e6c0cad1847b706702e33fd817a19078dcbcb1533ab1d`. Docs/provenance were then refreshed; reruns on head `d74a87d` are in progress. | Implementation and specialist evidence are substantial; hold merge until d74 reruns complete, then repeat the data/EDA/preparation CI after the UCI 502 recovers and inspect final diff |
| Independent validation | [feature/core-independent-validation](https://github.com/sharanyasharma8/CreditGuard/tree/feature/core-independent-validation) | `f6110a1c38479a4f7fd376ef70626dcfd7a29b1d` | Substantial validation runner and tests exist, but no workflow run found for this exact head. It is pinned to two archived training/sidecar artifacts; it does not yet expose the generic local manifest/runner described in a PR #42 handoff comment. The older `phase2/independent-validation` ref at `8486fb8` is stale (475 commits behind release). | Hold; exact-head verify the pinned runner and deliver the local manifest schema/builder/runner on an inspectable branch; agree integration interface with DVC |
| Conceptual challenge | [phase2/conceptual-challenge](https://github.com/sharanyasharma8/CreditGuard/tree/phase2/conceptual-challenge) | `4b583c94e4a40809ec870577ed7c4e92e6fdc6be` | Runner, explainability/sensitivity modules and focused tests exist; no workflow run found on this exact head and no verified generated summary/provenance package. | Hold; exact-head unit/full checks, runner execution and evidence generation required |
| Governance/report generation | [PR #43](https://github.com/sharanyasharma8/CreditGuard/pull/43) | `8908dc63fc156b01b2ff9a0b743d45f1428f1f65` | The previous head failed Ruff on two E501 lines in the report-builder tests. Those two lines have been fixed; latest CI [46257383568](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46257383568) is in progress. Manifest and report remain tied to a stale release/candidate evidence snapshot, and entry point still reconstructs code from a split base64/gzip payload. | Hold; confirm tests pass, refactor or replace opaque wrapper, refresh evidence inputs/manifest/report and inspect Markdown/PDF consistency |
| Reproducibility | [PR #42](https://github.com/sharanyasharma8/CreditGuard/pull/42) | Latest: `f276ba506e07ae8e45893b0b146a7a3fb5d8bf3a` | Model-training checks [46257097563](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46257097563) passed; main CI [46257097517](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46257097517) was still in progress. Earlier head `99fdb4c` failed Ruff/scoped-mypy/tests/coverage. The current DVC `validate` target invokes PR #38 candidate/fairness local mode, not Account 2's separate core independent-validation runner. `make report` remains explicitly blocked; no DVC remote is configured. | Hold; require successful current CI/DVC checks and wire distinct Account 2 independent-validation plus Account 3 report stages before calling the lifecycle end-to-end |
| Serving verification | [PR #44](https://github.com/sharanyasharma8/CreditGuard/pull/44) | `90971ffbde1f888ff3f2edcd8b44fe6d1cf90ab7` | [Serving API workflow](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46217816715), [compatibility workflow](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46217812109) and [general CI](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46217816639) passed on exact head. API suite: 89 passed, 3 skipped; general CI: 493 passed, 3 skipped. | Review and consider integration after MRMG priorities; supporting component only |

## Critical interface clarification

The PR #42 Make/DVC validation stage currently calls `scripts/run_model_decision_diagnostics.py --input-mode local` from PR #38. That is the candidate-disposition and subgroup fairness diagnostics component. It is not the separate core independent-validation runner on `feature/core-independent-validation`. The proposed local manifest schema/builder/runner referred to in PR #42 comment #7254888330 was not found on the accessible A2 branches or in PR #42's current file diff. Until that implementation is committed and verified, CreditGuard must not describe `make validate` as completing the full independent-validation workstream.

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

## Repository hygiene audit findings

- Repository has 48 branches; all 48 were unprotected at review time. This leaves no server-enforced guard against direct pushes or force-pushes to key refs. Add branch rules/rulesets only after owner approval.
- Malformed branch names: `phase1-/model-development` and `phase1/-calibration-selection`. `end-to-end-eda` and `reproducibility-pipeline` do not follow the otherwise used category/purpose convention.
- The `main` and `release/creditguard-integrated` refs are heavily diverged (latest comparison: 529 ahead / 141 behind; merge base `39f164f6409aced822b21426947b708741ce4e28`). Do not merge/rebase/rewrite as part of this submission cleanup.
- There is substantial repeated documentation-commit noise in `main` (for example, two status/scorecard messages repeated 6–7 times in the inspected history). Do not rewrite history; keep future commits focused and avoid repeated one-line status commits.
- Open PR descriptions #38/#42/#43/#44 were rewritten to remove internal account assignments. Older merged/closed PR bodies/comments (notably #4, #10, #33 and #39) still contain historic internal account references and stale coordination instructions. The relevant issue #40 was deleted. These historical comments were not rewritten or deleted; avoid linking them in recruiter-facing materials.
- Current public-facing README, architecture and integration-register files were searched for Account 1–6 labels and internal assistant identities; none were found at the checked revisions.
- No branch was renamed/deleted, no protection rules changed, no history rewritten and no component PR merged.

## Submission boundary

This project can be presented as a substantial educational model-risk engineering case study once current evidence and reports are reconciled. It must not be described as a completed formal independent model validation, an approved lending model, an Amex project, a production service or a fully automated clean-checkout lifecycle.

The current model-use disposition remains **NOT APPROVED FOR REAL LENDING USE**.
