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
| Candidate selection/fairness | [PR #38](https://github.com/sharanyasharma8/CreditGuard/pull/38) | Current head `8bd610bce4ee94542ff7bf73b9efca212e403ff8`; verified report/artifact source `adf05fa5d06b0d3e8b8e5291a4264ecb8b995faa` | On code head `adf05fa`, all four workflows passed: diagnostics [46258041936](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46258041936), independent checks [46258041984](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46258041984), sidecar [46258041956](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46258041956) and general CI [46258041943](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46258041943). Current artifact `15308766615`, archive SHA-256 `e2de5a6766cb6b29d9e02dce41b9d2598b4994a1b379823647322d752492ef06`; committed neutral report/provenance updated to this artifact. Documentation-only follow-up head `8bd610b`: CI [46258487164](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46258487164) and independent checks [46258487175](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46258487175) passed; diagnostics [46258487200](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46258487200) and sidecar [46258487174](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46258487174) still running at latest check. | Implementation/evidence verified; hold merge until the remaining 8bd specialist and sidecar runs complete and final diff is reviewed |
| Independent validation | [feature/core-independent-validation](https://github.com/sharanyasharma8/CreditGuard/tree/feature/core-independent-validation) | `f6110a1c38479a4f7fd376ef70626dcfd7a29b1d` | Substantial validation runner and tests exist, but no workflow run found for this exact head. It is pinned to two archived training/sidecar artifacts; no generic local manifest/builder/runner is present on this branch. The older `phase2/independent-validation` ref at `8486fb8` is stale (475 commits behind release). | Hold; exact-head verify the pinned runner and implement a tested local-input contract before connecting it to the DVC validation stage |
| Conceptual challenge | [phase2/conceptual-challenge](https://github.com/sharanyasharma8/CreditGuard/tree/phase2/conceptual-challenge) | `4b583c94e4a40809ec870577ed7c4e92e6fdc6be` | Runner, explainability/sensitivity modules and focused tests exist; no workflow run found on this exact head and no verified generated summary/provenance package. | Hold; exact-head unit/full checks, runner execution and evidence generation required |
| Governance/report generation | [PR #43](https://github.com/sharanyasharma8/CreditGuard/pull/43) | `2bf11e92513681ec9b9476f69296e5f8f0e3eae6` | Ruff fixes passed. The prior full test run had 496 passed / 3 skipped / 2 failed because fixture CSVs used literal backslash-n strings. The fixture block was corrected at this head; [CI run 46258668462](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46258668462) was queued/in progress at latest refresh. Report/manifest still require current evidence and the builder remains a split base64/gzip wrapper. | Hold until the fixture tests and full CI pass, then refactor the builder, refresh the evidence bundle and verify Markdown/PDF consistency |
| Reproducibility | [PR #42](https://github.com/sharanyasharma8/CreditGuard/pull/42) | Latest observed: `a8fe022b94028ff9c0fb1db1ce49066c3da194f2` | Earlier head `f276ba5` passed required CI: Ruff, scoped mypy, tests/80% coverage, Docker, DVC acquisition/EDA/preparation, read-only preflight and notebook. Optional clean-checkout training integration was skipped. Current head has fresh CI [46258716434](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46258716434) and model tests [46258716439](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46258716439) queued. DVC `validate` runs PR #38 candidate/fairness diagnostics, not core independent validation; `report` remains blocked; no DVC remote. | Hold current head until checks finish; do not claim a full lifecycle until core independent validation and governance reporting are integrated and executed |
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


## Current end-to-end boundary

The DVC `validate` stage currently calls PR #38's local candidate/fairness diagnostic CLI. It does not invoke the separate core independent-validation runner on `feature/core-independent-validation`. The generic local manifest/builder/runner described in an earlier PR comment is not present on the accessible validation branch or PR #42's code diff. The current core-validation runner remains pinned to archived workflow artifacts. PR #42's successful required CI proves acquisition/EDA/preparation/preflight and code-quality checks, not a completed independent-validation-to-governance-report lifecycle.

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
- Current public-facing README, architecture and integration-register files were searched for internal task-allocation labels and assistant identities; none were found at the checked revisions.
- No branch was renamed/deleted, no protection rules changed, no history rewritten and no component PR merged.

## Submission boundary

This project can be presented as a substantial educational model-risk engineering case study once current evidence and reports are reconciled. It must not be described as a completed formal independent model validation, an approved lending model, an Amex project, a production service or a fully automated clean-checkout lifecycle.

The current model-use disposition remains **NOT APPROVED FOR REAL LENDING USE**.
