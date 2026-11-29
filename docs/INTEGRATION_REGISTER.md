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
| Candidate selection/fairness | [PR #38](https://github.com/sharanyasharma8/CreditGuard/pull/38) | Current head `65088e8730070a43121d62431df1fb2c65bc15d2`; latest committed report artifact `15309251690` from code head `8bd610b` | On current head: CI [46258983172](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46258983172), synthetic independent checks [46258983188](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46258983188) and sidecar assessment [46258983229](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46258983229) passed. Current candidate/fairness diagnostics [46258983196](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46258983196) were still running. The neutral report/provenance are committed; confirm the latest diagnostic artifact and re-pin the report if this run regenerates different outputs. | Substantive code and three of four exact-head checks passed; hold final integration until the remaining diagnostic run and evidence refresh/review |
| Independent validation | [PR #9](https://github.com/sharanyasharma8/CreditGuard/pull/9) | `phase2/independent-validation` head `210fd6478b6519c1df3db58f5479bc3663b32f8f`; targets `main` | Contains the v1 local manifest schema, `create_validation_manifest.py`, `run_independent_validation.py` and a 1,231-line runner with train/validation-only sidecars, SHA256/row/split/group checks, runtime compatibility checks, metrics, raw calibration diagnostics, paired duplicate-group bootstrap and provenance. Exact-head workflow: none. Previously advertised green CI was on older SHA `8486fb8`. Branch is 4 commits ahead / 479 behind release and diverged from release. | Do not merge directly; transplant/review the discrete validation files onto a release-based integration path, run exact-head CI and a real train/validation local-input execution, then connect the core stage in DVC |
| Conceptual challenge | [PR #45](https://github.com/sharanyasharma8/CreditGuard/pull/45) | `phase2/conceptual-challenge` head `f9b9d8a2a6055dcaa6808c1799419d12610bf72b` | Adds local conceptual-challenge runner, explainability, sensitivity and evidence manifest. Exact-head CI [46258822880](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46258822880), independent-validation checks [46258822900](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46258822900) and sidecar assessment [46258822915](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46258822915) all passed. Branch is 19 ahead / 20 behind release and diverged; not integrated into PR #42. | Review final diff, transplant onto release ancestry with normal conflict handling, then execute the local challenge stage from a clean pipeline checkout |
| Governance/report generation | [PR #43](https://github.com/sharanyasharma8/CreditGuard/pull/43) | `2bf11e92513681ec9b9476f69296e5f8f0e3eae6` | Exact-head CI [46258668462](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46258668462) passed after lint and CSV fixture corrections. Builder still reconstructs/execut es packed base64/gzip source; generated report/manifest still need refresh from current component evidence and Markdown/PDF consistency review. | Hold; refactor to reviewable Python modules, refresh all source/artifact hashes and regenerate final evidence pack before integration |
| Reproducibility | [PR #42](https://github.com/sharanyasharma8/CreditGuard/pull/42) | Latest head `b64b990dd294ef49b3d8265bf5fca6914b08ea82` | Exact-head CI [46259254385](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46259254385) and model-training checks [46259254387](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46259254387) were still running. Orchestration now has distinct `validate-core`, `validate-challenge` and `validate-fairness` dispatches plus report fail-closed checks. The required core/challenge CLIs are not yet present on this branch, so the adapter intentionally blocks those stages until PR #9/#45 are integrated. Earlier head `f276ba5` passed DVC data/EDA/preparation/preflight and notebook, but optional clean-checkout training was skipped. No DVC remote. | CI and model checks pending; then integrate the separate local CLIs and report builder and run a true clean-checkout data-to-report lifecycle |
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

The DVC pipeline now explicitly models three different analytical stages: core independent validation (PR #9), conceptual challenge (PR #45) and candidate/fairness diagnostics (PR #38). Its adapter checks each CLI's files and `--help` contract and fails closed when a component is absent. PR #9 supplies the local core manifest/builder/runner but currently targets the highly diverged `main` branch and has no exact-head workflow. PR #45 supplies the local conceptual runner; its exact-head checks pass, but its branch is diverged from release and remains unintegrated. Thus PR #42 is orchestration scaffolding with explicit contracts, not a completed local validation lifecycle. The separate report CLI is also missing; PR #43 is green on tests but remains opaque/stale and unintegrated.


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
