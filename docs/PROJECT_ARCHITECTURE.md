# CreditGuard — architecture and integration status

**Documentation snapshot:** 29 November 2026  
**Canonical implementation branch:** `release/creditguard-integrated`  
**Canonical release SHA:** `5d4e37ac82b4b46651bd14ad5b9a340d0139b0f1`  
**Default branch:** `main` at `3d317cea2b3809fa43e9b44ccce4241f41125b08`; its README has been refreshed as a landing page, but the code branches have not been reconciled.

This document distinguishes integrated release functionality from separately verified component work, unverified branches and incomplete integration proposals. Source-code presence or a successful specialist workflow is not, by itself, evidence of a complete end-to-end system.

## 1. Architecture

```mermaid
flowchart TD
    A[Public UCI source workbook] --> B[Acquisition, audit and EDA]
    B --> C[Documented 21-feature preparation]
    C --> D[Duplicate-aware split and sidecars]
    D --> E[Group-aware candidate development]
    E --> F[Frozen candidate artifacts and manifests]
    F -. component under review .-> V[Independent validation]
    F -. component under review .-> X[Conceptual challenge and explainability]
    F -. open PR, checks passed .-> Q[Candidate selection and fairness diagnostics]
    V --> G[Evidence and findings]
    X --> G
    Q --> G
    G -. governance PR needs refresh .-> H[Validation report and governance pack]
    F -. reproducibility PR incomplete .-> R[Make and DVC orchestration]
    F -. serving PR, synthetic checks passed .-> S[Integrity-checked API prototype]
    S --> M[Prediction metadata]
    M -. simulation only .-> N[Governed-batch monitoring]
```

Solid edges describe the data/model foundation or conceptual flow. Dashed edges identify separate components or proposed integrations that have not yet been verified as one release workflow.

## 2. Component responsibilities

| Component | Repository location | Model-risk purpose |
|---|---|---|
| Source acquisition and audit | `src/common/`, `scripts/download_data.py` | Data provenance, source integrity and data-quality checks |
| Preparation and split controls | `src/development/data.py`, `features.py`, `sidecars.py`, `dq01.py` | Feature definitions, leakage control, duplicate groups and split lineage |
| Candidate development | `src/development/train.py`, training scripts/configuration | Group-aware candidate training and portable artifact generation |
| Independent validation | `src/validation/`, validation runners | Independent performance, calibration, uncertainty and data-integrity assessment |
| Conceptual challenge | `src/validation/challenge.py`, `explainability.py`, `sensitivity.py` | Challenge assumptions, explanations, feature dependence and robustness |
| Candidate/fairness assessment | `src/validation/decision_diagnostics.py`, `fairness.py` | Registered candidate comparison and subgroup diagnostic analysis |
| Governance | `docs/model_card.md`, findings/risk registers, report generator | Evidence-linked conclusions, limitations, ownership and remediation |
| Serving | `src/serving/`, Docker/API workflows | Artifact integrity, request controls and fail-closed readiness |
| Monitoring | `src/monitoring/`, `scripts/simulate_drift.py` | Governed-batch stability checks and simulated monitoring scenarios |
| Reproducibility | DVC, Make, CI and provenance scripts | Repeatable execution and lineage across the assessment lifecycle |

## 3. Integration status

### Integrated release foundation

The release at `5d4e37ac82b4b46651bd14ad5b9a340d0139b0f1` includes source acquisition, data audit/EDA, documented 21-feature preparation, duplicate-aware split/sidecar export, DQ-01 evidence, candidate model development, portable artifact manifests, a guarded calibration workflow and simulated monitoring.

The guarded calibration implementation is not an approved calibration result: the trust store is empty and no approved signed handoff exists. The monitoring scenarios are simulated and do not represent live telemetry.

### Separately verified component work

- **Candidate and fairness diagnostics:** the previous PR #38 head `dd4b459` passed four exact-head workflows. The latest head is `4c2ebb94a268756e33333157b002d551479e2f55`; it adds subgroup calibration, AGE ablation and local-input mode. All four exact-head checks have now passed on `4c2ebb9`; diagnostics artifact `15307488361` is current. The committed report still cites older provenance and contains internal labels, so the report pack is not merge-ready. The committed report remains on older provenance and must not be presented as the latest successful output.
- **Serving verification:** PR #44 at `90971ffbde1f888ff3f2edcd8b44fe6d1cf90ab7`. Exact-head general CI and serving/API workflows passed, including synthetic API, artifact-parity and Docker/Compose checks. The PR is open/unmerged; this is supporting engineering, not the MRMG centrepiece.

### Components requiring further verification

- **Independent validation:** `feature/core-independent-validation` at `f6110a1c38479a4f7fd376ef70626dcfd7a29b1d`. The implementation contains a substantial validation runner, but no workflow run was found for this exact head. It is pinned to two archived artifact IDs/hashes. The generic local manifest/builder/runner described in a PR #42 comment is not present on the accessible A2 branch or in PR #42's code diff.
- **Conceptual challenge:** `phase2/conceptual-challenge` at `4b583c94e4a40809ec870577ed7c4e92e6fdc6be`. The branch contains a runner, challenge/explainability/sensitivity modules and regression tests. No workflow run was found for this exact head; generated summary/provenance evidence still needs verification.
- **Governance/reporting:** PR #43 at `8908dc63fc156b01b2ff9a0b743d45f1428f1f65`. Two Ruff E501 test-fixture lines were fixed; CI run `46257383568` is in progress. The report and manifest still cite an older evidence snapshot. The builder still uses a split base64/gzip source payload and is not yet maintainable/reviewable as ordinary Python modules.
- **Reproducibility:** PR #42's latest head is `8824e6ba27370972e0b6ce438c8b85c9a3b28a89`. Its latest CI run `46255741439` failed in the combined lint/typecheck/test/coverage gate; Docker, DVC, preflight and notebook execution were skipped. An earlier revision passed these required checks, but that does not verify this head. `make validate` and `make report` still intentionally fail closed until the real interfaces are integrated. No DVC remote is configured.

The full component-by-component evidence is in [INTEGRATION_REGISTER.md](INTEGRATION_REGISTER.md).

## 4. Data contracts and safeguards

The predictive input comprises 21 prepared features: `LIMIT_BAL`, `EDUCATION`, `AGE`, `PAY_1`–`PAY_6`, `BILL_AMT1`–`BILL_AMT6` and `PAY_AMT1`–`PAY_AMT6`.

- `ID` is lineage metadata and is not a predictive input.
- `SEX` and `MARRIAGE` are excluded from scoring features and retained separately for subgroup analysis.
- Source `PAY_0` is explicitly mapped to prepared `PAY_1`.
- Duplicate groups are kept within a single partition, including groups with conflicting target labels.
- Preprocessing is fitted within training folds.
- Validation outputs are based on frozen validation artifacts. No final-test outcomes are used for tuning, calibration, candidate selection or performance reporting.
- No final-test evaluation is authorised or claimed.

## Critical integration boundary

The PR #42 DVC validation stage now declares three distinct local CLIs: core independent validation (PR #9), conceptual challenge (PR #45) and candidate/fairness diagnostics (PR #38). The pipeline adapter probes each interface and fails closed when files or required CLI flags are missing. PR #9 contains the local manifest schema/builder/runner but targets the highly diverged `main` branch (479 commits behind release) and has no exact-head CI. PR #45's local conceptual runner has passing exact-head CI/validation/sidecar checks but is on a diverged, unintegrated branch. The report CLI is also missing from the pipeline branch; PR #43 remains unintegrated. The orchestration therefore documents and protects the integration boundary but does not yet complete a clean-checkout validation/report lifecycle.

## PR #42 adapter contract reconciliation

The core independent-validation and conceptual-challenge files are now present in the latest PR #42 branch. The challenge adapter probes for `--model-dir`, `--sidecar-dir`, `--output-dir`, `--input-mode local`, `--seed` and `--source-revision`, matching the current challenge runner. The fairness stage still lacks `scripts/run_model_decision_diagnostics.py` and `src/validation/decision_diagnostics.py`. The report stage lacks `scripts/build_validation_report.py` and `requirements-reporting.txt`; in addition, its current expected flags (`--evidence-dir --output-md --output-pdf`) differ from the report CLI in PR #43 (`--evidence-root --output-root --check-only`). These contracts must be reconciled and tested on one branch before end-to-end claims.

## 5. Reproducibility boundary

The current release provides a reproducible data foundation and recorded candidate-artifact provenance. It does **not** yet provide a verified single clean-checkout run from acquisition through training, independent validation and report generation.

The proposed Make/DVC workflow is on PR #42. Its current design explicitly distinguishes preflight from independent validation and does not claim that `make all` is a full lifecycle. A DVC remote is not configured; artifacts remain local to the DVC cache unless an owner provisions a remote.

## 6. Interpretation and use boundary

This is an educational portfolio project using historical public data. It is not affiliated with or endorsed by any financial institution and does not use institution-specific customer data.

No approved production champion, calibrator, operating threshold, formal validation sign-off, regulatory approval, production serving or live monitoring is claimed. The current disposition is **not approved for real lending use**.
