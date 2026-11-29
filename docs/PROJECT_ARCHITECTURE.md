# CreditGuard — architecture and integration status

**Canonical implementation branch:** `release/creditguard-integrated`  
**Canonical release SHA:** `5d4e37ac82b4b46651bd14ad5b9a340d0139b0f1`  
**Documentation snapshot:** 29 November 2026

This page summarises the integrated release foundation. For live component heads, workflow links, blockers and merge recommendations, consult the [current integration register](https://github.com/sharanyasharma8/CreditGuard/blob/docs/portfolio-presentation-refresh/docs/INTEGRATION_REGISTER.md).

## System workflow

```mermaid
flowchart TD
    A[UCI source workbook] --> B[Acquisition, source audit and EDA]
    B --> C[21-feature preparation]
    C --> D[Duplicate-aware splits and sidecars]
    D --> E[Group-aware candidate training]
    E --> F[Model artifacts and provenance]
    F --> V[Independent validation methods]
    F --> X[Conceptual challenge]
    F --> Q[Candidate and subgroup diagnostics]
    V --> G[Evidence and findings]
    X --> G
    Q --> G
    G --> H[Governance report]
    F --> S[Integrity-checked serving]
    S --> M[Metadata and governed batches]
    M --> N[Simulated monitoring]
```

The diagram shows the assessment architecture, not a claim that all stages run together from a fresh checkout. Candidate/fairness, conceptual-challenge, report-generation and reproducibility extensions are still being reconciled on the component branches/PRs recorded in the integration register.

## Component boundaries

| Area | Main location | Responsibility |
|---|---|---|
| Shared data contracts | `src/common/` | Schemas, configuration, source-data checks and shared helpers |
| Data preparation | `src/development/data.py`, `features.py`, `sidecars.py`, `dq01.py` | Documented transformations, feature contract, group-aware splits and lineage |
| Candidate development | `src/development/train.py`, scripts and model configuration | Group-aware candidate training and fitted artifact export |
| Independent assessment | `src/validation/`, validation scripts and reports | Performance, calibration diagnostics, data checks and validation evidence |
| Conceptual challenge | `src/validation/challenge.py`, `explainability.py`, `sensitivity.py` | Model behaviour, explanations, feature dependence and robustness |
| Candidate/fairness diagnostics | `src/validation/decision_diagnostics.py`, `fairness.py` on component branch | Registered candidate rule and subgroup diagnostics |
| Serving | `src/serving/`, Docker/API files | Input schema, artifact integrity, fail-closed readiness and prediction metadata |
| Monitoring | `src/monitoring/`, `scripts/simulate_drift.py` | Governed-batch quality/stability checks and simulated scenarios |
| Governance | Model card, registers, reports and report-generation code | Findings, risks, limitations and evidence-linked decisions |

## Integrated foundation and current gaps

The release integrates source acquisition, EDA, preparation, duplicate-aware split/sidecar evidence, candidate development, portable artifacts, guarded calibration and monitoring simulations. The serving implementation is present and has a synthetic test history; a latest serving-verification follow-up is recorded separately in PR #44.

Independent validation routines and reports exist in the release tree, but `scripts/run_validation.py` is explicitly a read-only preflight. It must not be described as a complete independent validation run. A reusable runner using pinned training and validation artifacts is under review on a separate branch.

The prior candidate/fairness head `dd4b459` passed four workflows. The latest PR #38 head `4c2ebb9` adds subgroup calibration, AGE-ablation and local-input execution; all four exact-head workflows passed and produced diagnostics artifact `15307488361`. Its committed report still has older provenance and internal labels and needs refresh before merge. Conceptual-challenge code is substantial but still needs exact-head workflow and output verification. PR #43 remains blocked by lint and stale evidence. PR #42's latest head failed its combined lint/typecheck/test/coverage gate; validation/report interfaces remain explicitly blocked.

## Data and model controls

The scoring matrix contains 21 prepared predictors. `ID` is retained for lineage only; `SEX` and `MARRIAGE` are held outside model inputs for subgroup analysis. Duplicate feature groups are kept within a single split. Preprocessing is fitted within training folds.

The source cohort is historical, Taiwan-specific and has no suitable observation timestamp for out-of-time validation. No final-test outcomes are used for candidate selection, calibration or performance reporting. No final-test evaluation is authorised.

## Reproducibility and use boundary

The release provides an executable data foundation and controlled candidate-artifact evidence. It does not yet provide one verified clean-checkout execution of data acquisition → training → independent validation → governance report generation. DVC/Make extensions are under review; no DVC remote is configured.

CreditGuard is an educational model-risk engineering case study. It is not a production lending system, regulatory validation or institution-specific model approval. The current disposition is **NOT APPROVED FOR REAL LENDING USE**.
