# CreditGuard

**An evidence-led credit-model risk assessment case study.**

CreditGuard is an educational portfolio project exploring how a credit-risk model can be developed, independently challenged, assessed for risk and governed through traceable evidence. It uses the public UCI *Default of Credit Card Clients* dataset: 30,000 historical Taiwanese credit-card records from 2005.

The aim is to demonstrate practical skills relevant to model-risk management—not simply to train a classifier or build an API. The project focuses on data quality, methodology, independent validation, conceptual soundness, fairness, explainability, robustness, monitoring, findings and governance.

> **Independence and use boundary:** This is an independently maintained educational case study. It is not affiliated with, endorsed by or sponsored by American Express; it uses no American Express data; and it is not a production lending system, a formal regulatory validation or an approval of any model for real lending.

## At a glance

- **Problem:** How should a credit-default model be examined beyond its headline predictive performance?
- **Data:** UCI Default of Credit Card Clients, Taiwan, historical 2005 cohort.
- **Model inputs:** 21 prepared predictive features; identifier and sensitive attributes are excluded from scoring inputs.
- **Assessment focus:** Performance, raw calibration diagnostics, candidate comparison, subgroup risk, conceptual challenge, explainability, sensitivity, data quality and monitoring.
- **Engineering focus:** Artifact integrity, data/split provenance, tests, reproducible workflows and evidence-linked governance.
- **Current state:** A substantial integrated foundation with several meaningful component workstreams still under verification and integration.

## Why this is a model-risk project

A model can achieve a useful validation score and still carry material risks. CreditGuard is designed to investigate questions a model-risk reviewer would ask:

| Review question | Project evidence and intended assessment |
|---|---|
| Is the data and feature construction reliable? | Source checks, documented transformations, duplicate-aware splits, row-keyed sidecars and data-quality findings |
| Is model development controlled? | Group-aware cross-validation, fold-local preprocessing, candidate artifacts and hash-bound manifests |
| Does the model perform consistently? | Discrimination, probability metrics, raw calibration diagnostics and uncertainty estimates |
| Can the model be effectively challenged? | Grouped/individual permutation, PDP/ICE, repayment-direction probes, feature ablation and an independent challenger |
| Are subgroup risks visible? | Subgroup performance/calibration and threshold-dependent diagnostic metrics with uncertainty and small-sample warnings |
| Are weaknesses documented? | Evidence-linked findings, limitations, risk register and monitoring assumptions |
| Can the assessment be reproduced? | CLI contracts, artifact digests, provenance records, tests and a clean-checkout pipeline under development |

## Assessment lifecycle

```mermaid
flowchart TD
    A[UCI source data] --> B[Data quality, lineage and EDA]
    B --> C[Prepared feature contract and grouped splits]
    C --> D[Candidate model development]
    D --> E[Frozen model artifacts and manifests]
    E --> V[Independent validation]
    E --> X[Conceptual challenge and explainability]
    E --> F[Candidate and subgroup diagnostics]
    V --> G[Evidence and findings]
    X --> G
    F --> G
    G --> H[Governance report and risk registers]
    E --> M[Monitoring design and simulated scenarios]
    E --> S[Serving integrity and synthetic API checks]
    H --> R[Reproducible review package]
    M -. simulation only .-> R
    S -. separate component verification .-> R
```

The diagram describes the intended assessment architecture, not a claim that every edge is already implemented in one release checkout. The current component-by-component integration state is listed below.

## Current implementation and evidence

**Canonical code baseline:** `release/creditguard-integrated` at commit `5d4e37ac82b4b46651bd14ad5b9a340d0139b0f1`.

| Workstream | Verified state | Current boundary |
|---|---|---|
| Data acquisition, EDA and preparation | Integrated foundation includes source acquisition, audit, 21-feature preparation, grouped split and train/validation sidecar evidence | Historical dataset; no suitable timestamp for out-of-time validation |
| Candidate model development | Logistic Regression, Random Forest and XGBoost development with group-aware CV and fold-local preprocessing; frozen artifact portability evidence | No production champion; raw scores are not approved calibrated probabilities |
| Candidate comparison and fairness | [PR #38](https://github.com/sharanyasharma8/CreditGuard/pull/38): artifact `15308104630` from verified diagnostic head `7ad4dcd`; specialist fairness/validation/sidecar workflows passed | Full CI passed Ruff and 519 tests (3 skipped) but failed on UCI HTTP 502 during acquisition; follow-up reruns on docs head `d74a87d` are pending; neutral report/provenance now point to artifact `15308104630` |
| Independent validation | [feature/core-independent-validation](https://github.com/sharanyasharma8/CreditGuard/tree/feature/core-independent-validation) | Core runner exists but exact-head workflow is unverified and it is pinned to archived artifacts; separate local manifest/runner handoff is not present on accessible branches |
| Conceptual challenge | [phase2/conceptual-challenge](https://github.com/sharanyasharma8/CreditGuard/tree/phase2/conceptual-challenge) | Current code head `4b583c9`; runner/tests exist, but exact-head workflow and generated evidence remain unverified |
| Governance reporting | Report builder and governance artifacts proposed in [PR #43](https://github.com/sharanyasharma8/CreditGuard/pull/43) | CI fails at lint; report/manifest are stale and builder implementation needs maintainability work |
| Reproducibility | [PR #42](https://github.com/sharanyasharma8/CreditGuard/pull/42), head `f276ba5` | Required CI [46257097517](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46257097517) passed Ruff, scoped mypy, tests/80% coverage, Docker, DVC data stages, preflight and EDA notebook. Optional clean-checkout training was skipped. Its validation stage is candidate/fairness diagnostics—not yet Account 2's separate core independent validation—and report generation remains blocked |
| Serving and monitoring | Release has simulated monitoring; [PR #44](https://github.com/sharanyasharma8/CreditGuard/pull/44) has successful exact-head API/CI evidence | Serving work remains a separate unmerged component; no live telemetry or real deployment |

See [INTEGRATION_REGISTER.md](INTEGRATION_REGISTER.md) for current SHAs, workflows, blockers and review decisions.

## Data controls and interpretation

The predictive feature matrix contains 21 prepared fields: credit limit, education and age; six repayment-status fields; six bill-amount fields; and six payment-amount fields.

- `ID` is used for row lineage, not as a predictor.
- `SEX` and `MARRIAGE` are kept outside model inputs and preserved separately for subgroup diagnostics.
- Source `PAY_0` is mapped to prepared feature `PAY_1`.
- Duplicate feature groups remain together within a split, including groups with conflicting labels.
- Preprocessing is fitted within training folds.
- Final-test outcomes are not used for candidate selection, calibration, threshold selection or performance claims.

The split construction is stratified and uses target labels for partitioning. The downstream validation evidence is restricted to training and validation. No final-test model evaluation has been performed or authorised.

## Reproduction

Use Python 3.11 from the repository root on the canonical release branch:

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell
# .venv\\Scripts\\Activate.ps1

python -m pip install -r requirements-dev.txt
python -m pip check
ruff check .
pytest -q

python scripts/download_data.py
python scripts/run_eda.py
PYTHONPATH=src python scripts/export_validation_sidecars.py
```

These commands reproduce the release data foundation. They do **not** execute the complete current model-risk lifecycle. The DVC/Make integration proposal is still under review, no DVC remote is configured, and the current release has no verified clean-checkout data-to-independent-validation-to-report run.

## Key technical documents

- [Architecture and integration status](docs/PROJECT_ARCHITECTURE.md)
- [Data-pipeline contract](https://github.com/sharanyasharma8/CreditGuard/blob/release/creditguard-integrated/docs/DATA_PIPELINE_HANDOFF.md)
- [Validation methodology](https://github.com/sharanyasharma8/CreditGuard/blob/release/creditguard-integrated/docs/VALIDATION_METHODOLOGY.md)
- [Validation artifact interface](https://github.com/sharanyasharma8/CreditGuard/blob/release/creditguard-integrated/docs/VALIDATION_ARTIFACT_INTERFACE.md)
- [Model artifact portability](https://github.com/sharanyasharma8/CreditGuard/blob/release/creditguard-integrated/docs/MODEL_ARTIFACT_PORTABILITY.md)
- [Serving handoff](https://github.com/sharanyasharma8/CreditGuard/blob/release/creditguard-integrated/docs/SERVING_HANDOFF.md)
- [Monitoring plan](https://github.com/sharanyasharma8/CreditGuard/blob/release/creditguard-integrated/docs/monitoring_plan.md)
- [Assumptions and limitations](https://github.com/sharanyasharma8/CreditGuard/blob/release/creditguard-integrated/docs/assumptions_and_limitations.md)

## Important integration boundary

The reproducibility pipeline now verifies the data foundation, container build and preflight. Its DVC validation stage is wired to candidate/fairness diagnostics; it does not yet run the separate core independent-validation runner. Governance report generation is still blocked pending the current evidence contract and a reviewable report-builder interface. Do not interpret the green required CI as proof that the entire model-risk lifecycle runs end to end.

## Limitations and prohibited interpretation

The source is historical and geographically specific. It cannot establish performance or suitability for contemporary applicants, another country, another lender or another lending product. There is no out-of-time or external validation in this evidence base.

No approved calibrator, operating threshold, production champion, final-test evaluation, real lending use, regulatory approval, live monitoring operation or production deployment is claimed. Threshold-dependent fairness diagnostics are not fairness certification. Serving/API tests use synthetic fixtures and do not establish production capacity or an operational SLO.

The model's current disposition is **not approved for real lending use**. The project is intended to demonstrate careful model-risk engineering, challenge and governance, including the discipline to document what remains unknown.
