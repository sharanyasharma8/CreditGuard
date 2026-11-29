# CreditGuard

**An educational credit-risk model assessment and model-governance project.**

CreditGuard explores how a credit-default model can be developed, challenged, assessed and governed through traceable evidence. It uses the public UCI *Default of Credit Card Clients* dataset: 30,000 historical records from Taiwan covering repayment and billing behaviour in 2005.

This is an educational portfolio case study, not an American Express project. It is not affiliated with, endorsed by or sponsored by American Express and uses no American Express customer data. It is not a production lending system or formal regulatory/model approval.

## Project purpose

The project is designed to demonstrate model-risk capabilities beyond classifier training:

- Data quality, feature provenance, leakage and duplicate-group controls.
- Group-aware candidate development and portable model artifacts.
- Independent performance and raw calibration diagnostics.
- Candidate comparison and subgroup fairness diagnostics.
- Conceptual soundness, explainability and sensitivity challenges.
- Monitoring design, findings, model documentation and evidence traceability.
- Reproducible engineering and integrity-checked serving controls.

For a recruiter-facing overview and the current component-by-component status, see the [CreditGuard portfolio overview](https://github.com/sharanyasharma8/CreditGuard/tree/docs/portfolio-presentation-refresh), [architecture](https://github.com/sharanyasharma8/CreditGuard/blob/docs/portfolio-presentation-refresh/docs/PROJECT_ARCHITECTURE.md) and [integration register](https://github.com/sharanyasharma8/CreditGuard/blob/docs/portfolio-presentation-refresh/docs/INTEGRATION_REGISTER.md).

## Integrated release foundation

The canonical implementation baseline is `release/creditguard-integrated` at `5d4e37ac82b4b46651bd14ad5b9a340d0139b0f1`.

It includes UCI acquisition and source audit, EDA, a canonical 21-feature preparation pipeline, deterministic duplicate-aware splits, row-keyed train/validation sidecars, DQ-01 evidence, candidate development (Logistic Regression, Random Forest and XGBoost), portable model manifests, a guarded validation-only calibration workflow, FastAPI/Docker serving components and simulated monitoring.

Candidate training uses group-aware cross-validation and fold-local preprocessing. Controlled training run [46134589735](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46134589735) (artifact 15260620104) and clean-process verification [46135028121](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46135028121) demonstrate that the three fitted pipelines load independently and reproduce 6,000 validation predictions per candidate. This is artifact-portability evidence, not a production champion decision or final-test result.

The calibration workflow is verifier-gated. The trust store is intentionally empty and no approved signed handoff exists; therefore no real calibrator, operating threshold or champion has been produced. Monitoring scenarios are deterministic simulations, not live telemetry.

## Current component review

| Component | Current state | Boundary |
|---|---|---|
| Candidate selection and fairness | [PR #38](https://github.com/sharanyasharma8/CreditGuard/pull/38): prior head `dd4b459` passed four workflows; latest head `4c2ebb9` adds subgroup calibration, AGE ablation and local-input mode | On current head, CI [46255658610](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46255658610), independent validation [46255658665](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46255658665) and specialist diagnostics [46255658684](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46255658684) failed at lint before tests/evidence; sidecar assessment [46255658659](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46255658659) remains in progress; committed report provenance remains stale |
| Independent validation | Validation methods and historical evidence exist; additional reusable runner on [feature/core-independent-validation](https://github.com/sharanyasharma8/CreditGuard/tree/feature/core-independent-validation) | Current branch head has not yet had a verified workflow; `scripts/run_validation.py` on this release is read-only preflight, not a full validation runner |
| Conceptual challenge | Implementation and tests on [phase2/conceptual-challenge](https://github.com/sharanyasharma8/CreditGuard/tree/phase2/conceptual-challenge) | Exact-head workflow and generated evidence still need verification |
| Governance/report generation | [PR #43](https://github.com/sharanyasharma8/CreditGuard/pull/43) | CI fails at lint; report and evidence manifest are stale |
| Reproducibility orchestration | [PR #42](https://github.com/sharanyasharma8/CreditGuard/pull/42) | Latest CI is still running after an earlier head failed; validation/report targets remain blocked; no DVC remote is configured |
| Serving follow-up verification | [PR #44](https://github.com/sharanyasharma8/CreditGuard/pull/44) | Exact-head CI and synthetic API/Docker checks passed; PR remains open/unmerged |

Component success must not be represented as a fully integrated end-to-end model-risk lifecycle. The release does not yet have a verified clean-checkout run that executes data acquisition, training, independent validation and governance report generation together.

## Reproduce the integrated data foundation

Use Python 3.11 from the repository root:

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

The original workbook and generated outputs are written under `data/` and `reports/`; raw/processed data and model binaries are not committed. The controlled training artifact is retained as frozen evidence and should not be regenerated merely to reproduce documentation or pursue a higher metric.

## Data and evaluation safeguards

The predictive matrix contains 21 prepared features. `ID` is used for lineage, not prediction. `SEX` and `MARRIAGE` are kept separately for subgroup analysis and are excluded from scoring inputs. Source `PAY_0` is explicitly mapped to `PAY_1`. Identical processed feature groups remain within one partition, including groups with conflicting target labels.

The source has no suitable timestamp for out-of-time validation. The split construction is stratified and uses target labels for partitioning, but final-test outcomes are not used for model fitting, tuning, calibration, candidate selection or performance reporting. No final-test evaluation is authorised or claimed.

## Technical documents

- [Architecture and integration boundaries](docs/PROJECT_ARCHITECTURE.md)
- [Data-pipeline contract](docs/DATA_PIPELINE_HANDOFF.md)
- [Validation methodology](docs/VALIDATION_METHODOLOGY.md)
- [Validation artifact interface](docs/VALIDATION_ARTIFACT_INTERFACE.md)
- [Model artifact portability](docs/MODEL_ARTIFACT_PORTABILITY.md)
- [Calibration handoff and security boundary](docs/CALIBRATION_HANDOFF.md)
- [Serving handoff](docs/SERVING_HANDOFF.md)
- [Monitoring plan](docs/monitoring_plan.md)
- [Assumptions and limitations](docs/assumptions_and_limitations.md)
- [Decisions](docs/DECISIONS.md)
- [Training handoff checklist](docs/TRAINING_HANDOFF_OWNER_CHECKLIST.md)

## Limitations and disposition

The UCI cohort is historical and geographically specific. The evidence does not establish suitability for contemporary applicants, another market, another institution or another lending product. No out-of-time or external validation is available. Raw validation probabilities are not an approved calibration mapping; no production champion or operating threshold exists.

No final-test result, formal model-risk sign-off, regulatory approval, production deployment or live monitoring operation is claimed. The current model-use disposition is **NOT APPROVED FOR REAL LENDING USE**.
