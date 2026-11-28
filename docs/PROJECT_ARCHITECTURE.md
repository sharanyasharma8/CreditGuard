# CreditGuard Architecture and Integration Status

**Status date:** 28 November 2026  
**Verified engineering score:** [50/100 — the 90% gate is not met](RELEASE_READINESS_SCORECARD.md)  
**Default branch:** `main`, still the acquisition/EDA foundation and original scaffold.  
**Partial integration branch:** `release/creditguard-integrated`.

## Actual integration status

CreditGuard has a partial release branch, not a complete end-to-end application. PR #7 (data preparation), PR #12 (monitoring) and PR #13 (data-quality review) are merged into `release/creditguard-integrated`. The model-training, calibration, independent-validation and serving entry-point modules on that branch are still placeholders. Their fuller implementations remain on separate PR branches.

| Component | Code location | Status and evidence |
|---|---|---|
| UCI acquisition and EDA | `scripts/download_data.py`, `scripts/run_eda.py`, `src/common` | Present on `main`; included in release CI |
| Preparation, grouped splits, sidecars, DQ-01 | `src/development/data.py`, `features.py`, `sidecars.py`; `scripts/export_validation_sidecars.py` | Merged to partial release by PR #7; passed in [CI 46151521047](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46151521047) |
| Candidate training | Release `src/development/train.py` is a placeholder; full implementation on PR #5 | PR #5 open, non-mergeable against release at current head `c02c6b3882bbe0baabe21b3476a21f3c757f52cf`; no current-head workflow result. Controlled training [46134589735](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46134589735), paired clean-process verifier [46135028121](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46135028121) |
| Independent validation | Release `src/validation/performance.py` is a placeholder; full implementation on PR #11 | PR #11 open at head `980e42b14894cf2c2fa2092451f86cb4bbeea84d`, no current-head CI result. The sidecar workflow still pins duplicate run 46135031900 / artifact 15260665457 rather than corrected 46134589735 / artifact 15260620104 |
| Calibration | Release `src/development/calibrate.py` is a placeholder; gated implementation on PR #4 | PR #4 open at head `c08c739bed82e15a416a77e425e7c4c68adb5232`; current CI [46156379208](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46156379208) failed Ruff import ordering. Real-data preflight remains blocked/unsigned |
| Serving API and Docker | Release `src/serving/app.py` is a placeholder; full implementation on PR #10 | PR #10 open; current head `ebcacb998f437b54d093a2f120958e077f91be2a`; general CI [46155570850](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46155570850) and serving validation [46155570691](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46155570691) passed all jobs. API/unit: 71 passed, 3 skipped. Real-artifact compatibility: 3 passed after verifying corrected run 46134589735/artifact 15260620104/archive SHA `8c55a612...`; all three fitted pipelines were loaded by the service loader and API/offline probabilities matched to 1e-9 on new synthetic requests. Docker synthetic Compose smoke also passed health/readiness, prediction, non-root, metadata-only logging and fail-closed HTTP 503. The calibration manifest in the real-artifact test is an ephemeral identity fixture only; this is not real calibration or serving approval. |
| Monitoring | `src/monitoring/`, `scripts/simulate_drift.py` | Merged into partial release by PR #12; six synthetic scenarios passed [46147289807](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46147289807) |
| CI/reproducibility | `.github/workflows/ci.yml`, `requirements-dev.txt` | PR #16 merged to release in `63e7809`; PR CI [46151521047](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46151521047) and post-merge release CI [46154017681](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46154017681) passed |
| Training artifact review | `reports/training_artifact_review.md` | PR #14 merged to `phase1/model-development` in `e78a626`; final report-integrity run [46153932784](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46153932784) passed |
| Release documentation | README, architecture, runbook, scorecard and solo-project audit | PR #17 merged into `main` at `d37378522c2fde4850bf343568888c00ca3ef9af`; post-merge main CI [46154822420](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46154822420) passed |

PR #18 was closed without merge. Its neutral standards approach is incorporated into PR #17; its stale README was not adopted. See [solo-project audit](SOLO_PROJECT_AUDIT.md).

## Logical workflow and contracts

```mermaid
flowchart TD
    A[UCI historical XLS] --> B[Source manifest and SHA256]
    B --> C[EDA and audit]
    C --> D[Prepared 21-feature matrix]
    D --> E[Group-aware train / validation / test split]
    E --> F[Training-only grouped CV]
    F --> G[LR / RF / XGBoost]
    G --> H[Hashed fitted pipelines and raw validation scores]
    H --> I[Independent train / validation sidecars]
    I --> J[Independent validation diagnostics]
    H --> K[Signed supervisor handoff]
    K --> L[Validation-only calibration / threshold]
    G --> M[Integrity-checked serving loader]
    L --> M
    M --> N[FastAPI scoring contract]
    N --> O[Separate governed feature-and-score batch]
    O --> P[Monitoring]
    P --> Q[Simulated scenarios only; live feed absent]
```

This diagram describes the component interfaces, not a verified run in one checkout. The partial release currently integrates data preparation and monitoring. Training, independent validation, calibration and serving remain separate or placeholder components. The controlled training workflow made a temporary runner-local integration of the model and data branches; it did not merge those PRs.

## Data source and preparation

The source is UCI Machine Learning Repository dataset 350, *Default of Credit Card Clients*. It describes credit-card clients in Taiwan and repayment/billing observations from April through September 2005. The workbook contains 30,000 records and 25 columns, including ID and target. Attribution: Yeh (2009), UCI, [DOI 10.24432/C55S3H](https://doi.org/10.24432/C55S3H); the UCI record lists CC BY 4.0. It is historical data, not current applicant data.

The 21 model features are `LIMIT_BAL, EDUCATION, AGE, PAY_1..PAY_6, BILL_AMT1..BILL_AMT6, PAY_AMT1..PAY_AMT6`. Source `PAY_0` is mapped to `PAY_1`; the documented EDUCATION recode is applied; negative bill amounts are retained; ID, SEX and MARRIAGE are excluded from the predictive matrix. SEX/MARRIAGE remain aligned for descriptive subgroup assessment.

The configured split is 60/20/20 with seed 42 and duplicate-feature groups allocated to one partition. Exported sidecars include row-keyed train/validation features, labels, sensitive attributes and duplicate-group IDs; there is no row-level test-label sidecar.

**Test-boundary qualification:** the complete target series is used for stratification; test features and sensitive attributes are materialised in the split object, and aggregate test counts remain in the split manifest. Downstream training uses train/validation outcomes; the controlled training run did not use test outcomes for fitting, search, calibration, candidate selection or performance evaluation. No test predictions or test performance metrics exist. It is not accurate to claim zero contact with the test partition. There is no suitable timestamp for out-of-time validation. DQ-01 also found all 17 size-three/four repeated groups (55 rows) assigned to training; allocation impact is not quantified.

## Model artifact and portability

Controlled training [46134589735](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46134589735) produced three fitted candidates, manifests and 6,000 raw validation predictions per candidate. The paired clean-process verifier [46135028121](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46135028121) loaded the standalone joblib pipelines in isolated scoring processes and reproduced predictions. The isolated scoring subprocess blocked development imports; the parent verifier imported development data code to reconstruct splits.

This verifies **standalone model-file portability**, not MLflow tracking-store replay. `mlflow.db` is included, but its run records reference runner-local `mlruns/.../artifacts` paths not included in the archive. See [training artifact review](../reports/training_artifact_review.md).

Grouped CV metrics are development diagnostics only (LR ROC-AUC 0.724758, RF 0.784523, XGBoost 0.786497). They are not final-test results, calibrated performance or a champion selection.

## Independent validation and calibration

The validation branch contains manifest-first sidecar ingestion, group-bootstrap sensitivity, threshold-free subgroup diagnostics, an independent LR challenger, permutation/PDP and bounded input-sensitivity probes. The current PR #11 workflow is not valid for the corrected bundle because it still downloads duplicate run 46135031900/artifact 15260665457 instead of corrected run 46134589735/artifact 15260620104. General CI [46152309313](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46152309313) and independent validation suite [46152309302](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46152309302) passed, but those checks do not replace the incorrectly pinned real-artifact sidecar assessment. Missingness stress is blocked pending an agreed serving policy; threshold-dependent fairness, calibration assessment, champion selection and final-test evaluation were not run.

Calibration requires a signed supervisor handoff, trusted Ed25519 key and protected `CREDITGUARD_TRUST_STORE_SHA256`. The latest preflight is unsigned and blocked; the trust store is empty; `real_calibration_authorized=false` and `serving_approved=false`. No real calibrator, threshold or champion exists. Owner authorization is required.

## Serving, Docker and monitoring

The serving PR defines FastAPI health/readiness, single/batch predictions, model metadata and metrics. The loader verifies hashes, manifests, feature order and explicit serving approval. The release branch still has a placeholder app. Current PR #10 head `ebcacb998f437b54d093a2f120958e077f91be2a` passed general CI [46155570850](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46155570850) and all serving validation jobs [46155570691](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46155570691). API/unit tests: 71 passed, 3 skipped. The real-artifact job verified corrected artifact 15260620104 / SHA256 `8c55a612...`, loaded all three fitted pipelines and checked API/offline probabilities to 1e-9 using new synthetic requests (3 passed). The Docker Compose smoke passed using a disposable synthetic model, including fail-closed HTTP 503. The identity calibrator in the API compatibility test is ephemeral and not a real approval. The synthetic serving-to-monitoring contract test passed in the API suite; no governed live monitoring feed is connected. PR #10 remains open and the integrated release branch app remains a placeholder.

Monitoring consumes separate governed reference/current feature-and-score batches; it rejects metadata-only API SQLite logs. Six deterministic scenarios are synthetic; their scores are proxies, not trained-model outputs. No live feed, production alert routing or automated action exists.

## CI and interview summary

The [environment and CI matrix](ENVIRONMENT_AND_CI_MATRIX.md) records runtime manifests, trigger behavior, the current verified workflow paths, resolved-environment evidence and specialist-workflow limitations.

PR #16 is merged into the partial release branch. Its shared CI installs the Python 3.11 development manifest, runs `pip check`, captures `pip freeze --all` and environment metadata, runs Ruff and the applicable pytest suite, acquires UCI, produces EDA, exports sidecars/DQ evidence, executes the notebook and uploads required outputs with 30-day retention. PR CI [46151521047](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46151521047) and post-merge release CI [46154681904](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46154681904) passed on the current release branch head. This still cannot exercise placeholders for the full model/validation/calibration/serving path.

For runnable commands and current limitations see [LOCAL_DEMO_RUNBOOK.md](LOCAL_DEMO_RUNBOOK.md). Technically, the design separates source preparation, leakage-aware model fitting, independent sidecar validation, signed calibration/selection, integrity-checked API scoring and a separately governed monitoring batch interface. The fitted preprocessing travels with the model. These component boundaries are partly verified but not fully integrated.

## Disclaimer

CreditGuard is not affiliated with, endorsed by, or sponsored by American Express. It does not use AmEx customer data and is not an AmEx model. It is educational research, not a production credit-decision system, lending policy, legal/regulatory validation or a recommendation for real credit decisions.
