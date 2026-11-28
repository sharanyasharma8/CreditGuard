# CreditGuard Architecture and Integration Status

**Status date:** 28 November 2026  
**Release score:** [60/100; the 90% gate is not met](RELEASE_READINESS_SCORECARD.md)

CreditGuard is an educational credit-default modelling and assessment framework. This document describes implementation on named workstream branches and the exact evidence available for those branches. It does not describe a single integrated deployment: the core implementation PRs remain open and unmerged, while `main` still contains the acquisition/EDA foundation and scaffold.

## Current component map

| Component | Main implementation | Current branch / PR | Current evidence | Integration status |
|---|---|---|---|---|
| Source acquisition and EDA | `scripts/download_data.py`, `scripts/run_eda.py`, `src/common` | `main`; extended on [#7](https://github.com/sharanyasharma8/CreditGuard/pull/7) | [Data CI 46147611839](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46147611839) | Acquisition/EDA present on main; complete preparation layer remains unmerged |
| Preparation, feature schema, grouped splits and sidecars | `src/development/data.py`, `features.py`, `sidecars.py`; `scripts/export_validation_sidecars.py` | `phase1/data-engineering`, [#7](https://github.com/sharanyasharma8/CreditGuard/pull/7) | [Sidecar artifact run 46137103698](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46137103698); current CI 46147611839 | Verified as a separate branch |
| Candidate training | `src/development/train.py`; `scripts/train_models.py` | `phase1/model-development`, [#5](https://github.com/sharanyasharma8/CreditGuard/pull/5) | [Controlled training 46134589735](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46134589735); [clean-load verifier 46135028121](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46135028121) | Controlled local branch integration only; no PR merge |
| Independent assessment | `src/validation/`; `scripts/run_validation_sidecar_assessment.py` | `phase2/validation-foundation`, [#11](https://github.com/sharanyasharma8/CreditGuard/pull/11) | [Independent validation addendum](https://github.com/sharanyasharma8/CreditGuard/blob/phase2/validation-foundation/reports/INDEPENDENT_VALIDATION_ADDENDUM.md); [current suite 46148097078](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46148097078) | Separate validation branch; limited to train/validation evidence |
| Calibration and selection controls | `src/development/calibrate.py`; `scripts/run_calibration.py` | `phase1/calibration-selection`, [#4](https://github.com/sharanyasharma8/CreditGuard/pull/4) | [Calibration preflight run 46141737851](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46141737851) | Signed preflight is blocked; no real calibration or threshold |
| Prediction API and container | `src/serving/`, `Dockerfile`, `docker-compose.yml` | `phase2/serving-api`, [#10](https://github.com/sharanyasharma8/CreditGuard/pull/10) | [Serving/Docker validation 46147158469](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46147158469) | API tests and liveness/blocked-readiness smoke pass; no real approved bundle |
| Portable calibration compatibility | `src/serving/model_loader.py`; `tests/api` | `phase2/calibration-serving-compat`, [#15](https://github.com/sharanyasharma8/CreditGuard/pull/15) | [Synthetic compatibility 46146962563](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46146962563) | Synthetic fixture only |
| Operational monitoring prototype | `src/monitoring/`; `scripts/simulate_drift.py` | `phase2/monitoring-repair`, [#12](https://github.com/sharanyasharma8/CreditGuard/pull/12) | [Six-scenario workflow 46147289807](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46147289807) | Simulated batch workflow only |
| CI and reproducibility | `.github/workflows/ci.yml`, `requirements-dev.txt` | `ci/release-readiness-audit`, [#16](https://github.com/sharanyasharma8/CreditGuard/pull/16) | [CI 46147347838](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46147347838) | General CI changes are in an open PR |
| Release documentation | README, this file, local runbook, scorecard | `docs/reproducible-project-guide`, [#17](https://github.com/sharanyasharma8/CreditGuard/pull/17) | [Prior docs CI 46147596682](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46147596682) | Documentation changes remain unmerged |

PR #18 was closed without merging. Its neutral project-standards document and document-presence test are incorporated into PR #17. Its stale README text is not carried forward. See [the solo-project presentation audit](SOLO_PROJECT_AUDIT.md).

## Logical workflow

```mermaid
flowchart TD
    A[UCI historical XLS] --> B[Acquisition manifest and SHA256]
    B --> C[EDA and source audit]
    C --> D[Prepared 21-feature table]
    D --> E[Group-aware 60/20/20 split]
    E --> F[Training-only grouped CV]
    F --> G[LR / Random Forest / XGBoost]
    G --> H[Hashed pipelines and raw validation probabilities]
    H --> I[Independent train/validation sidecars]
    I --> J[Independent train/validation assessment]
    H --> K[Signed supervisor authorization]
    K --> L[Validation-only calibration and threshold review]
    G --> M[Integrity-checked serving loader]
    L --> M
    M --> N[FastAPI and metadata-only prediction log]
    N --> O[Separate governed feature-and-score batch]
    O --> P[Reference/current monitoring]
    P --> Q[Simulated scenarios today; governed data feed not implemented]
```

The diagram describes intended data relationships, not a verified end-to-end runtime. The training workflow makes a temporary local integration of the data and model-development branches inside a GitHub Actions runner. It records the source branch SHAs and local integration commit but does not merge remote PRs or create a release branch. Calibration, final-test evaluation and serving approval are independent gated steps, not automatic consequences of training.

## Data and preparation contracts

### Source data

The source is UCI Machine Learning Repository dataset 350, *Default of Credit Card Clients*. Its observations concern Taiwanese credit-card clients and repayment/billing periods from April through September 2005. The downloaded workbook contains 30,000 rows and 25 columns, including ID and target. The source audit reported zero missing cells, 6,636 defaults (22.12%), 35 additional duplicate rows after the first when comparing all columns except ID, and several undocumented category/repayment codes. These are source-data facts, not model performance results.

Attribution: Yeh, I. (2009), *Default of Credit Card Clients* [Dataset], UCI Machine Learning Repository, [DOI 10.24432/C55S3H](https://doi.org/10.24432/C55S3H). The source record identifies CC BY 4.0. Acquisition, source URL and licence details are in [data/README.md](../data/README.md).

### Prepared feature schema

The serving/training matrix contains 21 columns in a fixed order:

`LIMIT_BAL, EDUCATION, AGE, PAY_1, PAY_2, PAY_3, PAY_4, PAY_5, PAY_6, BILL_AMT1, BILL_AMT2, BILL_AMT3, BILL_AMT4, BILL_AMT5, BILL_AMT6, PAY_AMT1, PAY_AMT2, PAY_AMT3, PAY_AMT4, PAY_AMT5, PAY_AMT6`.

Preparation renames source `PAY_0` to `PAY_1), maps EDUCATION values 0, 5 and 6 to 4 under its recorded rule, and retains negative bill values. ID, SEX and MARRIAGE are not predictive features. SEX and MARRIAGE remain separate aligned fields for descriptive subgroup assessment. Serving receives already-prepared values and does not repeat these transformations.

The split configuration is 60% train, 20% validation and 20% test with seed 42. Duplicate-feature groups are allocated to a single split, and the independent-validation export contains aligned row-keyed train/validation features, labels, sensitive attributes and group IDs. It does not export row-level test labels or test sidecars.

### Test-boundary caveat

The preparation process uses the complete target series to stratify and construct the partitions. Test features and sensitive attributes can exist in the split object, and aggregate test target counts/rates are retained in the split manifest. The downstream training interface uses training/validation labels only; the controlled model run did not use test outcomes for fitting, search, calibration, candidate selection or performance evaluation. No test predictions or test performance metrics are present. It is therefore inaccurate to say that test information was never touched.

The current data audit also found that all 17 repeated groups with three or four rows (55 rows total) were assigned to training; validation and test contain repeated pairs. There is no cross-split group leakage, but the effect of this allocation asymmetry on performance has not been measured. The source has no suitable observation timestamp for a genuine out-of-time split.

## Model training and artifact interfaces

The model-development workflow trains Logistic Regression, Random Forest and XGBoost with fitted preprocessing pipelines and five-fold group-aware cross-validation. The primary search score is negative log loss; ROC-AUC is reported as a secondary metric. The controlled run saved raw, uncalibrated probabilities for 6,000 validation rows per candidate.

The controlled run is [46134589735](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46134589735), artifact 15260620104. The paired clean-process verifier is [46135028121](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46135028121), artifact 15260038480. The three fitted candidate pipelines loaded in isolated scoring processes and reproduced the 6,000 saved validation probabilities each. The scoring subprocess blocked development-package imports. The parent verifier did import development data-preparation code to reconstruct the split; the no-development-import finding applies to the scoring subprocess.

The candidate manifests bind artifact checksums, model identity/version, source integration commit, dataset/split hashes and the canonical feature order. The three controlled files are standalone-loadable. The accompanying `mlflow.db` is present, but its run records reference runner-local artifact directories under `mlruns/`; those directories are not included in the bundle. Full MLflow store replay is therefore not verified. See the [training artifact review](../reports/training_artifact_review.md).

Training-only mean grouped-CV results:

| Candidate | Mean CV log loss | Mean CV ROC-AUC |
|---|---:|---:|
| Logistic Regression | 0.465180 | 0.724758 |
| Random Forest | 0.426555 | 0.784523 |
| XGBoost | 0.425370 | 0.786497 |

These are development metrics only. The Random Forest train-fold/held-out CV AUC gap is a generalisation-risk signal; none of these values is a final-test score, champion selection or calibration result.

## Independent validation boundary

The validation implementation reads checksummed sidecars and is kept separate from model-development functions. Its addendum reports group-aware bootstrap sensitivity, threshold-free subgroup descriptions, a fixed independent Logistic Regression challenger, grouped permutation importance, partial-dependence tables, repayment-code probes and a bounded monetary-input perturbation check.

It does **not** run threshold-dependent fairness metrics because no approved threshold exists. Missingness stress is blocked pending an agreed serving missing-value policy. Calibration assessment, threshold selection, champion selection and final-test performance are not run. See the [independent validation addendum](https://github.com/sharanyasharma8/CreditGuard/blob/phase2/validation-foundation/reports/INDEPENDENT_VALIDATION_ADDENDUM.md).

## Calibration security gate

The calibration implementation requires a signed supervisor handoff, an independently trusted Ed25519 key and the protected `CREDITGUARD_TRUST_STORE_SHA256` environment value matching the trusted-key file. The latest preflight is `preflight_blocked` and unsigned; the current trusted-key list is empty, `real_calibration_authorized=false` and `serving_approved=false`.

No real calibrator, selected operating threshold or champion exists. The raw/no-calibration eligibility question and final-test acceptance criteria also require owner review. See [calibration handoff](https://github.com/sharanyasharma8/CreditGuard/blob/phase1/calibration-selection/docs/CALIBRATION_HANDOFF.md) and [preflight report](https://github.com/sharanyasharma8/CreditGuard/blob/phase1/calibration-selection/reports/training_handoff_preflight_run_46134589735.json).

## Serving API and Docker

The serving branch exposes:

| Route | Purpose | Access |
|---|---|---|
| `GET /health` | Process liveness | Public |
| `GET /ready` | Approved, integrity-verified bundle readiness | Public |
| `POST /v1/predict` | Score one prepared row | API key |
| `POST /v1/predict/batch` | Score a batch of 1–1,000 rows | API key |
| `GET /v1/model/info` | Verified model/calibration metadata | API key |
| `GET /metrics` | Prometheus metrics | API key |

The loader requires an explicit model name and checks artifact hashes, manifests, the 21-feature contract, matching model/calibrator versions and hashes, portable calibration JSON and an explicit `serving_approved=true` marker. Risk-band boundaries must be supplied explicitly; the service does not infer a champion. The API SQLite log is metadata-only and does not store the model input vector.

The serving/Docker workflow verified API/artifact-integrity tests, an image build/size measurement, container liveness and fail-closed readiness. Without an approved bundle, `/health` succeeds and `/ready` returns HTTP 503 by design. PR #15 adds synthetic portable calibration-format compatibility only. It does not serve the real UCI-trained artifact through an approved calibration manifest.

## Monitoring contract

Monitoring compares separate reference/current CSV or Parquet files. Each governed batch requires the 21 prepared features, the probability actually emitted by the scoring path, a single model version and scoring timestamp. Optional outcomes require valid label-availability timestamps. The monitor does not ingest the API SQLite prediction log because that log contains no model input features.

The checked-in workflow generates six deterministic scenarios: `stable`, `mild_shift`, `strong_shift`, `prior_shift`, `pipeline_break` and `delayed_labels`. Synthetic fallback features and proxy probabilities are not generated by a trained CreditGuard model. Thresholds are provisional; no live telemetry, governed production feed, outcome join, alert routing or automated response is configured.

## CI, reproducibility and evidence

The release-engineering PR #16 standardizes general development CI on `requirements-dev.txt`, includes `pip check`, captures the resolved environment and keeps expensive real-data training opt-in and serialized. Specialist workflows remain separately scoped. Until PR #16 merges, the default branch still has the older ad-hoc scaffold CI installation.

The PR #17 [local runbook](LOCAL_DEMO_RUNBOOK.md) gives branch-specific instructions. The [release scorecard](RELEASE_READINESS_SCORECARD.md) lists exact runs and the weighted score; it records 60/100, below the required 90%. The [solo-project audit](SOLO_PROJECT_AUDIT.md) documents removal of account/AI task fiction from the current tree without rewriting history.

## Short technical-interview summary

CreditGuard separates the pipeline into five responsibilities: source acquisition and preparation; leakage-aware candidate training with grouped cross-validation; independent assessment from checksum-verified train/validation sidecars; fail-closed calibration and serving approval; and monitoring over a separate, governed batch contract. Fitted preprocessing travels with each model. Artifact manifests bind checksums and feature order. The API refuses readiness without a verified, approved model/calibrator bundle. Monitoring currently demonstrates behavior on labelled synthetic scenarios, not real traffic.

## Disclaimer

CreditGuard is not affiliated with, endorsed by, or sponsored by American Express. It does not use AmEx customer data and is not an AmEx model. It is an educational project, not a production credit-decision system, lending policy, regulatory validation or recommendation for real credit decisions.
