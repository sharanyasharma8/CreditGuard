# CreditGuard — Architecture and Integration Status

**Documentation snapshot:** 29 November 2026  
**Integrated implementation branch:** `release/creditguard-integrated`  
**Exact integrated release commit:** [`2f4046ae4a5311d0ffed22b84870469a9c8db11b`](https://github.com/sharanyasharma8/CreditGuard/commit/2f4046ae4a5311d0ffed22b84870469a9c8db11b)  
**Default branch:** `main`, currently `3d317cea2b3809fa43e9b44ccce4241f41125b08`; not reconciled with this release.

This document describes the code and evidence on the integrated release branch. A component tested on another branch is not treated as integrated functionality.

## 1. System overview

CreditGuard is an educational credit-default modelling and model-risk engineering project. Its data source is the UCI *Default of Credit Card Clients* dataset: 30,000 historical Taiwanese credit-card client records with repayment/billing observations from April–September 2005.

The intended system separates data preparation, model development, independent assessment, controlled calibration, serving and monitoring. Shared row-key, feature-order, duplicate-group and artifact-manifest contracts are used to keep the interfaces reproducible and auditable.

The full end-to-end path has **not** been verified in one release checkout. Data preparation, candidate training, guarded calibration and simulated monitoring are integrated. The independent-validation and FastAPI serving packages remain placeholders on this branch; their implementations have separate component-level verification on open PRs.

## 2. Intended workflow and actual release boundary

```mermaid
flowchart TD
    A[Official UCI workbook] --> B[Checksum and source audit]
    B --> C[EDA and documented transformations]
    C --> D[Canonical 21-feature matrix]
    D --> E[Duplicate-aware 60 / 20 / 20 split]
    E --> F[Group-aware candidate training]
    F --> G[Portable pipelines and manifests]
    G --> H[Validation scores and row-keyed sidecars]
    H --> I[Verifier-gated calibration]
    I --> J[Calibrator and threshold artifacts]
    J --> K[Serving approval gate]
    K --> L[FastAPI scoring prototype]
    L --> M[Governed feature-and-score batches]
    M --> N[Monitoring checks and reports]

    H -. separate, not integrated .-> V[Independent validation prototype]
    L -. separate, not integrated .-> S[Serving and Docker prototype]
```

The diagram shows the target component contracts, not a completed production path. The validation and serving branches are shown separately because their code has not been merged into this release branch. The dotted edges are not runtime integrations in the current checkout.

## 3. Branch and component status

| Component | Release-branch implementation | Verification and boundary |
|---|---|---|
| Acquisition and EDA | Integrated: `src/common/`, `scripts/download_data.py`, `scripts/run_eda.py` | Covered by release CI on the exact release commit. Data is generated locally/within CI and is not committed. |
| Preparation and split evidence | Integrated: `src/development/data.py`, `features.py`, `sidecars.py`, `dq01.py` and `scripts/export_validation_sidecars.py` | Canonical feature contract, deterministic grouped split, row-keyed train/validation sidecars and DQ-01 evidence are covered by release CI. |
| Candidate training | Integrated: `src/development/train.py` and model configuration | Group-aware CV and fitted artifact export are implemented. Controlled training and clean-process artifact evidence are frozen; no new training run is needed for this documentation. |
| Independent validation | `src/validation/` is placeholder code on this branch | The separate [PR #11](https://github.com/sharanyasharma8/CreditGuard/pull/11) contains the independent implementation and controlled-sidecar assessment. It remains open/unmerged. |
| Calibration and authorization | Integrated: `src/development/calibrate.py`, `calibration_contract.py`, `calibration_security.py`, `scripts/run_calibration.py` and `.github/workflows/calibration-production.yml` | Security and workflow tests pass on the release head. Real processing is blocked until owner-controlled trust and signed-handoff prerequisites are satisfied. |
| FastAPI serving and Docker | `src/serving/` is placeholder code on this branch; no serving runtime is integrated here | The separate [PR #10](https://github.com/sharanyasharma8/CreditGuard/pull/10) contains the FastAPI, artifact-loader and Docker prototype. Its synthetic and component tests passed on its own head; it remains open/unmerged. |
| Monitoring | Integrated: `src/monitoring/`, `scripts/simulate_drift.py` | Governed-batch runner and deterministic synthetic scenarios are present. There is no live feed, alert routing or production action. |

The default `main` branch remains distinct from `release/creditguard-integrated`. A successful workflow on the release branch does not establish that the same implementation is available on `main`.

## 4. Data acquisition and preparation

### Source and lineage

The project downloads the official [UCI dataset 350](https://archive.ics.uci.edu/dataset/350/default%2Bof%2Bcredit%2Bclients). The source workbook contains 30,000 rows and 25 columns, including the identifier and target. The acquisition workflow records the retrieved archive/workbook checksums and source metadata. UCI does not publish an authoritative SHA256 for the workbook; the locally computed digest supports subsequent integrity checks but is not an independent authenticity proof.

The original workbook is preserved. Generated source, processed data and report files are written beneath `data/` and `reports/`; they are not committed to Git.

### Canonical feature contract

The predictive input contains 21 columns, in this order:

- `LIMIT_BAL`, `EDUCATION`, `AGE`
- `PAY_1` through `PAY_6`
- `BILL_AMT1` through `BILL_AMT6`
- `PAY_AMT1` through `PAY_AMT6`

Source `PAY_0` is mapped to `PAY_1`. The documented `EDUCATION` and `MARRIAGE` recodes are applied to a working copy. Negative bill/payment amounts are retained. `ID` is lineage metadata and is excluded from prediction. `SEX` and `MARRIAGE` are excluded from the model matrix and retained in separate row-aligned sensitive-attribute data.

### Group-aware split and test-data boundary

The configured split is stratified 60/20/20 with seed 42. Duplicate groups are keyed by a SHA256 digest of all 21 processed predictive features; the key excludes ID, target, SEX and MARRIAGE. Groups with conflicting labels are kept intact rather than collapsed.

The split-construction process uses the complete target series for stratification. Test features and sensitive attributes are present in the split object, and aggregate test class counts/rates remain in split evidence. The downstream `DataSplits` interface deliberately has no `y_test`; the exported row-keyed sidecars contain train and validation only. No row-level test-label sidecar is created. The training workflow uses training rows for fitting/search and validation rows for frozen validation predictions. Test outcomes are not used for model fitting, tuning, calibration, candidate selection or performance reporting. No final-test evaluation has been authorised or reported.

### DQ-01: concentration of larger duplicate groups

For the configured seed, all 17 repeated feature groups of size three or four (55 rows) are allocated to training. The 55 rows are 0.306% of the 18,000-row training set and have a 30.91% default rate versus 22.12% across training. Thirteen of the 17 groups have conflicting labels; sensitive attributes also vary within several identical-feature groups.

This is not cross-split duplicate leakage: groups remain intact. It is a representativeness/challenge limitation caused by the documented deterministic greedy allocation heuristic, which has no explicit group-count or group-size balancing objective. The evidence does not quantify performance or fairness impact. The recorded disposition is to retain the allocator and carry the issue into grouped development diagnostics and independent challenge rather than impose an arbitrary quota. See [DQ-01 training evidence](DQ01_TRAINING_EVIDENCE.md) and the [data-pipeline contract](DATA_PIPELINE_HANDOFF.md).

## 5. Group-aware candidate model development

The integrated development package implements three candidates:

- Logistic Regression
- Random Forest
- XGBoost

All use group-aware cross-validation with duplicate-group IDs. Preprocessing remains inside the cross-validation estimator so it is fitted on each fold's training rows. Negative log loss is the primary search metric; ROC-AUC is recorded as a secondary metric. XGBoost uses an inner group-isolated early-stopping split within each outer training fold; the outer validation fold is not used for early stopping.

The exported inference artifacts are standard fitted scikit-learn pipelines containing the fitted preprocessing step and estimator. The training-only XGBoost wrapper is not serialized. Each manifest records the model name/version, artifact SHA256, canonical feature order, source/training provenance, dependency/runtime metadata and test-data safety field.

**Controlled evidence (frozen; no retraining performed for this documentation):**

- Training workflow [46134589735](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46134589735), artifact `15260620104`, archive SHA256 `8c55a6120edb20ba06135f20638a72c38d00097556d7d33601daa3e2d4074449`.
- Clean-process verifier [46135028121](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46135028121), artifact `15260038480`. All three pipelines loaded in fresh scoring processes with development-package imports blocked and reproduced 6,000 validation predictions per candidate.

This establishes standalone model-file portability and prediction parity in the recorded environment. It does not establish a fully replayable MLflow tracking store, a selected champion, calibrated performance, final-test performance or serving authorization.

## 6. Independent validation — separate branch

The independent-validation implementation is on [PR #11](https://github.com/sharanyasharma8/CreditGuard/pull/11), branch `phase2/validation-foundation`, head `fec48fe6149de2f5f2bd3437bcc345802b4562f4`. The current release `src/validation/` files remain placeholders; this implementation must not be represented as merged or callable from the release application.

On that separate head, the recorded component evidence is:

- [Repository CI 46159379563](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46159379563): Ruff and the applicable full repository suite passed; reported 334 passed.
- [Independent validation 46159379555](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46159379555): synthetic validation/gate suite passed; reported 96 passed.
- [Independent sidecar assessment 46159379571](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46159379571): selected controlled artifacts and train/validation sidecars were integrity-checked; clean-process portability and grouped challenge diagnostics passed.
- [Group bootstrap 46159379686](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46159379686): frozen duplicate-group uncertainty workflow passed.

The independent assessment used the controlled training artifact and verified train/validation sidecars. It did not retrain models or use final-test outcomes. Missingness stress remains blocked pending an agreed serving missing-value policy. Threshold-dependent fairness, real calibration assessment, threshold selection, champion selection and final-test evaluation were not run. The branch report is marked PASS WITH LIMITATIONS, not a comprehensive validation or fairness certification.

## 7. Guarded calibration and authorization

The calibration implementation is integrated into the release branch. It supports validation-only comparison of raw, Platt-scaled and isotonic probabilities, group-held-out calibration diagnostics, reliability reporting and registered threshold-cost analysis.

Before any real score or label payload is read, the protected runner verifies the signed training handoff, trusted Ed25519 public key, GitHub OIDC runtime identity, declared producer-artifact checksums, candidate model/manifest digests, feature order and provenance. Public calibration/persistence interfaces reject direct caller-supplied data or writes; calculation and persistence require a verifier-issued authorization capability.

**Actual gate state:**

- `config/trusted_supervisor_keys.json` contains an empty trusted-key list.
- No accepted, supervisor-signed real training handoff is present.
- The `calibration-production` GitHub Environment still requires owner configuration with independent reviewers and protected-`main` deployment restrictions.
- The production workflow is configured for protected `main`; the presence of the workflow on this release branch does not mean the external environment settings are in place.
- No real calibrator, selected threshold, approved champion or serving approval has been produced.

The owner must independently review/provision the public trust key and update its source-controlled digest, configure the protected environment, review the frozen producer artifacts and obtain the supervisor-signed handoff. The private signing key must remain outside the repository.

**Provenance limitation:** the calibration verifier validates the signed handoff's declared workflow/run/artifact identifiers, digest fields and commit relationships. It does not independently query the GitHub Actions API to resolve every run/artifact identifier or re-download/re-hash the producer archive at calibration time. Those provenance claims remain signed supervisor assertions. See [calibration handoff and security contract](CALIBRATION_HANDOFF.md).

No calibration operation is authorised by passing synthetic security tests. The workflow's existence or a successful CI run is not an approval.

## 8. FastAPI serving and Docker — separate prototype

The serving prototype is on [PR #10](https://github.com/sharanyasharma8/CreditGuard/pull/10), branch `phase2/serving-api`, head `ebcacb998f437b54d093a2f120958e077f91be2a`. The release `src/serving/` modules remain placeholders; the API is not part of the integrated release runtime.

The separate prototype defines:

- FastAPI liveness/readiness, model metadata, single prediction and batch prediction routes, plus Prometheus-style metrics.
- Authenticated scoring/metadata access, rate limiting and request/schema checks for the canonical 21 features.
- An integrity-checking loader that validates model/manifest SHA256 bindings, supported estimator formats, runtime compatibility, feature order, input constraints and explicit `serving_approved` state before loading.
- Portable identity, Platt and isotonic calibration in a serving-compatible JSON format, without importing development calibration classes or loading a Python pickle for the calibrator.
- Metadata-only SQLite prediction logging; raw feature payloads are not written to that log.
- Docker/Compose demo that mounts model artifacts read-only at runtime rather than baking them into the image. The prototype runs as a non-root user and is designed to fail readiness closed if approval or artifact integrity is missing.

On the exact separate PR #10 head, [serving validation 46155570691](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46155570691) passed all serving jobs and [repository CI 46155570850](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46155570850) passed the applicable full suite (175 passed, 3 skipped). The API/artifact suite reported 71 passed, 3 skipped; the dedicated corrected-artifact check loaded each of the three frozen model pipelines and matched API/offline probabilities to (10^{-9}) on newly generated synthetic feature rows.

The Docker demonstration used a disposable synthetic model, not an approved production model. It built a 616 MiB image, ran as UID 10001, verified authenticated synthetic prediction and metadata-only logging, and returned readiness HTTP 503 after the disposable manifest's approval flag was withdrawn. These are component smoke-test observations, not production SLOs or deployment evidence. No production customer data, real signed calibrator or owner-approved serving manifest was used.

## 9. Operational monitoring

The integrated monitoring package consumes separate, governed reference/current CSV or Parquet batches. It does not consume raw API SQLite prediction logs: those logs intentionally do not contain the full model input features, and the monitoring contract rejects them as a substitute.

The runner checks:

- Input schema, missing/non-finite values and documented feature ranges.
- Feature and score population stability using PSI.
- Changes in mean predicted default probability.
- Delayed-label metrics when labels and explicit label-availability timestamps are supplied, including calibration/performance checks.
- Subgroup TPR gaps when the required labels and sensitive-group fields are present.
- Optional API error-rate and p95-latency summaries supplied separately.

It can produce an Evidently HTML report, structured JSON alerts and a run summary. The six stable/shift/break/delayed-label scenarios are deterministic synthetic demonstrations; their scores are proxies and are not outputs from the trained CreditGuard candidates.

The checked-in thresholds have `status: provisional`. They are illustrative monitoring conventions, not validated operating limits or approved policy. There is no live feed, production alert routing, automatic remediation or deployed monitor.

## 10. Reproducibility and testing

Python 3.11 is the target runtime. The integrated CI workflow installs `requirements-dev.txt`, runs `pip check`, captures resolved dependency/runtime metadata, runs Ruff and pytest, downloads the official UCI workbook, generates EDA, exports grouped split/sidecar/DQ-01 evidence, executes the EDA notebook and uploads evidence artifacts.

The exact release commit `2f4046ae4a5311d0ffed22b84870469a9c8db11b` passed:

- [CreditGuard CI 46159280986](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46159280986): dependency checks, environment capture, lint, tests, UCI acquisition, EDA, split/sidecar/DQ-01 export, notebook execution and artifact uploads.
- [Model training checks 46159280978](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46159280978): model-development lint, compilation and model test suite.

Local reproduction of the integrated data workflow:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m pip check
ruff check .
pytest -q
python scripts/download_data.py
python scripts/run_eda.py
PYTHONPATH=src python scripts/export_validation_sidecars.py
```

The local test suite verifies the current checkout; it does not turn branch-only validation/serving code into integrated release components. The controlled training artifact is frozen evidence and must not be regenerated for documentation. No final-test evaluation is part of this runbook.

## 11. Owner approvals and release blockers

| Gate | Current state | Owner action |
|---|---|---|
| Trusted supervisor key | Empty trust store | Independently approve the public key; update the key file and pinned digest in a reviewed change |
| Protected calibration environment | External configuration not established by repository code | Configure required reviewers and protected-`main` deployment restrictions in GitHub |
| Signed training handoff | No accepted signed handoff | Review the controlled producer evidence and sign the exact handoff |
| Calibration and threshold | Not run on real data | Run only after the verifier accepts the signed handoff and trust configuration; review methodology and resulting diagnostics |
| Champion/model approval | Not selected/approved | Independent model-risk review and supervisor decision under registered criteria |
| Serving approval | `serving_approved=false`; no approved bundle | Approve the exact model/calibrator pairing and publish the separately authorized manifest |
| Independent-validation integration | Separate PR #11 remains open | Complete integration review and verify the combined release checkout |
| Serving/Docker integration | Separate PR #10 remains open | Complete integration review and verify the combined release checkout |

No test, merge, workflow success or synthetic fixture substitutes for these owner-controlled decisions.

## 12. Intended-use boundary

CreditGuard is a portfolio engineering exercise using historical Taiwanese credit-card data from 2005. It is not an American Express system, does not use AmEx customer data, has not been deployed in a real lending environment and does not establish legal or regulatory compliance. It does not authorise real credit decisions. No final-test performance, approved champion, real calibration, production serving or live monitoring result is claimed.
