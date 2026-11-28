# CreditGuard

**An educational credit-risk modelling and model-governance portfolio project.**

CreditGuard explores how a credit-default model can be developed reproducibly, independently challenged, subjected to controlled calibration, served behind integrity checks and monitored using governed data batches. It uses the public UCI *Default of Credit Card Clients* dataset, which describes Taiwanese credit-card clients in 2005.

CreditGuard is not an American Express model, does not use American Express customer data, and is not a production lending system or regulatory validation.

## Implementation branch and status

**Documentation snapshot:** 29 November 2026  
**Integrated implementation branch:** [`release/creditguard-integrated`](https://github.com/sharanyasharma8/CreditGuard/tree/release/creditguard-integrated)  
**Integrated release commit:** [`2f4046ae4a5311d0ffed22b84870469a9c8db11b`](https://github.com/sharanyasharma8/CreditGuard/commit/2f4046ae4a5311d0ffed22b84870469a9c8db11b)

The repository's default branch is `main` at `3d317cea2b3809fa43e9b44ccce4241f41125b08`. It has not been reconciled with the integrated release. This documentation describes the implementation on `release/creditguard-integrated`; it does not imply that all of the functionality below is present on `main`.

| Area | Status on the integrated release branch |
|---|---|
| UCI acquisition, audit, EDA, feature preparation, grouped splits and train/validation sidecars | **Integrated.** Reproducible data workflow and evidence export are covered by release CI. |
| Candidate model development | **Integrated.** Logistic Regression, Random Forest and XGBoost training code uses group-aware cross-validation and fold-local preprocessing. The controlled model artifacts are retained as workflow evidence, not committed model binaries. |
| Independent model validation | **Separate prototype; not integrated.** The release `src/validation/` modules remain placeholders. The independent implementation and controlled-sidecar assessment are on [PR #11](https://github.com/sharanyasharma8/CreditGuard/pull/11). |
| Calibration and authorization | **Guarded implementation integrated.** The verifier, signed-handoff contract, OIDC checks and validation-only calibration workflow are present. Real calibration remains blocked because the trusted-key store is empty and no signed supervisor handoff exists. |
| FastAPI serving and Docker | **Separate prototype; not integrated.** The release `src/serving/` modules remain placeholders. The API, artifact-loader and Docker demonstration were tested on [PR #10](https://github.com/sharanyasharma8/CreditGuard/pull/10). |
| Monitoring | **Integrated prototype.** Governed-batch checks and six deterministic simulations are present. They are not connected to live telemetry; thresholds remain provisional. |

There is no verified end-to-end run of data preparation → training → independent validation → calibration → API serving → monitoring in one release checkout. Component-level workflow success and synthetic demonstrations are reported separately from integrated release functionality.

## Problem and intended use

The project uses the UCI [Default of Credit Card Clients dataset (dataset 350)](https://archive.ics.uci.edu/dataset/350/default%2Bof%2Bcredit%2Bclients), cited as Yeh (2009), DOI [10.24432/C55S3H](https://doi.org/10.24432/C55S3H). The source describes 30,000 records from Taiwan and repayment/billing observations from April through September 2005.

The project is intended to demonstrate engineering and model-risk practices: traceable data preparation, grouped model development, independent challenge, controlled calibration, artifact integrity, fail-closed serving design and operational monitoring. It is not intended to make credit decisions or establish suitability for a current population, another geography or any financial institution.

## Workflow

1. **Acquire and audit the source.** `scripts/download_data.py` downloads the official UCI workbook and records local file-integrity metadata. `scripts/run_eda.py` creates the exploratory tables and figures.
2. **Prepare the model data.** The pipeline applies documented mappings and recodes, creates the canonical 21-feature matrix and creates deterministic, stratified 60/20/20 partitions with duplicate-feature groups kept intact. It exports row-keyed train/validation sidecars.
3. **Develop candidate models.** The integrated training package fits Logistic Regression, Random Forest and XGBoost candidates using group-aware cross-validation. Preprocessing is fitted inside each fold. Fitted inference pipelines are exported with manifests containing hashes, feature order and provenance.
4. **Challenge independently.** A separate validation implementation consumes the exported sidecars and model artifacts without importing development code. It has component-level verification on PR #11, but has not been merged into this release branch.
5. **Calibrate only after authorization.** The integrated workflow supports validation-only Platt/isotonic comparison and threshold-cost analysis, but real score/label processing is gated by the signed supervisor handoff, trusted public key and protected workflow identity. Those owner-controlled prerequisites are not yet met.
6. **Serve through an integrity-checked API.** A separate FastAPI prototype validates model and calibration manifests, checks hashes and feature contracts, and fails readiness closed without serving approval. It has synthetic Docker and API verification on PR #10, but is not integrated here.
7. **Monitor governed batches.** The integrated monitoring prototype compares reference/current feature-and-score batches, runs data-quality and stability checks, and emits HTML/JSON evidence. Its published scenarios are simulations, not live monitoring.

## Data contract and safeguards

The predictive matrix contains 21 features in a fixed order: `LIMIT_BAL`, `EDUCATION`, `AGE`; `PAY_1`–`PAY_6`; `BILL_AMT1`–`BILL_AMT6`; and `PAY_AMT1`–`PAY_AMT6`.

- Source `PAY_0` maps explicitly to model feature `PAY_1`. The documented education/marriage recodes are applied on a working copy; negative bill and payment amounts are retained.
- `ID` is used for row lineage, not prediction. `SEX` and `MARRIAGE` are excluded from model inputs and preserved separately for subgroup assessment.
- Duplicate groups are identified from the processed 21-feature vector. A group remains in one partition even when its members have conflicting outcomes or different sensitive attributes.
- The configured split is stratified 60/20/20 with seed 42. The complete target series is used to construct the stratified split, and test features/sensitive attributes are materialised in the split object. The downstream `DataSplits` interface deliberately exposes no `y_test`; no row-level test-label sidecar is exported. Aggregate test class counts/rates remain in split evidence.
- Test outcomes are not used for model fitting, search, calibration, candidate selection or performance reporting. No final-test evaluation is authorised or claimed.

**DQ-01 limitation:** all 17 repeated feature groups of size three or four (55 rows) are allocated to the training partition under the configured split. Thirteen groups contain conflicting labels. Those 55 rows are 0.306% of training rows and have a 30.91% default rate, compared with 22.12% across training. This is an allocation-representativeness concern, not cross-split duplicate leakage. Its effect on model performance or subgroup outcomes has not been measured. The documented disposition is to retain the grouped allocator and carry the finding into model challenge rather than impose an unsupported group quota. See [the DQ-01 evidence addendum](docs/DQ01_TRAINING_EVIDENCE.md) and [data-pipeline contract](docs/DATA_PIPELINE_HANDOFF.md).

The source has no suitable observation timestamp for an out-of-time split. Findings from this historical population should not be generalised to current applicants or other institutions.

## Reproduce the integrated data workflow

Python 3.11 is the target runtime. From the repository root:

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell
# .venv\\Scripts\\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m pip check

ruff check .
pytest -q

python scripts/download_data.py
python scripts/run_eda.py
PYTHONPATH=src python scripts/export_validation_sidecars.py
```

To execute the exploratory notebook after generating the data:

```bash
jupyter nbconvert --to notebook --execute notebooks/01_eda.ipynb --output /tmp/01_eda.executed.ipynb --ExecutePreprocessor.timeout=300
```

The scripts write the source workbook, split evidence, sidecars and generated reports under `data/` and `reports/`. These generated files and model binaries are not committed. The development manifest is a dependency declaration, not a hash-locked environment.

The controlled model-training workflow is retained as frozen evidence. **Do not rerun training simply to reproduce this documentation or to obtain a new metric.** Real calibration, final-test evaluation and serving approval are not part of the local reproduction sequence.

## Verification evidence

**Integrated release head** `2f4046ae4a5311d0ffed22b84870469a9c8db11b` passed both workflows below:

- [CreditGuard CI — run 46159280986](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46159280986): dependency installation and `pip check`, environment capture, Ruff, applicable pytest suite, official UCI acquisition, EDA generation, sidecar/DQ-01 evidence export, notebook execution and evidence upload passed.
- [Model training checks — run 46159280978](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46159280978): model-development lint, compilation and model-development tests passed.

**Frozen model artifact evidence:**

- Controlled training: [run 46134589735](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46134589735), artifact **15260620104**, archive SHA256 `8c55a6120edb20ba06135f20638a72c38d00097556d7d33601daa3e2d4074449`.
- Clean-process verification: [run 46135028121](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46135028121), artifact **15260038480**. All three standalone candidate pipelines loaded in clean scoring processes and reproduced 6,000 validation predictions per candidate. This is portability evidence, not a champion decision or final-test result.

**Separate component-level evidence (not release integration):**

- Independent validation PR #11 head `fec48fe6149de2f5f2bd3437bcc345802b4562f4`: [repository CI 46159379563](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46159379563), [independent-validation suite 46159379555](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46159379555), [controlled-sidecar assessment 46159379571](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46159379571), and [group-bootstrap analysis 46159379686](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46159379686) passed on that separate branch. PR #11 remains open and its code is not part of this release checkout.
- Serving PR #10 head `ebcacb998f437b54d093a2f120958e077f91be2a`: [API/serving validation 46155570691](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46155570691) and [repository CI 46155570850](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46155570850) passed on that separate branch. The API suite reported 71 passed and 3 skipped; the dedicated corrected-artifact check loaded all three frozen models and verified synthetic API/offline prediction parity. Docker Compose smoke used a disposable synthetic model and verified non-root execution and fail-closed readiness. PR #10 remains open and its code is not part of this release checkout.

## Repository map

| Location | Responsibility |
|---|---|
| `src/common/` | Shared configuration, schemas, data audit and I/O |
| `src/development/` | Feature preparation, group-aware candidate training and guarded calibration |
| `src/validation/` | Independent validation interface; implementation remains a placeholder on this release branch |
| `src/serving/` | Serving interface; implementation remains a placeholder on this release branch |
| `src/monitoring/` | Governed-batch quality, stability and simulated monitoring |
| `scripts/` | Acquisition, EDA, sidecar export, calibration and monitoring entry points |
| `notebooks/` | Exploratory analysis |
| `config/` | Training, validation, monitoring and authorization configuration |
| `docs/` | Architecture, data contracts, calibration handoff and evidence boundaries |
| `tests/` | Integrated and synthetic component tests |

## Explicit non-claims

CreditGuard has not been deployed in a real lending environment, has not made customer credit decisions and does not establish regulatory compliance. No real calibration, empirical operating threshold, approved champion or serving authorization exists. Monitoring results are simulated. The dataset is not AmEx data and the project is not affiliated with, endorsed by or sponsored by American Express.
