# CreditGuard

**Educational credit-risk assessment framework**

CreditGuard is a reproducible project for exploring credit-default modelling, independent model assessment, guarded score serving and simulated operational monitoring. It uses the public UCI **Default of Credit Card Clients** dataset. It is not an American Express product or model.

> **Important use boundary:** CreditGuard is not affiliated with, endorsed by, or sponsored by American Express. It does not use AmEx customer data. It is an educational research framework, not a production credit-decision system, lending policy, regulatory validation, or recommendation for real credit decisions.

## Current repository status

**The full implementation is not integrated into main.** As of 28 November 2026, main contains the official UCI acquisition and EDA foundation plus the original scaffold. Subsequent implementation work is held in separate, open pull requests. The branch and workflow links below identify what has actually been implemented and verified. Checking out main does not give you every component described here.

| Workstream | Implementation | Current status |
|---|---|---|
| Dataset acquisition and EDA | [main](https://github.com/sharanyasharma8/CreditGuard/tree/main) | Present on main; CI acquired and audited the official workbook and executed the EDA notebook |
| Preparation, grouped splits and validation sidecars | [PR #7](https://github.com/sharanyasharma8/CreditGuard/pull/7) | Implemented on phase1/data-engineering; open, not merged |
| Candidate model training | [PR #5](https://github.com/sharanyasharma8/CreditGuard/pull/5) | Implemented on phase1/model-development; draft, open, not merged |
| Calibration and selection controls | [PR #4](https://github.com/sharanyasharma8/CreditGuard/pull/4) | Implemented on phase1/calibration-selection; open, not merged; real calibration blocked |
| Independent validation | [PR #11](https://github.com/sharanyasharma8/CreditGuard/pull/11) | Implemented on phase2/validation-foundation; open, not merged; report has explicit blocked/not-run items |
| FastAPI serving and Docker image | [PR #10](https://github.com/sharanyasharma8/CreditGuard/pull/10) | Implemented on phase2/serving-api; open, not merged |
| Calibration-to-serving compatibility | [PR #15](https://github.com/sharanyasharma8/CreditGuard/pull/15) | Synthetic contract test on top of PR #10; open, not merged |
| Simulated monitoring | [PR #12](https://github.com/sharanyasharma8/CreditGuard/pull/12) | Six deterministic scenarios and CI checks implemented on phase2/monitoring-repair; open, not merged |

The training workflow locally integrates the model-development and data-engineering branches inside CI to execute training. It does not merge either branch or either pull request. There is not yet a single, merged, end-to-end implementation branch. See [architecture and integration status](docs/PROJECT_ARCHITECTURE.md) and the [local demo runbook](docs/LOCAL_DEMO_RUNBOOK.md) before running component-specific commands.



## Project standards and release evidence

The neutral development rules are in [docs/PROJECT_STANDARDS.md](docs/PROJECT_STANDARDS.md). The evidence-backed [release scorecard](docs/RELEASE_READINESS_SCORECARD.md) records **60/100**, below the 90% target. The [solo-project presentation audit](docs/SOLO_PROJECT_AUDIT.md) records the documentation cleanup and historical-provenance boundary.

PR #18 was closed without merging. Its neutral standards document and document-presence test have been incorporated into this documentation PR; its outdated README was not adopted.

## Dataset

The project uses the UCI Machine Learning Repository's [Default of Credit Card Clients dataset (dataset 350)](https://archive.ics.uci.edu/dataset/350/default%2Bof%2Bcredit%2Bcard%2Bclients). The records describe credit-card clients in Taiwan and repayment/billing observations from **April–September 2005**. The source is historical and does not represent current credit applicants or a modern financial institution's portfolio.

The source workbook contains 30,000 records and 25 columns (including the ID and target). The EDA audit recorded zero missing values, 6,636 defaults (22.12%), 35 extra duplicate rows after the first when comparing all fields except ID, and undocumented source codes requiring explicit treatment. These are source-data observations, not evidence of model performance.

Attribution: Yeh, I. (2009), *Default of Credit Card Clients* [Dataset], UCI Machine Learning Repository, [DOI 10.24432/C55S3H](https://doi.org/10.24432/C55S3H). The original study is Yeh and Lien (2009), *The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients*, *Expert Systems with Applications*. The UCI record lists CC BY 4.0; see [data/README.md](data/README.md) for source, licence and acquisition details.

Do not commit the raw workbook or generated processed data to Git. The acquisition script downloads the official archive, extracts the original XLS workbook and writes a manifest with locally computed SHA256 hashes. UCI does not publish an authoritative SHA256 for the archive; the computed hashes support file-integrity checks, not independent source authentication.

## Framework workflow and evidence

### 1. Data preparation

The data-engineering branch preserves the source workbook and creates a documented 21-feature model matrix. It maps source PAY_0 to model input PAY_1, recodes EDUCATION values 0, 5 and 6 to 4 under the documented preparation rule, and preserves negative bill amounts. ID, SEX and MARRIAGE are excluded from predictive features; SEX and MARRIAGE are kept separately for subgroup analysis.

The configured split is 60% training, 20% validation and 20% test, seed 42, with duplicate-feature groups kept within a single partition. The data branch exports row-keyed training and validation features, labels, sensitive attributes and group metadata for the independent reviewer. It deliberately does not persist a row-level test-label file or test validation sidecars.

**Boundary qualification:** the preparation process uses the complete target series to stratify and construct the partitions; test features and sensitive attributes are also materialised in the split object, and aggregate test class counts remain in split metadata. The model-training workflow does not use test outcomes for fitting, search, scoring, calibration or candidate selection. Do not describe this as “the test partition was never touched.” A test evaluation has not been authorised or performed.

The data handoff documents a representativeness limitation: all 17 repeated feature groups of size three or four (55 rows) were allocated to training in the current split, while validation and test contain repeated pairs. This is not cross-split leakage, but its impact on model performance has not been measured. See the [data pipeline handoff](https://github.com/sharanyasharma8/CreditGuard/blob/phase1/data-engineering/docs/DATA_PIPELINE_HANDOFF.md).

### 2. Candidate training

The model-development workflow trains three candidates: Logistic Regression, Random Forest and XGBoost. Preprocessing is held inside fitted scikit-learn pipelines; grouped cross-validation is used to reduce duplicate-group leakage. The controlled training run completed successfully:

- [Training run 46134589735](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46134589735), artifact 15260620104.
- [Paired clean-environment verifier 46135028121](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46135028121), artifact 15260038480. It verified clean-process artifact loading and exact reproduction of 6,000 validation predictions per candidate.

Training-only grouped-CV results (not final-test scores and not a champion ranking):

| Candidate | Mean CV log loss | Mean CV ROC-AUC |
|---|---:|---:|
| Logistic Regression | 0.465180 | 0.724758 |
| Random Forest | 0.426555 | 0.784523 |
| XGBoost | 0.425370 | 0.786497 |

These metrics are development evidence only. A CV metric does not select a champion, establish calibration or authorise serving. The duplicate training run 46135031900 is not the designated evidence run.

### 3. Independent validation

The independent validation workstream consumes separately exported, checksum-verified train/validation sidecars. It does not call development training functions. The completed [independent validation addendum](https://github.com/sharanyasharma8/CreditGuard/blob/phase2/validation-foundation/reports/INDEPENDENT_VALIDATION_ADDENDUM.md) covers the corrected training artifacts and reports the available diagnostics and their limits.

Verified work includes group-aware bootstrap sensitivity, descriptive threshold-free SEX/MARRIAGE/AGE subgroup performance, a fixed independent Logistic Regression challenger fit on training rows, grouped permutation importance, partial-dependence tables, repayment-code probes and a narrow monetary-input perturbation exercise. The challenger recorded five-fold group-aware CV ROC-AUC 0.7251 ± 0.0116 and frozen-validation ROC-AUC 0.7161. These are assessment results, not a model selection.

The report explicitly marks missingness stress as blocked because the serving missing-value policy is not established. Decision-threshold fairness metrics were not run because no approved threshold was supplied. Calibration fitting/assessment, threshold sweeps, champion selection and test evaluation were not run. The report is not a comprehensive validation, fairness certification, champion recommendation or serving approval.

### 4. Calibration and selection controls

The calibration code defines a validation-only workflow using group-aware out-of-fold Platt/isotonic comparisons, reliability diagnostics and weighted threshold analysis. Real execution is gated by a signed supervisor handoff, an independently trusted Ed25519 key, and a protected CREDITGUARD_TRUST_STORE_SHA256 value.

**Current gate state:** the trusted-key file is intentionally empty; the latest real-data preflight is preflight_blocked and unsigned; real_calibration_authorized=false and serving_approved=false. No real calibrator, selected threshold or champion has been produced. The policy question of whether raw/no-calibration may be selected also remains for owner review. Read the [calibration handoff](https://github.com/sharanyasharma8/CreditGuard/blob/phase1/calibration-selection/docs/CALIBRATION_HANDOFF.md) and [calibration policy note](https://github.com/sharanyasharma8/CreditGuard/blob/phase1/calibration-selection/docs/CALIBRATION_METHOD_POLICY_DECISION.md).

### 5. Serving

The serving branch provides a FastAPI contract for the 21 prepared input features, single and batch scoring, model metadata, health/readiness and Prometheus metrics. The loader verifies model/calibration manifests, SHA256 bindings, feature order and an explicit serving-approval marker. It requires the model name to be chosen explicitly; it does not infer a champion.

The API requires an API key for scoring and metadata endpoints. Its SQLite prediction log stores prediction metadata and a keyed customer-reference digest, not the 21 input features. The container build and API tests passed on the serving branch; its container check confirmed liveness succeeds while readiness correctly stays HTTP 503 without an approved bundle.

The separate [calibration-to-serving compatibility test](https://github.com/sharanyasharma8/CreditGuard/blob/phase2/calibration-serving-compat/docs/SERVING_CALIBRATION_COMPATIBILITY.md) found the portable JSON calibration format compatible with the loader to 1e-9 on a synthetic fixture. The real calibration exporter writes serving_approved=false; the serving loader requires true. The success-path fixture sets approval only in a disposable test copy. No real model/calibrator bundle has been approved for serving.

### 6. Simulated monitoring

The monitoring branch compares governed reference/current feature-and-score batches and produces Evidently HTML, JSON alerts and summaries. Its CI workflow successfully exercised six deterministic scenarios: stable, mild_shift, strong_shift, prior_shift, pipeline_break and delayed_labels.

These are **simulations**, not live telemetry or production drift findings. The synthetic fallback generator creates artificial features and proxy scores; it does not call a trained CreditGuard model. The monitor expects separately governed feature-and-score files. It intentionally rejects the current API SQLite log because that log does not store raw input features. The PSI, input-quality, performance and calibration alert cut-offs are provisional conventions, not validated production thresholds. See the [monitoring plan](https://github.com/sharanyasharma8/CreditGuard/blob/phase2/monitoring-repair/docs/monitoring_plan.md) and [monitoring input contract](https://github.com/sharanyasharma8/CreditGuard/blob/phase2/monitoring-repair/docs/monitoring_input_contract.md).

## Local setup and reproducibility

Python **3.11** is the target runtime. The commands below reproduce the acquisition/EDA foundation and all tests present in the checkout. They do not imply that the separate implementation PRs are integrated.

```bash
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell:
# .venv/Scripts/Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m pip check
ruff check .
pytest -q
python scripts/download_data.py
python scripts/run_eda.py
jupyter nbconvert --to notebook --execute notebooks/01_eda.ipynb --output /tmp/01_eda.executed.ipynb --ExecutePreprocessor.timeout=300
```

The same sequence in one shell command is:

```bash
python -m pip check && ruff check . && pytest -q && python scripts/download_data.py && python scripts/run_eda.py && jupyter nbconvert --to notebook --execute notebooks/01_eda.ipynb --output /tmp/01_eda.executed.ipynb --ExecutePreprocessor.timeout=300
```

The development manifest is a dependency declaration, not a hash-locked environment. PR #16 adds `pip check` and uploads the resolved `pip freeze --all`, Python and platform metadata from CI. Until PR #16 merges, the current `main` CI workflow still installs its scaffold dependencies directly. For exact setup and reproduction of each open component branch, including the liveness-only Docker demo, follow [docs/LOCAL_DEMO_RUNBOOK.md](docs/LOCAL_DEMO_RUNBOOK.md).

The command sequence above checks the current checkout only. It does **not** by itself perform controlled model training, real calibration, a final-test evaluation, a scoring-ready API demo or a serving-to-monitoring integration test.

For architecture and integration boundaries, see [docs/PROJECT_ARCHITECTURE.md](docs/PROJECT_ARCHITECTURE.md).

## Reports and handoffs

- [Dataset source, attribution and handling](data/README.md)
- [Data pipeline handoff and split limitations](https://github.com/sharanyasharma8/CreditGuard/blob/phase1/data-engineering/docs/DATA_PIPELINE_HANDOFF.md)
- [Controlled training run](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46134589735) and [clean-environment verification](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46135028121)
- [Calibration handoff and authorization controls](https://github.com/sharanyasharma8/CreditGuard/blob/phase1/calibration-selection/docs/CALIBRATION_HANDOFF.md)
- [Independent validation addendum](https://github.com/sharanyasharma8/CreditGuard/blob/phase2/validation-foundation/reports/INDEPENDENT_VALIDATION_ADDENDUM.md)
- [Refreshed training artifact review](https://github.com/sharanyasharma8/CreditGuard/blob/review/training-artifact-assessment/reports/training_artifact_review.md)
- [Serving artifact and API contract](https://github.com/sharanyasharma8/CreditGuard/blob/phase2/serving-api/docs/SERVING_HANDOFF.md)
- [Calibration/serving compatibility evidence](https://github.com/sharanyasharma8/CreditGuard/blob/phase2/calibration-serving-compat/docs/SERVING_CALIBRATION_COMPATIBILITY.md)
- [Monitoring plan](https://github.com/sharanyasharma8/CreditGuard/blob/phase2/monitoring-repair/docs/monitoring_plan.md) and [input contract](https://github.com/sharanyasharma8/CreditGuard/blob/phase2/monitoring-repair/docs/monitoring_input_contract.md)
- [Weighted release scorecard](docs/RELEASE_READINESS_SCORECARD.md) and [solo-project presentation audit](docs/SOLO_PROJECT_AUDIT.md)
- [Serving and Docker smoke](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46147158469), [six monitoring simulations](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46147289807), and [independent-validation suite](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46148097078)

## License and use

Review the repository licence and the UCI dataset licence before redistribution. The dataset must be attributed to UCI and its authors. Do not add customer data, credentials, private signing keys, raw data or generated model artifacts to Git.
