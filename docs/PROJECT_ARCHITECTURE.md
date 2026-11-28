# CreditGuard architecture and execution boundaries

**Status date: 28 November 2026**

CreditGuard is an educational credit-default modelling and assessment framework. The code is developed in separate workstream branches. The workstream PRs described here are open and unmerged; the current main branch does not contain the complete workflow. The diagram describes the components that have been implemented and verified independently, not a single integrated deployment.

## Component and integration map

| Component | Code location on implementation branch | Branch / PR | Verification evidence |
|---|---|---|---|
| Official data acquisition and EDA | scripts/download_data.py, scripts/run_eda.py, src/common | main; data workstream extended in #7 | Data CI run [46137103698](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46137103698) |
| Preparation, feature schema, grouped splits, sidecars | src/development/data.py, features.py, sidecars.py; scripts/export_validation_sidecars.py | phase1/data-engineering, [PR #7](https://github.com/sharanyasharma8/CreditGuard/pull/7) | Same data CI run; source revision 59030e946ec74b5ddda1934f07c44ea5c15f1b41 |
| Candidate model training | src/development/train.py; scripts/train_models.py | phase1/model-development, [PR #5](https://github.com/sharanyasharma8/CreditGuard/pull/5) | Training [run 46134589735](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46134589735) |
| Clean model artifact loading and validation prediction parity | controlled training artifact and clean scoring subprocess | training/verifier workflows | [Verifier run 46135028121](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46135028121) |
| Independent assessment | src/validation; scripts/run_validation_sidecar_assessment.py | phase2/validation-foundation, [PR #11](https://github.com/sharanyasharma8/CreditGuard/pull/11) | [Independent validation addendum](https://github.com/sharanyasharma8/CreditGuard/blob/phase2/validation-foundation/reports/INDEPENDENT_VALIDATION_ADDENDUM.md) and its linked workflows |
| Calibration and model-selection controls | src/development/calibrate.py; scripts/run_calibration.py | phase1/calibration-selection, [PR #4](https://github.com/sharanyasharma8/CreditGuard/pull/4) | Unsigned preflight only; real run is blocked |
| Prediction API and container | src/serving; Dockerfile; docker-compose.yml | phase2/serving-api, [PR #10](https://github.com/sharanyasharma8/CreditGuard/pull/10) | [Serving CI run 46136649428](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46136649428) |
| Portable calibration compatibility | src/serving/model_loader.py; tests/api | phase2/calibration-serving-compat, [PR #15](https://github.com/sharanyasharma8/CreditGuard/pull/15) | [Compatibility run 46070948250](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46070948250) |
| Operational monitoring prototype | src/monitoring; scripts/simulate_drift.py | phase2/monitoring-repair, [PR #12](https://github.com/sharanyasharma8/CreditGuard/pull/12) | [Six-scenario workflow 46134589198](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46134589198) |

The training workflow performs a temporary, local integration of the model-development branch with the data-engineering branch inside the GitHub Actions runner. Its provenance records the contributing branch revisions and local integration commit. It does not update remote branches or merge pull requests. Do not infer that the application has been assembled just because each component has its own successful CI run.

## End-to-end conceptual flow

~~~mermaid
flowchart TD
    A[Official UCI historical XLS] --> B[Download manifest and SHA256]
    B --> C[EDA and source audit]
    C --> D[Preparation and 21 model features]
    D --> E[60 / 20 / 20 grouped split evidence]
    E --> F[Training-only grouped CV]
    F --> G[Logistic Regression / Random Forest / XGBoost]
    G --> H[Raw validation predictions and model manifests]
    H --> I[Independent train / validation sidecars]
    I --> J[Independent train-validation assessment]
    H --> K[Signed supervisor handoff gate]
    K --> L[Validation-only calibration and threshold analysis]
    L --> M[Portable calibrator and approval manifest]
    G --> N[Integrity-checked FastAPI loader]
    M --> N
    N --> O[Prediction API and metadata-only SQLite log]
    O --> P[Separately governed feature-and-score batch]
    P --> Q[Reference/current monitoring]
    Q --> R[Explicitly simulated scenarios or future governed data]
~~~

The dashed governance boundaries are represented in the implementation by checksums, manifests, signed authorization contracts and fail-closed readiness rather than by an automatic pipeline trigger. Calibration, final test evaluation and serving approval are not automatic consequences of training success.

## 1. Source data and preparation

### Source

The source is UCI Machine Learning Repository dataset 350, Default of Credit Card Clients. It describes a Taiwanese credit-card client sample with repayment and billing periods spanning April–September 2005. It is a historical, single-source dataset, not a representative sample of current lending applicants. The source, licence, attribution and acquisition behavior are in [data/README.md](../data/README.md).

The EDA audit verified 30,000 rows and 25 source columns (including ID and target), zero missing values, 6,636 default observations (22.12%), 35 extra duplicate rows excluding ID, and undocumented categorical/repayment codes. This is a description of the downloaded source workbook, not proof of a model's predictive quality.

### Preparation contract

The data workstream prepares a canonical 21-column predictive matrix in this order:

1. LIMIT_BAL, EDUCATION, AGE
2. PAY_1 through PAY_6
3. BILL_AMT1 through BILL_AMT6
4. PAY_AMT1 through PAY_AMT6

Source PAY_0 is mapped to model PAY_1. EDUCATION codes 0, 5 and 6 are recoded to 4 under the documented preparation rule. Negative bill amounts are retained. ID is removed from the predictive matrix. SEX and MARRIAGE are excluded from model features and retained separately for descriptive subgroup analysis. The API accepts already-prepared input and does not repeat these transformations.

The partition contract is 60% training, 20% validation and 20% test, seed 42. Duplicate-feature groups are assigned wholly to one split. The exported training/validation sidecars have canonical row keys, aligned labels and subgroup fields. The independent validation implementation checks sidecar manifests, file hashes, row-key membership, feature order and group isolation without importing the development package.

### Test-data qualification

The data preparation process uses the complete target column to stratify and construct the partitions. The split object can materialise test features and sensitive attributes, and aggregate test class counts/rates remain in split metadata. The downstream training interface deliberately exposes y_train and y_validation but no y_test, and model training uses training/validation only. The current evidence supports the statement that test outcomes were not used for model fitting, search, scoring, calibration, candidate selection or performance evaluation. It does not support the stronger statement that no test-related information was ever touched.

No final-test performance report or authorised final-test evaluation exists. The separate final-test gate requires frozen artifacts, registered acceptance thresholds and supervisor authorization; the final evaluator has not been connected.

### Known data limitation

The split audit found that all 13 groups of size three and all four groups of size four (55 rows) were assigned to training in the current split. Validation and test contain repeated pairs only. This reflects the current grouped allocation objective and is not cross-split leakage. Its effect on model results has not been measured. The data owner documents this as a representativeness limitation, not a resolved performance issue. See the [data pipeline handoff](https://github.com/sharanyasharma8/CreditGuard/blob/phase1/data-engineering/docs/DATA_PIPELINE_HANDOFF.md).

## 2. Model development

The training workflow reads the data-split interface and trains Logistic Regression, Random Forest and XGBoost pipelines. Transformations are fitted within each CV training fold. The saved artifacts are fitted scikit-learn pipelines with accompanying manifests and hashes. Training exports raw, uncalibrated probabilities for each of the 6,000 validation rows per candidate.

The designated real-data run is [46134589735](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46134589735), artifact 15260620104. The paired clean-environment verifier is [46135028121](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46135028121), artifact 15260038480. The verifier independently loaded the candidate artifacts in clean scoring processes and reproduced validation probabilities. It did not calibrate probabilities or select a candidate. The isolated scoring subprocess blocks development-package imports; the parent verifier process reconstructs the split using development data code, so the no-development-import statement applies to the scoring subprocess, not the entire verifier.

Training-only mean grouped-CV log loss / ROC-AUC:

| Candidate | CV log loss | CV ROC-AUC |
|---|---:|---:|
| Logistic Regression | 0.465180 | 0.724758 |
| Random Forest | 0.426555 | 0.784523 |
| XGBoost | 0.425370 | 0.786497 |

These are CV metrics, not final-test results or champion selection. The training run did not declare a champion. The repeated run 46135031900 is explicitly not the designated controlled training evidence.

## 3. Independent validation

The validation workstream is separately implemented under src/validation and uses checksummed training/validation sidecars. The latest [independent validation addendum](https://github.com/sharanyasharma8/CreditGuard/blob/phase2/validation-foundation/reports/INDEPENDENT_VALIDATION_ADDENDUM.md) covers the corrected training run.

Completed on the supplied inputs: group-aware bootstrap review; threshold-free SEX, MARRIAGE and AGE subgroup probability diagnostics; an independently fitted fixed Logistic Regression challenger using only training observations and grouped CV; grouped permutation importance; partial dependence; repayment-code direction probes; and a narrow monetary-input perturbation test.

The challenger recorded five-fold group-aware CV ROC-AUC 0.7251 ± 0.0116 and frozen-validation ROC-AUC 0.7161. The duplicate-group bootstrap compared with a row bootstrap produced interval-width ratios from 0.913 to 1.052 across the reported candidate/metric intervals. This only addresses the persisted duplicate-feature groups and does not establish general observation independence.

Not completed: missingness stress (blocked until serving's missing-value policy is established), decision-threshold fairness metrics (no approved threshold supplied), calibration fitting/assessment, threshold sweeps, champion selection, final-test evaluation and serving approval. Subgroup diagnostics are descriptive, threshold-free evidence; they are not a fairness certification. Permutation importance and partial dependence are not causal explanations.

The earlier raw validation review used an older frozen training artifact. The addendum binds the corrected training artifact to the prior frozen predictions/labels/split evidence and expressly states that the original raw performance calculations were not repeated. Read the addendum for the correct scope; do not silently present the earlier review as a fresh rerun.

## 4. Calibration, model selection and final-test gates

The calibration implementation defines group-aware out-of-fold Platt and isotonic comparisons, calibration diagnostics and weighted threshold comparisons on the designated validation data. Final calibrator fitting is separate from the out-of-fold evaluation predictions. The configured false-negative/false-positive costs are 5 and 1; threshold candidates are 0.10 through 0.90 in increments of 0.10. The selected threshold, if and when an approved run occurs, would be a development operating point—not a lending policy.

Real calibration is blocked until all of the following exist and verify:

- A supervisor-signed handoff at artifacts/handoff/training_handoff.json.
- A trusted Ed25519 public key in config/trusted_supervisor_keys.json, added through an independently reviewed change.
- A protected environment variable CREDITGUARD_TRUST_STORE_SHA256 matching the exact trusted-key file.
- Supervisor review of training provenance, artifact hashes and the producer/consumer revision mapping.
- Explicit methodology review of the unresolved raw/no-calibration eligibility question.

The current trusted-key list is empty. The latest real-data preflight is unsigned and preflight_blocked, with real_calibration_authorized=false and serving_approved=false. Therefore no real calibration, chosen calibrator, selected threshold or champion exists.

The pre-registered champion criteria still have unresolved empirical test acceptance thresholds. A final-test run remains blocked until the criteria and authorization requirements are satisfied. The validation preflight command does not consume authorization and does not run final evaluation.

## 5. Serving

The FastAPI service accepts exactly the prepared 21 model features. Its routes are:

| Route | Authentication | Behavior |
|---|---|---|
| GET /health | None | Process liveness |
| GET /ready | None | Readiness of verified model bundle and API key |
| POST /v1/predict | X-API-Key | One prepared observation |
| POST /v1/predict/batch | X-API-Key | Batch of 1–1,000 observations |
| GET /v1/model/info | X-API-Key | Verified model/calibration metadata |
| GET /metrics | X-API-Key | Prometheus metrics |

The loader requires an explicit MODEL_NAME and verifies the model artifact hash, manifest, feature order, calibration artifact hash, model/calibrator pairing, threshold and the serving_approved marker. The calibration manifest must have serving_approved=true. Risk-band cut-offs must be explicitly configured; the service does not infer a champion or operating policy.

Liveness can succeed without a loaded model. Readiness returns HTTP 503 until a verified bundle and API authentication settings exist. The container CI verified this fail-closed behavior. The documented local demo therefore exercises liveness plus expected not-ready status only; it does not score predictions.

The API's SQLite log stores timestamp, request ID, model version, HMAC customer-reference digest, probability and decision. It does not store the input feature vector. If CUSTOMER_REF_HASH_SALT is unset, the API uses a random process-local key and HMACs will not correlate across restarts. The application does not implement automatic record expiry; a real deployment would need governed access, encryption, retention/deletion and key management.

PR #15 tests the portable calibration JSON contract on disposable synthetic artifacts. It sets serving approval true only inside a temporary test fixture, while the actual exporter default remains false. This proves compatibility behavior, not approval of any real model.

## 6. Monitoring

The monitoring runner compares reference and current Parquet/CSV batches. Each requires the 21 features, an actual predicted probability, one model version and a scoring timestamp. Optional outcome metrics require labels and label-availability timestamps; subgroup checks need separately governed subgroup fields.

The checked-in workflow creates and tests six deterministic scenarios: stable, mild_shift, strong_shift, prior_shift, pipeline_break and delayed_labels. Synthetic fallback data uses artificial feature values and a proxy scoring formula. It is not scored by the CreditGuard candidate models. Every scenario output is labelled simulated.

The monitor does not ingest the API SQLite log as a feature source: that log intentionally contains metadata only and lacks input features. A future real feed would require a separately governed feature-and-score export and, for outcome metrics, an approved delayed-outcome join. The thresholds in config/monitoring_thresholds.yaml are provisional starting conventions, not validated production limits. No live telemetry, customer data, production alert routing or automated response is configured.

## 7. Reproducibility and local demo entry points

Use Python 3.11. The main-branch acquisition/EDA instructions and the commands for each unmerged workstream are in the [local demo runbook](LOCAL_DEMO_RUNBOOK.md). It gives exact branch names, dependency commands, artifact-download commands, the read-only independent assessment reproduction, a liveness-only Docker demo, synthetic serving tests and six-scenario monitoring instructions.

The main-branch CI currently runs scaffold checks plus the data acquisition/EDA notebook workflow. Component branches have separate CI runs. A successful component CI run does not mean the code has been merged or the complete product has passed one integrated CI pipeline.

## Disclaimer

CreditGuard is an educational project. It is not affiliated with, endorsed by, or sponsored by American Express; it does not use AmEx customer data; it is not an American Express model; and it is not a production credit-decision system. Nothing in the code, model metrics, subgroup diagnostics, synthetic simulations or demo API is an approval to make real lending decisions.
