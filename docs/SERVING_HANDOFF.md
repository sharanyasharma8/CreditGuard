# CreditGuard serving API and artifact handoff

## Runtime input contract

The API consumes the prepared 21-feature frame in this exact order:

1. LIMIT_BAL
2. EDUCATION
3. AGE
4. PAY_1, PAY_2, PAY_3, PAY_4, PAY_5, PAY_6
5. BILL_AMT1, BILL_AMT2, BILL_AMT3, BILL_AMT4, BILL_AMT5, BILL_AMT6
6. PAY_AMT1, PAY_AMT2, PAY_AMT3, PAY_AMT4, PAY_AMT5, PAY_AMT6

The serving API does not accept ID, SEX or MARRIAGE as prediction inputs. The data-preparation interface maps source PAY_0 to model input PAY_1 and recodes EDUCATION values 0, 5 and 6 to 4. The API consumes already-prepared values; it does not repeat training preprocessing.

EDUCATION is an integer in [1,4], AGE is an integer in [18,100], and each repayment field is an integer in [-2,9]. LIMIT_BAL must be positive. Bill and payment amounts must be finite JSON numbers. Negative bill amounts are valid and are preserved. Unknown fields and missing predictive fields are rejected. customer_reference is optional metadata and is not passed to the model.

## Prediction API

| Method and path | Authentication | Description |
|---|---|---|
| GET /health | Public | Process liveness |
| GET /ready | Public | Readiness of verified model and authentication configuration |
| POST /v1/predict | X-API-Key | Score one prepared observation |
| POST /v1/predict/batch | X-API-Key | Score 1–1,000 observations |
| GET /v1/model/info | X-API-Key | Verified model and calibration metadata |
| GET /metrics | X-API-Key | Prometheus exposition |

A prediction response includes calibrated probability of default, risk band, decision at the selected threshold, threshold, model version and request ID. Every response includes X-Request-ID. Errors use a structured JSON envelope and do not expose stack traces to clients.

The API key is read from API_KEY. Rate limiting defaults to 60 requests per minute per API-key fingerprint. Request bodies default to a 1 MiB maximum and prediction inference has a configurable timeout. Health and readiness are not rate-limited or API-key protected.

## Training artifact interface

The model-development interface writes one fitted candidate pipeline and manifest per candidate under models/:

- models/<model_name>.joblib
- models/<model_name>.manifest.json

The serving loader requires these model-manifest fields: `model_name`, `model_version`, `artifact_filename`, `artifact_sha256`, `artifact_format`, `algorithm`, `dependency_versions`, `python_version`, `feature_names_and_order`, `excluded_columns`, `sensitive_attributes_excluded` and `test_data_accessed`. Only a standard fitted `sklearn.pipeline.Pipeline` with the expected final estimator is supported: `LogisticRegression`, `RandomForestClassifier` or `XGBClassifier`. The loader verifies the model and model-manifest hashes, exact feature order, ID/SEX/MARRIAGE exclusion, class labels `[0, 1]`, fitted 21-feature count and serialization-runtime versions before readiness. Each feature row must contain exactly the canonical 21 names and valid numeric values; integer-coded feature types and documented ranges are checked before scoring. The same fitted preprocessing/model pipeline is used for online scoring; the API does not create a second feature-transformation implementation.

No candidate is selected automatically. MODEL_NAME must be configured explicitly. The service does not infer a champion from model filenames, file timestamps, training metrics or calibration output.

### Verified model artifact compatibility

The canonical corrected real-data training artifact is from workflow run [46134589735](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46134589735), artifact ID `15260620104`, archive SHA-256 `8c55a6120edb20ba06135f20638a72c38d00097556d7d33601daa3e2d4074449`. It contains three standard sklearn Pipeline candidates, not a development-only custom estimator. The XGBoost pipeline's final estimator is `XGBClassifier`; the random forest and logistic candidates identify `RandomForestClassifier` and `LogisticRegression`. The earlier duplicate run 46135031900 / artifact 15260665457 is not the canonical provenance source and must not be used for compatibility claims.

The artifact manifests declare Python `3.11.18`, scikit-learn `1.9.1`, NumPy `2.4.6`, pandas `3.1.1` and joblib `1.6.0`; XGBoost is `3.2.0`. `requirements-serve.txt` is pinned to this serialization environment. At load time, the serving package compares the manifest's runtime dependency versions to installed distributions and rejects mismatches before deserializing. Python compatibility is checked at major/minor level. The serving image does not add or import `src/development`.

The dedicated CI job downloads the canonical artifact by ID, verifies the archive SHA-256, and extracts only the three model joblib files and their three manifests. It then loads each through the serving model loader and checks API predictions against offline predictions on newly generated synthetic requests. It does not open validation/test prediction rows, split files or labels. These checks establish serialization and API compatibility for the pinned model artifacts, not candidate approval, calibration approval or production performance.

## Calibration artifact interface and review required

The current calibration exporter in PR #4, `persist_calibrator`, emits a **portable JSON mapping**, not a calibrator `.joblib` file. The development-only IdentityCalibrator, PlattCalibrator and IsotonicCalibrator objects are used while fitting and validating, but their custom Python classes are not serialized for serving. The JSON artifact is written to `models/calibrated/{model_name}_calibrator.json`; the sidecar manifest is written to `models/calibrated/{model_name}_calibration_manifest.json`.

The four-field JSON format shown below is implemented by the calibration exporter and consumed by the serving loader. The serving loader uses the shared `src/serving/calibration.py` `apply_portable_calibrator` implementation from PR #4 for both mapping validation and prediction-time application, avoiding a duplicate formula. The remaining handoff gate is owner approval of the exact model/calibrator pair and manifest binding, not a JSON schema mismatch. PR #15's manifest-binding and API parity changes were merged into PR #10 in commit `5f9e4c8f4b41c4d7a6a330918eeca13206b01973`.

The proposed portable calibration artifact is JSON:

~~~json
{
  "schema_version": "creditguard.calibration.v1",
  "method": "platt",
  "clip": 0.000001,
  "parameters": {
    "intercept": -0.2,
    "slope": 1.1
  }
}
~~~

Supported methods:

- none: parameters is an empty object.
- platt: parameters contains finite intercept and slope values. The mapping applies sigmoid scaling to the logit of the clipped model probability.
- isotonic: parameters contains equally sized x_thresholds and y_thresholds. Both arrays must be finite and within [0,1], x_thresholds must be strictly increasing, and y_thresholds must be non-decreasing.

The exporter sidecar manifest contains model_name, model_version, original_model_sha256, model_manifest_sha256, feature_names_and_order, calibration_method, calibrator_artifact, calibrator_sha256, selected_threshold, provenance/metrics and `serving_approved`. The serving loader verifies the model identity/version, the original model-artifact hash, the model-manifest file hash, both manifest feature-order declarations, the calibration method, the declared calibration filename and the portable JSON checksum. Platt and isotonic parameters are validated before the model is deserialized.

PR #4's `persist_calibrator` currently writes `serving_approved: false` by design. The serving loader requires this marker to be exactly true, so the artifact exactly as exported is not ready to serve until an authorized reviewer approves the exact model/calibrator pairing and changes the sidecar approval marker. The integration test sets approval true only in its disposable fixture to exercise the serving success path; a separate test proves the exporter's default false value fails closed. Never flip this field merely to make the service start. See `docs/SERVING_CALIBRATION_COMPATIBILITY.md` for the verified handoff details.

The runtime's check is a local self-consistency check: the expected artifact and manifest hashes are read from the same calibration manifest being checked. It does not independently verify a detached approval signature or compare the manifest digest with a separately protected owner-approved digest. A production deployment must therefore enforce a separate trusted approval gate (for example, signature verification or an externally pinned manifest digest) and restrict artifact-directory write access. The boolean alone is not a cryptographic trust anchor.

## Threshold and risk bands

selected_threshold is read from the approved calibration manifest. No threshold is invented or selected in the serving process.

Risk-band cut-offs are separate from the binary decision threshold. No Low/Medium/High cut-offs have been approved in the current project inputs. The service therefore requires explicit RISK_BAND_LOW_MAX and RISK_BAND_MEDIUM_MAX values and validates 0 <= low < medium <= 1. RISK_BAND_CONFIGURATION must be provisional or approved. Operators must not describe provisional values as approved risk policy.

The service remains not-ready until a candidate model artifact, a portable and approved calibration artifact, both manifests, their matching checksums and versions, and risk-band configuration are supplied. An absent artifact, checksum mismatch or unsupported custom estimator leaves /ready at HTTP 503.

## Logging and privacy

Prediction events are queued to a background SQLite writer. The event records UTC timestamp, request ID, model version, HMAC customer-reference digest, calibrated score and decision. It does not store the reference in plaintext or duplicate all model inputs in the prediction event. If CUSTOMER_REF_HASH_SALT is not configured, a random process-local key is used; digests will not correlate across restarts. A persistent salt must be held in a deployment secret manager.

The database and its backups still require restricted access, encrypted storage and transfer, a documented retention/deletion period and audit controls. A pseudonymised reference does not make the surrounding application data anonymous. The service does not implement automatic row expiry; retention must be decided and operated before using real customer data.

Prometheus metrics include request counts, HTTP errors, request latency and the calibrated prediction score distribution. Metrics contain no customer reference or model input values.

## Local development

Copy .env.example to .env. Supply a high-entropy API_KEY, an explicit reviewed MODEL_NAME and the approved artifact paths. Configure risk-band limits only after review.

~~~bash
python -m pip install -r requirements-serve.txt
export PYTHONPATH=src
uvicorn serving.app:app --host 0.0.0.0 --port 8080
~~~

The combined `requirements-dev.txt` includes `requirements-serve.txt` and intentionally does not override its pandas pin. The real candidate pipelines were serialized with pandas 3.1.1; do not add a conflicting development-only pandas version to the shared environment. A clean install of `requirements-dev.txt` must resolve the same model-runtime versions used by `requirements-serve.txt`.

For a local container:

~~~bash
docker compose up --build
~~~

Docker Compose reads `.env` by default (or the path selected by `SERVING_ENV_FILE`) and mounts the model/calibration artifact directory selected by `MODEL_ARTIFACTS_DIR` (default `./models`) read-only at `/app/models`. Model binaries and calibration files are not copied into the container image; they are supplied at runtime through this mount. The image runs as a non-root user and excludes data, notebooks, MLflow files, reports, tests, scripts, development, validation and monitoring code.

## Reproducible synthetic Docker demonstration

This demonstration creates a disposable sklearn Logistic Regression bundle and one synthetic request. It does not use any real candidate, project data split, validation/test rows or labels. The helper writes only under `.artifacts/docker-demo/`: a dedicated model staging directory, a temporary Compose environment file and a synthetic request. It refuses to overwrite an existing environment file, request file or non-empty model staging directory, and does not modify `.env` or the project `models/` directory. Its temporary `serving_approved: true` is only a test fixture, never an owner approval for a real candidate.

From the repository root with Docker Engine/Compose and Python 3.11:

~~~bash
python -m pip install -r requirements-serve.txt
python tests/api/prepare_docker_demo.py \
  --models-dir .artifacts/docker-demo/models \
  --env-file .artifacts/docker-demo/demo.env \
  --request-file .artifacts/docker-demo/request.json

docker compose --env-file .artifacts/docker-demo/demo.env config --quiet
docker compose --env-file .artifacts/docker-demo/demo.env build --pull
docker compose --env-file .artifacts/docker-demo/demo.env up -d

# Liveness and synthetic readiness
curl --fail http://127.0.0.1:18081/health
curl --fail http://127.0.0.1:18081/ready

# Authenticated metadata and one synthetic prediction
curl --fail -H "X-API-Key: creditguard-docker-smoke-only" \
  http://127.0.0.1:18081/v1/model/info
curl --fail -H "X-API-Key: creditguard-docker-smoke-only" \
  -H "Content-Type: application/json" \
  --data-binary @.artifacts/docker-demo/request.json \
  http://127.0.0.1:18081/v1/predict

# Prove approval is fail-closed even while liveness remains healthy
python - <<'PY'
import json
from pathlib import Path

path = Path(".artifacts/docker-demo/models/calibrated/logistic_regression_calibration_manifest.json")
payload = json.loads(path.read_text(encoding="utf-8"))
payload["serving_approved"] = False
path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PY
docker compose --env-file .artifacts/docker-demo/demo.env restart api
curl --fail http://127.0.0.1:18081/health
test "$(curl --silent --output /dev/null --write-out '%{http_code}' \
  http://127.0.0.1:18081/ready)" = "503"

docker compose --env-file .artifacts/docker-demo/demo.env down -v --remove-orphans
rm -rf .artifacts/docker-demo
~~~

The workflow uses the same isolated staging directory and temporary Compose environment file. It additionally asserts the image contains no model files, and exercises image size, startup, repeated synthetic API latency, non-root UID and SQLite privacy verification. Do not copy this demo's synthetic approval flag or credentials into a real deployment.

## Verification and release boundary

The standard API and calibration tests use disposable synthetic sklearn pipelines and synthetic requests. The dedicated real-artifact compatibility test separately loads the three SHA-pinned model artifacts from the canonical corrected training workflow [`46134589735`](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46134589735), artifact ID `15260620104`, archive SHA-256 `8c55a6120edb20ba06135f20638a72c38d00097556d7d33601daa3e2d4074449`. It extracts only the three candidate `.joblib` files and their manifests and compares single/batch API probabilities with each loaded pipeline's offline `predict_proba` on newly generated synthetic feature rows (maximum absolute tolerance `1e-9`). The earlier duplicate run `46135031900` is not the canonical source and is no longer used by the serving validation workflow. This test uses a temporary identity-calibration manifest with `serving_approved: true` only inside the test fixture; it does **not** approve the real model/calibrator pairing.

The Docker Compose smoke test builds the serving image from a clean CI checkout, generates a throwaway synthetic sklearn model bundle, verifies non-root execution, liveness, readiness, model metadata, an authenticated synthetic prediction, unauthenticated rejection and metadata-only SQLite logging, then withdraws the disposable approval flag and requires readiness to return HTTP 503. It records image size, startup and synthetic request latency from the workflow environment.

The serving batch-to-monitoring integration test is run when PR #10 is evaluated against `release/creditguard-integrated`, where the monitoring runner is present. It takes API-generated synthetic probabilities, constructs the documented governed monitoring batch (21 features, score, one model version and timezone-aware scoring timestamp), and runs the existing monitoring runner. It introduces no production ingestion or source integration.

No real calibration export is currently approved for serving: PR #4's actual exporter sets `serving_approved: false`. No owner approval, model champion, production deployment or real customer credit decision is claimed. The API must remain not-ready for that real artifact until the authorized calibration/model approval is completed and all corresponding artifact hashes are updated. All Docker, API and monitoring demonstration traffic is synthetic.

## Calibration-to-serving compatibility

See [SERVING_CALIBRATION_COMPATIBILITY.md](SERVING_CALIBRATION_COMPATIBILITY.md) for the focused file-backed integration test, manifest-binding checks and the explicit `serving_approved` handoff gate. The test uses a temporary standard scikit-learn Logistic Regression pipeline and synthetic data only.


## API stress, identity, failure recovery and metrics bounds

The synthetic stress suite covers parallel authenticated single-record calls, distinct request IDs, mixed-record isolation, batch sizes from one through the 1,000-record maximum, empty/malformed/oversized batches, rejected missing/invalid bearer-style or expired-looking credentials, per-client rate-limit isolation, concurrent SQLite metadata logging, Prometheus error counters and bounded path labels, and recovery after transient inference and model-loader failures.

The configured authentication contract is a single static `X-API-Key` secret. It is compared in constant time and never stored in plaintext, but this scheme has no per-key expiry metadata. JWT-shaped or expired-looking bearer values are not accepted as API keys; deployers must rotate the configured key through their secret-management process. No unverified `X-Forwarded-For` header is used for client identity: rate limits combine the one-way API-key fingerprint with the ASGI client's remote address. Deployments behind a proxy must configure the ASGI server's trusted-proxy handling explicitly.

The model reload callable is kept on application state for an authenticated operator/control-plane integration to invoke from inside the process; it is not an HTTP route. A reload first removes the active bundle, then loads and verifies a new bundle. During reload, and after a failed reload, scoring and readiness fail closed with HTTP 503. A successful verified reload restores readiness. The reload hook does not approve a model or change calibration trust settings.

Prometheus request metrics use a fixed allowlist of endpoint paths. Requests to arbitrary or unknown paths are collapsed to the single `unmatched` label, preventing user-supplied URL segments from growing metric cardinality. HTTP error responses (including 401, 413, 422, 429, 500 and 504 where exercised) increment the error counter.

The repeatable bounded synthetic load job runs 160 requests with at most 8 concurrent workers in the CI process, and writes a JSON artifact with observed throughput, error rate, peak concurrency, and p50/p95/p99 latency. These in-process measurements are engineering diagnostics only; they are not a production capacity test, deployment benchmark, or SLO claim.

Run the load check locally after installing serving dependencies:

~~~bash
PYTHONPATH=src python scripts/run_serving_load_test.py --requests 160 --concurrency 8 --output reports/serving-synthetic-load.json
~~~


## Serving branch synchronization and verification handoff

On 29 November 2026, the serving branch was synchronized with the then-current integrated release after PR #11 had merged:

- PR #11 merged into `release/creditguard-integrated` at `1094273b7a628d592d6ada38e2beed3442c2ae3e`.
- Release head at synchronization: `5d4e37ac82b4b46651bd14ad5b9a340d0139b0f1`.
- Serving head before synchronization: `fd1a4e2bf20e3812548be53c1725be7b42b1404b`.
- Account 4 created normal two-parent merge commit `da11de981c3d8ef664ae0928ba0268cdf84cedeb`, with parents ordered as the previous serving head and the current release head. Its tree is the release tree `8bb8df4cb973c647c1f4a0b250fcf91a0a3cec31`; the branch was updated without force.

The existing serving suite covers authenticated concurrent predictions, batch sizes 1/999/1,000 and rejection at 1,001, empty/malformed JSON, per-client rate-limit isolation and HTTP 429, authentication and schema validation failures, reload fail-closed behavior, concurrent metadata-only prediction logging, bounded Prometheus paths/error counters, and recovery after transient inference errors. The 29 November follow-up adds concurrent batch/request-context isolation, explicit startup-load fail-closed behavior, and metric assertions for 429/413. All tests use disposable synthetic models and inputs.

PR #10 was merged by Account 1 at `744659baf9eadb54b2648c324040c158f683b61e`; Account 4 did not merge it. This handoff does not create trusted supervisor keys, approve a real model, enable real serving, or deploy.

## Post-PR-44 release synchronization (30 November 2026)

PR #11 is confirmed merged (merge commit `1094273b7a628d592d6ada38e2beed3442c2ae3e`). The serving branch was subsequently synchronized with the then-current release head:

- Release head at synchronization: `148928a3e38ebf7b5ca73a3399b589fcf6f1effc`.
- Serving head immediately before synchronization: `d986a6e4719887ee300db448f34ea99de0deea3c`.
- Normal two-parent merge commit: `e7b395bf4d326cf45d9877656e22320c2facb7e8`.
- Parent order: previous serving head `d986a6e4719887ee300db448f34ea99de0deea3c`, then release head `148928a3e38ebf7b5ca73a3399b589fcf6f1effc`.
- Merge tree: `4e23a62e158250fe592954ca72209f11f8a1a10f`, identical to the release head tree.
- The branch update used an expected-head check and `force=false`; no force-push was used.

The explicit merge was necessary to retain a two-parent synchronization record even though the release head already contained the previous serving head. The post-sync calibration-to-serving workflow was triggered by the serving-branch push and passed on merge commit `e7b395bf4d326cf45d9877656e22320c2facb7e8` (run [46345581473](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46345581473)). Serving API and full CI checks are being rerun against the synchronized branch tree; earlier runs on `90971ffbde1f888ff3f2edcd8b44fe6d1cf90ab7` are historical evidence only and are not substituted for post-sync checks.

The canonical artifact restriction remains unchanged: training run `46134589735`, artifact `15260620104`, archive SHA-256 `8c55a6120edb20ba06135f20638a72c38d00097556d7d33601daa3e2d4074449`. Duplicate run `46135031900` is not used. No validation/test rows or outcomes are opened by the serving compatibility job. No trusted approver keys are provisioned, no real model/calibrator is approved, real serving remains disabled, and no deployment is performed.

