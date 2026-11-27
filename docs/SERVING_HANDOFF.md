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

The serving loader expects the manifest fields model_name, model_version, artifact_filename, artifact_sha256, feature_names_and_order and excluded_columns. It verifies the artifact checksum and exact feature order before deserialization. The manifest must confirm ID, SEX and MARRIAGE are excluded. The saved fitted pipeline must expose predict_proba and binary classes labelled 0 and 1. The same fitted preprocessing/model pipeline is used for online scoring; the API does not create a second feature-transformation implementation.

No candidate is selected automatically. MODEL_NAME must be configured explicitly. The service does not infer a champion from model filenames, file timestamps, training metrics or calibration output.

### XGBoost portability

The current XGBoost training implementation wraps XGBClassifier in a custom GroupAwareXGBClassifier class declared under development.train. A joblib artifact referencing that class may require the development package during unpickling. The serving image deliberately excludes development code. Until the training owner exports a portable inference estimator/pipeline or an agreed runtime-independent format, this candidate will fail closed at loading rather than importing the training module into serving.

## Calibration artifact interface and review required

The current calibration exporter in PR #4, `persist_calibrator`, emits a **portable JSON mapping**, not a calibrator `.joblib` file. The development-only IdentityCalibrator, PlattCalibrator and IsotonicCalibrator objects are used while fitting and validating, but their custom Python classes are not serialized for serving. The JSON artifact is written to `models/calibrated/{model_name}_calibrator.json`; the sidecar manifest is written to `models/calibrated/{model_name}_calibration_manifest.json`.

The four-field JSON format shown below is already implemented by the calibration exporter and consumed by the serving loader. The actual handoff gap is approval and manifest binding, not a JSON schema mismatch.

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

For a local container:

~~~bash
docker compose up --build
~~~

Docker Compose expects .env and a models/ directory containing the approved model and calibration files. The image runs as a non-root user and excludes data, notebooks, MLflow files, reports, tests, scripts, development, validation and monitoring code.

## Verification boundary

API tests use an isolated synthetic sklearn pipeline created in the test suite. They do not use the UCI test split or any candidate model artifact. The tests compare API probabilities with the same fixture's offline sklearn predict_proba and portable calibration transformation.

No production champion, frozen calibration artifact, deployment endpoint, cloud service or real traffic is included in this interface. Docker build size and runtime performance should be reported only from a completed container build and measurement.

## Calibration-to-serving compatibility

See [SERVING_CALIBRATION_COMPATIBILITY.md](SERVING_CALIBRATION_COMPATIBILITY.md) for the focused file-backed integration test, manifest-binding checks and the explicit `serving_approved` handoff gate. The test uses a temporary standard scikit-learn Logistic Regression pipeline and synthetic data only.
