# Serving API and artifact handoff

## Status

This is a serving implementation, not a deployment confirmation. The current main branch is a Phase 0 scaffold. The data-preparation, training and calibration workstreams are separate open pull requests; no final champion artifact, production threshold or approved risk-band cut-offs are present on main.

The API starts with liveness available. Readiness remains HTTP 503 until an approved model bundle, calibration mapping, checksums, feature contract, threshold, risk-band configuration and API key are all present.

## Input feature contract

The API accepts exactly these 21 numeric predictive features in this order:

1. LIMIT_BAL
2. EDUCATION
3. AGE
4. PAY_1 through PAY_6
5. BILL_AMT1 through BILL_AMT6
6. PAY_AMT1 through PAY_AMT6

ID, SEX and MARRIAGE are not prediction inputs. The data-preparation workstream maps source PAY_0 to model input PAY_1; it also recodes undocumented education values to 4 before the model pipeline is applied. The API expects the already prepared EDUCATION values 1–4 and does not repeat preprocessing.

Validation requires a positive credit limit, age 18–100, integer repayment codes from -2 to 9, finite numeric amounts and no unknown fields. Negative bill amounts are accepted because the source project documents credits/negative bills. customer_reference is optional, is never written to logs in plaintext, and is excluded from model features.

## API

All endpoints are served by FastAPI and documented through /docs.

| Method and path | Authentication | Purpose |
|---|---|---|
| POST /v1/predict | X-API-Key | Score one record |
| POST /v1/predict/batch | X-API-Key | Score 1–1,000 records |
| GET /health | None | Liveness |
| GET /ready | None | Readiness |
| GET /v1/model/info | X-API-Key | Verified model metadata |
| GET /metrics | X-API-Key | Prometheus exposition |

A batch with more than 1,000 records receives 413. Invalid records receive 422. Missing or incorrect keys receive 401 when API authentication is configured; a missing server-side API key returns 503. Rate limits default to 60 requests per minute per API-key fingerprint. Request bodies default to a 1 MiB cap and inference has a configurable timeout. Every response includes an X-Request-ID header; prediction responses repeat that identifier in their typed body.

A prediction contains the calibrated probability of default, Low/Medium/High risk band, flag/no_flag decision, selected threshold, model version and request ID. The current risk-band cut-offs are not approved. The loader requires both cut-offs to be supplied explicitly through RISK_BAND_LOW_MAX and RISK_BAND_MEDIUM_MAX; configuration must remain marked provisional until governance approves them. No default cut-offs are invented by the service.

## Artifact contract and upstream coordination

### Fitted model

The training workstream currently writes one fitted pipeline and manifest per candidate:

- models/<model_name>.joblib
- models/<model_name>.manifest.json

The model manifest must include model_name, model_version, artifact_sha256 and feature_names_and_order. The loader verifies the file checksum and exact 21-feature order before deserializing the pipeline. Prediction calls the fitted pipeline's predict_proba directly. The API does not implement a second preprocessing path.

The training PR's XGBoost path currently uses a custom GroupAwareXGBClassifier declared in development.train. A joblib artifact containing that class may import src/development/ during deserialization. The serving image deliberately excludes development code; therefore an XGBoost candidate with that pickle contract will fail readiness. The training owner must agree a portable inference estimator/export contract before such an artifact can be served. This constraint does not affect the loader's ability to deserialize ordinary scikit-learn estimator pipelines.

### Calibration mapping

The current calibration workstream writes a joblib object containing custom classes (PlattCalibrator, IsotonicCalibrator or IdentityCalibrator) from development.calibrate. Serving must not import those development classes. The proposed portable handoff is a JSON artifact:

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

Supported methods are:

- none: empty parameters.
- platt: finite intercept and slope values, applied to the logit of clipped raw probabilities.
- isotonic: equally sized x_thresholds and y_thresholds arrays. The x values must increase; both arrays must be finite and within [0,1]; y values must be non-decreasing.

The calibration manifest path remains models/calibrated/<model_name>_calibration_manifest.json. It must contain model_name, model_version, original_model_sha256, calibration_method, calibrator_sha256 and selected_threshold. The loader additionally requires serving_approved: true; that flag may only be set after independent validation and governance approval. The existing calibration PR does not yet emit either the portable JSON mapping or this approval marker. The handoff therefore requires explicit agreement from the calibration owner and supervisor before changing that workstream's output contract.

The model name is configured explicitly through MODEL_NAME; there is no hard-coded champion or fallback model selection. The model and calibration manifest versions and model hashes must agree. Missing or corrupted artifacts, an unapproved calibration manifest, or any metadata mismatch leave /ready at 503.

## Runtime configuration

Copy .env.example to .env and supply secrets through environment variables or a deployment secret manager. At minimum, set:

- API_KEY to a high-entropy secret.
- MODEL_NAME and the approved model/calibration artifact paths.
- RISK_BAND_LOW_MAX and RISK_BAND_MEDIUM_MAX, following the approval process above.
- CUSTOMER_REF_HASH_SALT to a deployment-managed secret if reference hashes must remain stable across restarts.

When no customer-reference salt is configured, the process uses a random ephemeral HMAC key. This avoids an unkeyed, dictionary-guessable digest, but references cannot be correlated across process restarts. A persistent salt is itself sensitive and must not be committed.

Install and start locally after artifacts and runtime configuration have been supplied:

~~~bash
pip install -r requirements-serve.txt
export PYTHONPATH=src
uvicorn serving.app:create_app --factory --host 0.0.0.0 --port 8080
~~~

Docker Compose expects a local .env file and a models/ directory containing the reviewed artifact bundle. No credential is baked into the image.

## Operational logging and metrics

Prediction logging uses SQLite and a background worker. Each record includes UTC timestamp, request ID, model version, HMAC-hashed customer reference, model input values, calibrated probability and decision. A logging failure is written to server logs and does not convert a successful inference into an error response.

Prometheus metrics include HTTP request counts, request latency, HTTP error counts and calibrated score distribution. /metrics is authenticated.

Input features are sensitive financial data even when a customer reference is pseudonymised. Production deployment requires encrypted storage and backups, restricted filesystem/database access, a reviewed retention/deletion period, audit access controls and a plan for breach response. SQLite files and backups should not be retained indefinitely. The default implementation does not automatically delete historical prediction rows; configure and verify retention before using real records.

## Deployment boundary

No live endpoint, cloud deployment, production credentials, production traffic or image-size measurement is claimed by this branch. These require a separate deployment configuration and a verified model release.