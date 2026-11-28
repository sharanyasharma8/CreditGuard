# CreditGuard calibration-to-serving compatibility handoff

## Result

The portable calibration **file format** emitted by calibration PR #4 is compatible with the serving loader in PR #10. The exporter writes JSON with the exact four fields consumed by the loader:

- `schema_version: "creditguard.calibration.v1"`
- `method`: `platt` or `isotonic`
- `clip`: finite numeric value in (0, 0.5)
- `parameters`: method-specific numeric mapping

Platt uses finite `intercept` and `slope`; the consumer applies sigmoid scaling to the logit of the clipped model probability. Isotonic uses finite `x_thresholds` and `y_thresholds`, with strictly increasing X and non-decreasing Y. The calibration exporter and serving mapping use the same equations and interpolation behavior.

The PR #15 compatibility test uses a fitted, standard scikit-learn `Pipeline(StandardScaler, LogisticRegression)`, temporary files and synthetic observations. The serving API loads the files through its normal model loader, then serves single and batch predictions. Both are compared with independent offline calculations to a maximum absolute error of **1e-9**. No production model, UCI test rows or customer data are used. A separate CI job loads all three real trained model artifacts from the **canonical corrected** model-training run [46134589735](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46134589735), artifact ID `15260620104`, with archive SHA-256 `8c55a6120edb20ba06135f20638a72c38d00097556d7d33601daa3e2d4074449`. It extracts only the three `.joblib` files and their three manifests. The actual model-file hashes are LogisticRegression `aeed79ba3d1c6683494fcab68e4b83781b1669d13f194eaed6000205c0b6d9cd`, RandomForest `cc480384984b7ae739e1763260eeea3056bbdcf7a61a7dac45ff97eaff0eff82`, and XGBoost `448033486bc968cd60498acad9002e3db6be9ba30c6efa771734fed65f3e0b7e`. The earlier duplicate workflow run 46135031900 has a different archive and different manifest provenance; it is not used as the canonical compatibility source. The final serving CI job verifies the canonical archive checksum and tests API/offline prediction parity on newly generated synthetic feature rows. It does not open artifact validation/test predictions, feature data or labels.

## Manifest binding

Calibration PR #4 writes the model identity/version, original model-artifact SHA256, model-manifest SHA256, feature order, calibration method, portable artifact filename/hash, selected threshold, provenance and `serving_approved: false`.

The PR #10 loader already checked the model artifact checksum, calibration JSON checksum, calibration-to-model artifact hash, model name/version, model feature order, calibration method, parameter validity and approval marker. This integration change also requires and checks the exporter-provided `model_manifest_sha256` and `feature_names_and_order` fields in the calibration manifest. The declared calibration artifact filename is required and matched to the supplied JSON file.

Readiness returns HTTP 503 for missing files, mismatched hashes, incorrect feature order, invalid calibration parameters or a false approval marker.

## Actual export versus serving gate

There is one deliberate owner-controlled handoff gate, not a JSON-format mismatch: PR #4's `persist_calibrator` writes `serving_approved: false`. Therefore, the actual calibration export is **not ready to serve**. A separately authorized reviewer must approve the exact model/calibrator pairing and update the sidecar manifest to `serving_approved: true` before release. Synthetic API tests use `true` only in disposable fixture manifests so the success path can be exercised; negative tests verify that missing/false approval returns HTTP 503. No real artifact is approved by the serving work.

PR #15's compatibility changes were merged into PR #10's `phase2/serving-api` branch in commit `5f9e4c8f4b41c4d7a6a330918eeca13206b01973`. The model loader now uses the shared `src/serving/calibration.py` implementation (`apply_portable_calibrator`) for both validation and prediction-time mapping; the duplicate calibration formula was removed from the loader.

## Reproduction and boundary

Run on the serving branch with its pinned serving requirements:

~~~bash
python -m pip install -r requirements-serve.txt
python -m pip install pytest httpx==0.27.2 ruff==0.9.2
export PYTHONPATH=src
ruff check src/serving tests/api
pytest -q tests/api/test_calibration_serving_integration.py
~~~

The full API test suite is also run by the serving PR workflow. Synthetic fixture outputs are integration evidence only. They do not establish production readiness, approval of a candidate or calibration, a lending threshold, deployment status or real-world performance.
