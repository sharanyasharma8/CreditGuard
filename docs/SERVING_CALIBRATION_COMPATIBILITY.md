# CreditGuard calibration-to-serving compatibility handoff

## Result

The portable calibration **file format** emitted by calibration PR #4 is compatible with the serving loader in PR #10. The exporter writes JSON with the exact four fields consumed by the loader:

- `schema_version: "creditguard.calibration.v1"`
- `method`: `platt` or `isotonic`
- `clip`: finite numeric value in (0, 0.5)
- `parameters`: method-specific numeric mapping

Platt uses finite `intercept` and `slope`; the consumer applies sigmoid scaling to the logit of the clipped model probability. Isotonic uses finite `x_thresholds` and `y_thresholds`, with strictly increasing X and non-decreasing Y. The calibration exporter and serving mapping use the same equations and interpolation behavior.

This compatibility test uses a fitted, standard scikit-learn `Pipeline(StandardScaler, LogisticRegression)`, temporary files and synthetic observations. The serving API loads the files through its normal model loader, then serves single and batch predictions. Both are compared with independent offline calculations to a maximum absolute error of **1e-9**. No production model, UCI test rows or customer data are used.

## Manifest binding

Calibration PR #4 writes the model identity/version, original model-artifact SHA256, model-manifest SHA256, feature order, calibration method, portable artifact filename/hash, selected threshold, provenance and `serving_approved: false`.

The PR #10 loader already checked the model artifact checksum, calibration JSON checksum, calibration-to-model artifact hash, model name/version, model feature order, calibration method, parameter validity and approval marker. This integration change also requires and checks the exporter-provided `model_manifest_sha256` and `feature_names_and_order` fields in the calibration manifest. The declared calibration artifact filename is required and matched to the supplied JSON file.

Readiness returns HTTP 503 for missing files, mismatched hashes, incorrect feature order, invalid calibration parameters or a false approval marker.

## Actual export versus serving gate

There is one deliberate handoff gate, not a JSON-format mismatch: PR #4's `persist_calibrator` always writes `serving_approved: false`. Therefore, the artifact as exported by the development pipeline is **not ready to serve**. A separate authorized review must approve the exact model/calibrator pairing and update the sidecar manifest to `serving_approved: true`. The integration fixture sets this flag to true only in its disposable local copy to test the success path; a separate test proves that the exporter's default false value fails closed. No real artifact is approved by this work.

There is also a code-layout difference worth keeping visible: PR #4 adds `src/serving/calibration.py` and documents `apply_portable_calibrator`, while PR #10's model loader implements the same mapping as its own `CalibrationMapping.transform` and does not import that module. The behavior is tested against the portable formula, but these are duplicate implementations and could drift. This PR does not refactor the serving API; a future cleanup should choose one shared serving-side implementation.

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
