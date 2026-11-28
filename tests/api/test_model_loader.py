"""Model/calibrator integrity tests using temporary synthetic artifacts."""

import json

import pytest

pydantic = pytest.importorskip("pydantic")
if int(pydantic.__version__.split(".")[0]) < 2:
    pytest.skip("CreditGuard serving requires Pydantic v2.", allow_module_level=True)

np = pytest.importorskip("numpy")
pytest.importorskip("sklearn")
pytest.importorskip("slowapi")
pytest.importorskip("httpx")
pytest.importorskip("fastapi")

from conftest import RecordingLogger, load_test_bundle, valid_record  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from serving.app import AppSettings, create_app  # noqa: E402
from serving.model_loader import (  # noqa: E402
    ArtifactIntegrityError,
    load_model_bundle,
    parse_calibration_mapping,
)
from serving.schemas import FEATURE_COLUMNS  # noqa: E402


def _load(artifact_set):
    return load_model_bundle(
        model_path=artifact_set["model_path"],
        model_manifest_path=artifact_set["model_manifest_path"],
        calibration_path=artifact_set["calibration_path"],
        calibration_manifest_path=artifact_set["calibration_manifest_path"],
        risk_band_low_max=0.25,
        risk_band_medium_max=0.60,
        risk_band_configuration="provisional",
    )


def test_verified_pipeline_loads_and_scores(artifact_set) -> None:
    bundle = load_test_bundle(artifact_set)
    probability = bundle.predict(valid_record(21))
    assert 0.0 <= probability <= 1.0
    assert bundle.model_manifest["feature_names_and_order"] == list(FEATURE_COLUMNS)


def _ready_response(artifact_set):
    app = create_app(
        settings=AppSettings(api_key="unit-test-key"),
        model_loader=lambda: _load(artifact_set),
        prediction_logger=RecordingLogger(),
    )
    with TestClient(app) as client:
        return client.get("/ready")


def test_readiness_is_503_when_model_artifact_is_missing(artifact_set) -> None:
    artifact_set["model_path"].unlink()
    response = _ready_response(artifact_set)
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "not_ready"


def test_readiness_is_503_when_model_checksum_is_incorrect(artifact_set) -> None:
    artifact_set["model_path"].write_bytes(
        artifact_set["model_path"].read_bytes() + b"tampered"
    )
    response = _ready_response(artifact_set)
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "not_ready"



@pytest.mark.parametrize(
    "failure",
    [
        "calibrator_file_missing",
        "calibration_manifest_missing",
        "unapproved_manifest",
        "calibrator_checksum_mismatch",
    ],
)
def test_readiness_is_503_when_calibrator_is_missing_or_invalid(
    artifact_set,
    failure,
) -> None:
    if failure == "calibrator_file_missing":
        artifact_set["calibration_path"].unlink()
    elif failure == "calibration_manifest_missing":
        artifact_set["calibration_manifest_path"].unlink()
    else:
        path = artifact_set["calibration_manifest_path"]
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if failure == "unapproved_manifest":
            manifest["serving_approved"] = False
        else:
            manifest["calibrator_sha256"] = "0" * 64
        path.write_text(json.dumps(manifest), encoding="utf-8")

    response = _ready_response(artifact_set)
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "not_ready"


def test_missing_model_artifact_fails_integrity_check(artifact_set) -> None:
    artifact_set["model_path"].unlink()
    with pytest.raises(ArtifactIntegrityError, match="Model artifact is missing"):
        _load(artifact_set)


def test_missing_calibration_artifact_fails_integrity_check(artifact_set) -> None:
    artifact_set["calibration_path"].unlink()
    with pytest.raises(ArtifactIntegrityError, match="Calibration artifact is missing"):
        _load(artifact_set)


def test_model_checksum_mismatch_fails_before_deserialization(artifact_set) -> None:
    artifact_set["model_path"].write_bytes(
        artifact_set["model_path"].read_bytes() + b"tampered"
    )
    with pytest.raises(ArtifactIntegrityError, match="Model artifact SHA256"):
        _load(artifact_set)


def test_calibration_checksum_mismatch_fails(artifact_set) -> None:
    artifact_set["calibration_path"].write_text("{}", encoding="utf-8")
    with pytest.raises(ArtifactIntegrityError, match="Calibration artifact SHA256"):
        _load(artifact_set)


def test_model_feature_order_mismatch_fails(artifact_set) -> None:
    path = artifact_set["model_manifest_path"]
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["feature_names_and_order"] = list(reversed(FEATURE_COLUMNS))
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ArtifactIntegrityError, match="feature names/order"):
        _load(artifact_set)


def test_unapproved_calibrator_fails_closed(artifact_set) -> None:
    path = artifact_set["calibration_manifest_path"]
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["serving_approved"] = False
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ArtifactIntegrityError, match="serving_approved"):
        _load(artifact_set)


@pytest.mark.parametrize(
    ("artifact", "manifest", "method"),
    [
        (
            {
                "schema_version": "creditguard.calibration.v1",
                "method": "platt",
                "clip": 1e-6,
                "parameters": {"intercept": -0.2, "slope": 1.1},
            },
            {"calibration_method": "platt"},
            "platt",
        ),
        (
            {
                "schema_version": "creditguard.calibration.v1",
                "method": "isotonic",
                "clip": 1e-6,
                "parameters": {
                    "x_thresholds": [0.0, 0.4, 1.0],
                    "y_thresholds": [0.0, 0.35, 0.95],
                },
            },
            {"calibration_method": "isotonic"},
            "isotonic",
        ),
    ],
)
def test_portable_calibration_mappings_are_supported(artifact, manifest, method) -> None:
    mapping = parse_calibration_mapping(artifact, manifest)
    result = mapping.transform(np.asarray([0.1, 0.5, 0.9]))
    assert mapping.method == method
    assert np.isfinite(result).all()
    assert ((result >= 0.0) & (result <= 1.0)).all()


def test_risk_bands_must_be_explicitly_configured(artifact_set) -> None:
    with pytest.raises(ArtifactIntegrityError, match="Risk-band cut-offs are not configured"):
        load_model_bundle(
            model_path=artifact_set["model_path"],
            model_manifest_path=artifact_set["model_manifest_path"],
            calibration_path=artifact_set["calibration_path"],
            calibration_manifest_path=artifact_set["calibration_manifest_path"],
            risk_band_low_max=None,
            risk_band_medium_max=None,
        )



@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("algorithm", "DevelopmentOnlyClassifier", "algorithm must be"),
        ("artifact_format", "custom.joblib", "Only fitted sklearn.pipeline.Pipeline"),
        ("dependency_versions", {"scikit-learn": "0.0.0"}, "runtime dependency versions"),
    ],
)
def test_unsupported_model_metadata_fails_before_deserialization(
    artifact_set,
    field,
    value,
    message,
):
    path = artifact_set["model_manifest_path"]
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest[field] = value
    path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ArtifactIntegrityError, match=message):
        _load(artifact_set)


def test_bundle_rejects_missing_unexpected_and_non_numeric_features(artifact_set):
    bundle = load_test_bundle(artifact_set)
    record = valid_record(9001)

    missing = dict(record)
    missing.pop(FEATURE_COLUMNS[-1])
    with pytest.raises(ValueError, match="exactly the canonical 21 features"):
        bundle.predict(missing)

    unexpected = dict(record)
    unexpected["customer_id"] = "synthetic-customer"
    with pytest.raises(ValueError, match="exactly the canonical 21 features"):
        bundle.predict(unexpected)

    malformed = dict(record)
    malformed["BILL_AMT1"] = float("nan")
    with pytest.raises(ValueError, match="finite numeric value"):
        bundle.predict(malformed)

    invalid_integer = dict(record)
    invalid_integer["PAY_1"] = 1.5
    with pytest.raises(ValueError, match="must be an integer"):
        bundle.predict(invalid_integer)



@pytest.mark.parametrize(
    ("artifact", "manifest", "expected"),
    [
        (
            {
                "schema_version": "creditguard.calibration.v1",
                "method": "none",
                "clip": 1e-6,
                "parameters": {},
            },
            {"calibration_method": "none"},
            np.asarray([1e-6, 0.25, 0.5, 0.75, 1.0 - 1e-6]),
        ),
        (
            {
                "schema_version": "creditguard.calibration.v1",
                "method": "platt",
                "clip": 1e-6,
                "parameters": {"intercept": -0.2, "slope": 1.1},
            },
            {"calibration_method": "platt"},
            None,
        ),
        (
            {
                "schema_version": "creditguard.calibration.v1",
                "method": "isotonic",
                "clip": 1e-6,
                "parameters": {
                    "x_thresholds": [0.0, 0.4, 1.0],
                    "y_thresholds": [0.0, 0.35, 0.95],
                },
            },
            {"calibration_method": "isotonic"},
            np.interp([1e-6, 0.25, 0.5, 0.75, 1.0 - 1e-6], [0.0, 0.4, 1.0], [0.0, 0.35, 0.95]),
        ),
    ],
)
def test_shared_portable_calibration_mapping_matches_loader(
    artifact,
    manifest,
    expected,
):
    from serving.calibration import apply_portable_calibrator

    mapping = parse_calibration_mapping(artifact, manifest)
    values = np.asarray([0.0, 0.25, 0.5, 0.75, 1.0])
    observed = mapping.transform(values)
    shared = apply_portable_calibrator(values, artifact)
    np.testing.assert_allclose(observed, shared, rtol=0.0, atol=1e-12)
    if expected is not None:
        np.testing.assert_allclose(observed, expected, rtol=0.0, atol=1e-12)



@pytest.mark.parametrize(
    ("artifact", "message"),
    [
        (
            {
                "schema_version": "creditguard.calibration.v1",
                "method": "none",
                "clip": 1e-6,
                "parameters": {},
                "unexpected": True,
            },
            "unexpected",
        ),
        (
            {
                "schema_version": "creditguard.calibration.v1",
                "method": "none",
                "parameters": {},
            },
            "missing",
        ),
        (
            {
                "schema_version": "creditguard.calibration.v1",
                "method": "platt",
                "clip": 1e-6,
                "parameters": {"intercept": 0.0, "slope": "1.1"},
            },
            "numeric",
        ),
        (
            {
                "schema_version": "creditguard.calibration.v1",
                "method": "platt",
                "clip": 1e-6,
                "parameters": {"intercept": 0.0, "slope": 1.1, "extra": 1},
            },
            "exactly intercept and slope",
        ),
    ],
)
def test_portable_calibration_rejects_unknown_fields_and_wrong_types(
    artifact,
    message,
):
    from serving.calibration import PortableCalibrationError, apply_portable_calibrator

    with pytest.raises(PortableCalibrationError, match=message):
        apply_portable_calibrator(np.asarray([0.25, 0.75]), artifact)


def test_isotonic_calibration_rejects_numeric_strings():
    from serving.calibration import PortableCalibrationError, apply_portable_calibrator

    artifact = {
        "schema_version": "creditguard.calibration.v1",
        "method": "isotonic",
        "clip": 1e-6,
        "parameters": {
            "x_thresholds": [0.0, "0.5", 1.0],
            "y_thresholds": [0.0, 0.4, 1.0],
        },
    }
    with pytest.raises(PortableCalibrationError, match="thresholds must be numeric"):
        apply_portable_calibrator(np.asarray([0.25, 0.75]), artifact)
