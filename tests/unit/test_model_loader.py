"""Artifact integrity tests using a disposable fitted model fixture."""

import json

import numpy as np
import pandas as pd
import pytest

try:
    import joblib
    import pydantic
    from sklearn.linear_model import LogisticRegression

    from serving.model_loader import ArtifactIntegrityError, load_model_bundle, sha256_file
    from serving.schemas import FEATURE_COLUMNS
except ImportError:
    pytest.skip(
        "Model-loader tests require joblib, scikit-learn and Pydantic v2.",
        allow_module_level=True,
    )


if int(pydantic.VERSION.split(".")[0]) < 2:
    pytest.skip("Model-loader tests require Pydantic v2.", allow_module_level=True)


@pytest.fixture
def artifact_set(tmp_path):
    rng = np.random.default_rng(12)
    frame = pd.DataFrame(rng.normal(size=(120, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    frame["LIMIT_BAL"] = np.abs(frame["LIMIT_BAL"]) * 100_000 + 1
    frame["EDUCATION"] = rng.integers(1, 5, size=len(frame))
    frame["AGE"] = rng.integers(18, 76, size=len(frame))
    for name in ("PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"):
        frame[name] = rng.integers(-2, 10, size=len(frame))
    labels = ((frame["PAY_1"] >= 2) | (frame["LIMIT_BAL"] < 50_000)).astype(int)
    estimator = LogisticRegression(max_iter=1000).fit(frame, labels)
    model_path = tmp_path / "logistic_regression.joblib"
    joblib.dump(estimator, model_path)
    model_hash = sha256_file(model_path)

    model_manifest_path = tmp_path / "logistic_regression.manifest.json"
    model_manifest_path.write_text(
        json.dumps(
            {
                "model_name": "logistic_regression",
                "model_version": "fixture-1",
                "artifact_sha256": model_hash,
                "feature_names_and_order": list(FEATURE_COLUMNS),
            }
        ),
        encoding="utf-8",
    )
    calibration_path = tmp_path / "logistic_regression_calibrator.json"
    calibration_path.write_text(
        json.dumps(
            {
                "schema_version": "creditguard.calibration.v1",
                "method": "none",
                "clip": 1e-6,
                "parameters": {},
            }
        ),
        encoding="utf-8",
    )
    calibration_manifest_path = tmp_path / "logistic_regression_calibration_manifest.json"
    calibration_manifest_path.write_text(
        json.dumps(
            {
                "model_name": "logistic_regression",
                "model_version": "fixture-1",
                "calibration_method": "none",
                "calibrator_sha256": sha256_file(calibration_path),
                "original_model_sha256": model_hash,
                "selected_threshold": 0.38,
                "serving_approved": True,
            }
        ),
        encoding="utf-8",
    )
    return {
        "model_path": model_path,
        "model_manifest_path": model_manifest_path,
        "calibration_path": calibration_path,
        "calibration_manifest_path": calibration_manifest_path,
        "model_hash": model_hash,
    }


def load_fixture(artifacts, **overrides):
    arguments = {
        "model_path": artifacts["model_path"],
        "model_manifest_path": artifacts["model_manifest_path"],
        "calibration_path": artifacts["calibration_path"],
        "calibration_manifest_path": artifacts["calibration_manifest_path"],
        "risk_band_low_max": 0.25,
        "risk_band_medium_max": 0.60,
        "risk_band_configuration": "provisional",
    }
    arguments.update(overrides)
    return load_model_bundle(**arguments)


def test_verified_fitted_model_and_calibrator_load_once(artifact_set) -> None:
    bundle = load_fixture(artifact_set)
    assert bundle.model_version == "fixture-1"
    assert bundle.threshold == pytest.approx(0.38)
    assert bundle.predict({name: 0 for name in FEATURE_COLUMNS} | {
        "LIMIT_BAL": 100000.0, "EDUCATION": 2, "AGE": 35
    }) >= 0.0


def test_model_checksum_mismatch_blocks_loading(artifact_set) -> None:
    artifact_set["model_path"].write_bytes(artifact_set["model_path"].read_bytes() + b"tamper")
    with pytest.raises(ArtifactIntegrityError, match="Model artifact SHA256"):
        load_fixture(artifact_set)


def test_calibration_checksum_mismatch_blocks_loading(artifact_set) -> None:
    artifact_set["calibration_path"].write_text("{}", encoding="utf-8")
    with pytest.raises(ArtifactIntegrityError, match="Calibration artifact SHA256"):
        load_fixture(artifact_set)


def test_missing_risk_band_cutoffs_block_loading(artifact_set) -> None:
    with pytest.raises(ArtifactIntegrityError, match="Risk-band cut-offs"):
        load_fixture(artifact_set, risk_band_low_max=None)


def test_portable_platt_mapping_is_supported(artifact_set) -> None:
    artifacts = artifact_set
    artifacts["calibration_path"].write_text(
        json.dumps({
            "schema_version": "creditguard.calibration.v1",
            "method": "platt",
            "clip": 1e-6,
            "parameters": {"intercept": -0.2, "slope": 1.1},
        }),
        encoding="utf-8",
    )
    manifest = json.loads(artifacts["calibration_manifest_path"].read_text(encoding="utf-8"))
    manifest["calibration_method"] = "platt"
    manifest["calibrator_sha256"] = sha256_file(artifacts["calibration_path"])
    artifacts["calibration_manifest_path"].write_text(json.dumps(manifest), encoding="utf-8")
    bundle = load_fixture(artifacts)
    calibrated = bundle.calibration.transform(np.asarray([0.1, 0.5, 0.9]))
    assert np.all(np.diff(calibrated) > 0)
    assert np.isfinite(calibrated).all()
