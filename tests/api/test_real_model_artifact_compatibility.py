"""Real trained-artifact compatibility using synthetic serving requests only.

The CI job extracts only the three model joblib files and their manifests from a
verified model-training workflow artifact. No validation/test feature rows,
labels, predictions, or split files are opened by this test.
"""

# ruff: noqa: I001

from __future__ import annotations

import json
import os
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import RecordingLogger, valid_record
from fastapi.testclient import TestClient

from serving.app import AppSettings, create_app
from serving.model_loader import load_model_bundle, sha256_file
from serving.schemas import FEATURE_COLUMNS


MODEL_DIR = Path(os.environ.get("CREDITGUARD_REAL_MODEL_DIR", ".missing-real-models"))
MODEL_NAMES = ("logistic_regression", "random_forest", "xgboost")


def _write_ephemeral_identity_calibration(
    model_dir: Path,
    model_name: str,
    model_manifest: dict,
    model_manifest_path: Path,
) -> tuple[Path, Path]:
    """Create a temporary identity mapping; never modify the training artifact."""
    calibration_dir = model_dir / "ephemeral-serving-fixtures"
    calibration_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = calibration_dir / f"{model_name}_calibrator.json"
    manifest_path = calibration_dir / f"{model_name}_calibration_manifest.json"
    artifact = {
        "schema_version": "creditguard.calibration.v1",
        "method": "none",
        "clip": 1e-6,
        "parameters": {},
    }
    artifact_path.write_text(
        json.dumps(artifact, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "model_name": model_name,
        "model_version": model_manifest["model_version"],
        "original_model_sha256": model_manifest["artifact_sha256"],
        "model_manifest_sha256": sha256_file(model_manifest_path),
        "feature_names_and_order": list(FEATURE_COLUMNS),
        "calibration_method": "none",
        "calibrator_artifact": artifact_path.name,
        "calibrator_sha256": sha256_file(artifact_path),
        "selected_threshold": 0.50,
        # This is an isolated synthetic fixture, not the real PR #4 manifest.
        "serving_approved": True,
    }
    manifest_path.write_text(
        json.dumps(manifest, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return artifact_path, manifest_path


@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_real_training_pipeline_loads_and_api_matches_offline_synthetic(
    tmp_path: Path,
    model_name: str,
) -> None:
    if not MODEL_DIR.is_dir():
        pytest.skip("Real model artifacts are supplied only by the dedicated CI job.")

    model_path = MODEL_DIR / f"{model_name}.joblib"
    model_manifest_path = MODEL_DIR / f"{model_name}.manifest.json"
    if not model_path.is_file() or not model_manifest_path.is_file():
        pytest.fail(f"Allowlisted real model artifact/manifest is missing for {model_name}.")

    # Only model and manifest files are read here. No training/validation/test rows
    # or labels are opened. The manifest itself declares test_data_accessed=false.
    model_manifest = json.loads(model_manifest_path.read_text(encoding="utf-8"))
    assert model_manifest["test_data_accessed"] is False
    assert model_manifest["artifact_format"] == "sklearn.pipeline.Pipeline"
    assert model_manifest["feature_names_and_order"] == list(FEATURE_COLUMNS)
    assert model_manifest["algorithm"] in {
        "LogisticRegression",
        "RandomForestClassifier",
        "XGBClassifier",
    }
    for package in ("joblib", "numpy", "pandas", "scikit-learn"):
        assert version(package) == model_manifest["dependency_versions"][package]
    assert f"{sys.version_info.major}.{sys.version_info.minor}" == ".".join(
        model_manifest["python_version"].split(".")[:2]
    )

    calibration_path, calibration_manifest_path = _write_ephemeral_identity_calibration(
        tmp_path,
        model_name,
        model_manifest,
        model_manifest_path,
    )

    def load_bundle():
        return load_model_bundle(
            model_path=model_path,
            model_manifest_path=model_manifest_path,
            calibration_path=calibration_path,
            calibration_manifest_path=calibration_manifest_path,
            risk_band_low_max=0.25,
            risk_band_medium_max=0.60,
            risk_band_configuration="provisional",
        )

    bundle = load_bundle()
    assert type(bundle.pipeline).__module__ == "sklearn.pipeline"
    assert type(bundle.pipeline).__name__ == "Pipeline"
    assert bundle.model_manifest["algorithm"] == model_manifest["algorithm"]
    assert not any(
        name == "development" or name.startswith("development.")
        for name in sys.modules
    )

    # Generate new synthetic inputs; they are not rows from any project split.
    records = [valid_record(seed) for seed in (8301, 8302, 8303, 8304, 8305, 8306)]
    frame = pd.DataFrame(records, columns=list(FEATURE_COLUMNS))
    positive_class = int(np.flatnonzero(bundle.pipeline.classes_ == 1)[0])
    raw_offline = np.asarray(bundle.pipeline.predict_proba(frame), dtype=float)[
        :, positive_class
    ]
    expected = bundle.calibration.transform(raw_offline)

    logger = RecordingLogger()
    app = create_app(
        settings=AppSettings(
            api_key="real-artifact-compatibility-test-key",
            rate_limit="100/minute",
        ),
        model_loader=load_bundle,
        prediction_logger=logger,
    )
    with TestClient(app) as client:
        client.headers.update({"X-API-Key": "real-artifact-compatibility-test-key"})
        ready = client.get("/ready")
        batch = client.post("/v1/predict/batch", json=records)

    assert ready.status_code == 200
    assert ready.json()["model_name"] == model_name
    assert ready.json()["model_version"] == model_manifest["model_version"]
    assert batch.status_code == 200
    observed = np.asarray(
        [row["probability_of_default"] for row in batch.json()["predictions"]],
        dtype=float,
    )
    assert observed.shape == expected.shape
    assert np.max(np.abs(observed - expected)) <= 1e-9

    # Request logging remains metadata-only; no feature fields are passed.
    allowed_logger_fields = {
        "request_id",
        "model_version",
        "customer_reference",
        "probability",
        "decision",
    }
    assert len(logger.rows) == len(records)
    assert all(set(row) == allowed_logger_fields for row in logger.rows)
    assert all(not (set(row) & set(FEATURE_COLUMNS)) for row in logger.rows)
