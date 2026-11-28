"""Shared synthetic fixtures for CreditGuard API and artifact tests."""

from __future__ import annotations

import json
import platform
from importlib.metadata import version
from pathlib import Path
from typing import Any

import pytest


class RecordingLogger:
    """In-memory test double that records the logger's public call contract."""

    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []
        self.closed = False

    def log_prediction(self, **record: Any) -> None:
        self.rows.append(dict(record))

    def close(self) -> None:
        self.closed = True


def valid_record(seed: int = 1) -> dict[str, int | float]:
    """Return one synthetic, schema-valid observation."""
    import numpy as np

    rng = np.random.default_rng(seed)
    record: dict[str, int | float] = {
        "LIMIT_BAL": float(80_000 + (seed % 250) * 1_000),
        "EDUCATION": int(seed % 4) + 1,
        "AGE": int(21 + seed % 55),
    }
    for name in ("PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"):
        record[name] = int(rng.integers(-2, 10))
    for name in (
        "BILL_AMT1",
        "BILL_AMT2",
        "BILL_AMT3",
        "BILL_AMT4",
        "BILL_AMT5",
        "BILL_AMT6",
        "PAY_AMT1",
        "PAY_AMT2",
        "PAY_AMT3",
        "PAY_AMT4",
        "PAY_AMT5",
        "PAY_AMT6",
    ):
        record[name] = float(rng.normal(20_000, 35_000))
    return record


@pytest.fixture(scope="session")
def test_pipeline():
    """Fit a small synthetic sklearn pipeline solely for API tests."""
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    from serving.schemas import FEATURE_COLUMNS

    records = [valid_record(index + 10) for index in range(300)]
    frame = pd.DataFrame(records, columns=list(FEATURE_COLUMNS))
    labels = (
        (frame["PAY_1"] >= 2)
        | (frame["PAY_2"] >= 3)
        | (frame["LIMIT_BAL"] < 175_000)
    ).astype(int)
    if labels.nunique() != 2:
        raise AssertionError("Synthetic test fixture must contain both target classes.")

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=2000, random_state=42)),
        ]
    )
    return pipeline.fit(frame, labels)


@pytest.fixture
def test_bundle(test_pipeline):
    """Wrap the isolated synthetic pipeline in a serving bundle."""
    from serving.model_loader import CalibrationMapping, ModelBundle
    from serving.schemas import FEATURE_COLUMNS

    return ModelBundle(
        pipeline=test_pipeline,
        model_name="logistic_regression",
        model_version="test-fixture-1",
        threshold=0.38,
        calibration_method="none",
        calibration=CalibrationMapping(method="none", clip=1e-6),
        risk_band_low_max=0.25,
        risk_band_medium_max=0.60,
        risk_band_configuration="provisional",
        model_manifest={
            "feature_names_and_order": list(FEATURE_COLUMNS),
            "excluded_columns": ["ID", "SEX", "MARRIAGE"],
        },
    )


@pytest.fixture
def api_client(test_bundle):
    """Yield a FastAPI TestClient with only an injected test model."""
    from fastapi.testclient import TestClient

    from serving.app import AppSettings, create_app

    logger = RecordingLogger()
    app = create_app(
        model_bundle=test_bundle,
        settings=AppSettings(
            api_key="unit-test-key",
            rate_limit="2000/minute",
            max_body_bytes=1_048_576,
            inference_timeout_seconds=30.0,
        ),
        prediction_logger=logger,
    )
    with TestClient(app) as client:
        client.headers.update({"X-API-Key": "unit-test-key"})
        yield client, logger, test_bundle


@pytest.fixture
def artifact_set(tmp_path: Path, test_pipeline) -> dict[str, Path | str]:
    """Write an isolated, fully synthetic model/calibration bundle for loader tests."""
    import hashlib

    import joblib

    from serving.model_loader import sha256_file
    from serving.schemas import FEATURE_COLUMNS

    model_name = "logistic_regression"
    model_version = "test-fixture-1"
    model_path = tmp_path / f"{model_name}.joblib"
    model_manifest_path = tmp_path / f"{model_name}.manifest.json"
    calibration_path = tmp_path / f"{model_name}_calibrator.json"
    calibration_manifest_path = tmp_path / f"{model_name}_calibration_manifest.json"

    joblib.dump(test_pipeline, model_path)
    model_hash = sha256_file(model_path)
    model_manifest = {
        "model_name": model_name,
        "model_version": model_version,
        "artifact_filename": model_path.name,
        "artifact_sha256": model_hash,
        "artifact_format": "sklearn.pipeline.Pipeline",
        "algorithm": "LogisticRegression",
        "dependency_versions": {
            package: version(package)
            for package in ("joblib", "numpy", "pandas", "scikit-learn")
        },
        "python_version": platform.python_version(),
        "feature_names_and_order": list(FEATURE_COLUMNS),
        "excluded_columns": ["ID", "SEX", "MARRIAGE"],
        "sensitive_attributes_excluded": ["SEX", "MARRIAGE"],
        "test_data_accessed": False,
    }
    model_manifest_path.write_text(
        json.dumps(model_manifest, indent=2),
        encoding="utf-8",
    )
    model_manifest_hash = sha256_file(model_manifest_path)

    calibration_artifact = {
        "schema_version": "creditguard.calibration.v1",
        "method": "none",
        "clip": 1e-6,
        "parameters": {},
    }
    calibration_path.write_text(
        json.dumps(calibration_artifact, indent=2),
        encoding="utf-8",
    )
    calibration_hash = hashlib.sha256(calibration_path.read_bytes()).hexdigest()
    calibration_manifest = {
        "model_name": model_name,
        "model_version": model_version,
        "original_model_sha256": model_hash,
        "model_manifest_sha256": model_manifest_hash,
        "feature_names_and_order": list(FEATURE_COLUMNS),
        "calibration_method": "none",
        "calibrator_artifact": calibration_path.name,
        "calibrator_sha256": calibration_hash,
        "selected_threshold": 0.38,
        "serving_approved": True,
    }
    calibration_manifest_path.write_text(
        json.dumps(calibration_manifest, indent=2),
        encoding="utf-8",
    )
    return {
        "model_path": model_path,
        "model_manifest_path": model_manifest_path,
        "calibration_path": calibration_path,
        "calibration_manifest_path": calibration_manifest_path,
        "model_name": model_name,
        "model_version": model_version,
    }


def load_test_bundle(artifact_set: dict[str, Any]):
    """Load only the disposable fixture bundle using the production loader."""
    from serving.model_loader import load_model_bundle

    return load_model_bundle(
        model_path=artifact_set["model_path"],
        model_manifest_path=artifact_set["model_manifest_path"],
        calibration_path=artifact_set["calibration_path"],
        calibration_manifest_path=artifact_set["calibration_manifest_path"],
        risk_band_low_max=0.25,
        risk_band_medium_max=0.60,
        risk_band_configuration="provisional",
    )
