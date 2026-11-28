"""File-backed calibration-to-serving contract using synthetic Logistic Regression artifacts."""

from __future__ import annotations

import json
import platform
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from serving.app import AppSettings, create_app
from serving.model_loader import ArtifactIntegrityError, load_model_bundle, sha256_file
from serving.schemas import FEATURE_COLUMNS


class RecordingLogger:
    """Keep the API fixture's logger in-memory and avoid storing input features."""

    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def log_prediction(self, **record: Any) -> None:
        self.rows.append(dict(record))

    def close(self) -> None:
        pass


def _synthetic_record(seed: int) -> dict[str, int | float]:
    """Build one schema-valid fixture row without external customer-like data."""
    rng = np.random.default_rng(seed)
    record: dict[str, int | float] = {
        "LIMIT_BAL": float(80_000 + (seed % 250) * 1_000),
        "EDUCATION": int(seed % 4) + 1,
        "AGE": int(21 + seed % 55),
    }
    for name in ("PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"):
        record[name] = int(rng.integers(-2, 10))
    for name in (
        "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
        "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
    ):
        record[name] = float(rng.normal(20_000, 35_000))
    return record


MODEL_NAME = "logistic_regression"
MODEL_VERSION = "calibration-integration-fixture-1"
CALIBRATION_CLIP = 1e-6
PLATT_INTERCEPT = -0.35
PLATT_SLOPE = 1.12


def _write_portable_bundle(
    root: Path,
    pipeline: Any,
    *,
    serving_approved: bool = True,
) -> dict[str, Path]:
    """Write a disposable model, model manifest, portable JSON and sidecar manifest."""
    import joblib

    root.mkdir(parents=True, exist_ok=True)
    model_path = root / f"{MODEL_NAME}.joblib"
    model_manifest_path = root / f"{MODEL_NAME}.manifest.json"
    calibration_path = root / f"{MODEL_NAME}_calibrator.json"
    calibration_manifest_path = root / f"{MODEL_NAME}_calibration_manifest.json"

    # This is an ordinary scikit-learn fitted Pipeline: it has no development imports.
    joblib.dump(pipeline, model_path)
    model_manifest = {
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "artifact_filename": model_path.name,
        "artifact_sha256": sha256_file(model_path),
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
        json.dumps(model_manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    # Matches the four-field portable JSON emitted by PR #4's persist_calibrator.
    calibration_artifact = {
        "schema_version": "creditguard.calibration.v1",
        "method": "platt",
        "clip": CALIBRATION_CLIP,
        "parameters": {
            "intercept": PLATT_INTERCEPT,
            "slope": PLATT_SLOPE,
        },
    }
    calibration_path.write_text(
        json.dumps(calibration_artifact, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    # PR #4 exports these binding fields; approval is true only in this disposable
    # integration fixture so that the serving success path can be exercised.
    calibration_manifest = {
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "original_model_sha256": sha256_file(model_path),
        "model_manifest_sha256": sha256_file(model_manifest_path),
        "feature_names_and_order": list(FEATURE_COLUMNS),
        "calibration_method": "platt",
        "calibrator_artifact": str(calibration_path.resolve()),
        "calibrator_sha256": sha256_file(calibration_path),
        "selected_threshold": 0.40,
        "serving_approved": serving_approved,
    }
    calibration_manifest_path.write_text(
        json.dumps(calibration_manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "model_path": model_path,
        "model_manifest_path": model_manifest_path,
        "calibration_path": calibration_path,
        "calibration_manifest_path": calibration_manifest_path,
    }


def _load(paths: dict[str, Path]):
    return load_model_bundle(
        model_path=paths["model_path"],
        model_manifest_path=paths["model_manifest_path"],
        calibration_path=paths["calibration_path"],
        calibration_manifest_path=paths["calibration_manifest_path"],
        risk_band_low_max=0.25,
        risk_band_medium_max=0.60,
        risk_band_configuration="provisional",
    )


def _rewrite_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _rewrite_calibration(paths: dict[str, Path], artifact: dict[str, Any]) -> None:
    _rewrite_json(paths["calibration_path"], artifact)
    manifest = json.loads(paths["calibration_manifest_path"].read_text(encoding="utf-8"))
    manifest["calibrator_sha256"] = sha256_file(paths["calibration_path"])
    _rewrite_json(paths["calibration_manifest_path"], manifest)


def _app(paths: dict[str, Path], logger: RecordingLogger):
    return create_app(
        settings=AppSettings(
            api_key="calibration-integration-test-key",
            rate_limit="100/minute",
        ),
        model_loader=lambda: _load(paths),
        prediction_logger=logger,
    )


def _offline_platt(raw_probabilities: np.ndarray) -> np.ndarray:
    clipped = np.clip(raw_probabilities, CALIBRATION_CLIP, 1.0 - CALIBRATION_CLIP)
    logits = np.log(clipped / (1.0 - clipped))
    scaled = PLATT_INTERCEPT + PLATT_SLOPE * logits
    return 1.0 / (1.0 + np.exp(-np.clip(scaled, -700.0, 700.0)))


def test_portable_calibration_loads_and_single_batch_api_match_offline(
    tmp_path,
    test_pipeline,
):
    paths = _write_portable_bundle(tmp_path, test_pipeline)
    logger = RecordingLogger()
    records = [_synthetic_record(seed) for seed in (701, 702, 703, 704)]
    assert len(FEATURE_COLUMNS) == 21
    frame = pd.DataFrame(records, columns=list(FEATURE_COLUMNS))
    assert tuple(frame.columns) == FEATURE_COLUMNS

    positive_class = int(np.flatnonzero(test_pipeline.classes_ == 1)[0])
    raw = test_pipeline.predict_proba(frame)[:, positive_class]
    expected = _offline_platt(raw)

    # JSON object key order is not semantic; the request model must still project
    # values into the canonical serving feature order.
    reversed_record = dict(reversed(list(records[0].items())))
    missing_feature_record = dict(records[0])
    missing_feature_record.pop(FEATURE_COLUMNS[-1])

    app = _app(paths, logger)
    with TestClient(app) as client:
        client.headers.update({"X-API-Key": "calibration-integration-test-key"})

        ready = client.get("/ready")
        single = client.post("/v1/predict", json=reversed_record)
        batch = client.post("/v1/predict/batch", json=records)
        missing_feature = client.post(
            "/v1/predict",
            json=missing_feature_record,
        )

    assert ready.status_code == 200
    assert ready.json()["status"] == "ready"
    assert single.status_code == 200
    assert batch.status_code == 200
    assert missing_feature.status_code == 422
    assert missing_feature.json()["error"]["code"] == "validation_error"

    prediction_fields = {
        "probability_of_default",
        "risk_band",
        "decision",
        "threshold",
        "model_version",
        "request_id",
    }
    single_payload = single.json()
    batch_payload = batch.json()
    assert set(single_payload) == prediction_fields
    assert set(batch_payload) == {"predictions", "count", "request_id"}
    assert all(set(item) == prediction_fields for item in batch_payload["predictions"])
    assert single.headers["X-Request-ID"] == single_payload["request_id"]
    assert batch.headers["X-Request-ID"] == batch_payload["request_id"]
    assert all(
        item["request_id"] == batch_payload["request_id"]
        for item in batch_payload["predictions"]
    )
    assert batch_payload["count"] == len(records)

    single_probability = single_payload["probability_of_default"]
    batch_probabilities = np.asarray(
        [item["probability_of_default"] for item in batch_payload["predictions"]],
        dtype=float,
    )
    assert abs(single_probability - expected[0]) <= 1e-9
    assert batch_probabilities.shape == expected.shape
    assert np.max(np.abs(batch_probabilities - expected)) <= 1e-9

    # The API logger contract is an explicit metadata allowlist, never model inputs.
    allowed_log_fields = {
        "request_id",
        "model_version",
        "customer_reference",
        "probability",
        "decision",
    }
    assert len(logger.rows) == len(records) + 1
    assert all(set(row) == allowed_log_fields for row in logger.rows)
    assert all(not (set(row) & set(FEATURE_COLUMNS)) for row in logger.rows)


@pytest.mark.parametrize(
    "invalid_case",
    [
        "model_missing",
        "calibration_missing",
        "calibration_checksum",
        "calibration_parameters",
        "model_manifest_checksum_binding",
        "model_feature_order",
        "calibration_feature_order",
        "calibration_model_version_mismatch",
        "approval_metadata_missing",
        "not_approved",
    ],
)
def test_readiness_fails_closed_for_missing_or_invalid_artifacts(
    tmp_path,
    test_pipeline,
    invalid_case,
):
    paths = _write_portable_bundle(tmp_path, test_pipeline)

    if invalid_case == "model_missing":
        paths["model_path"].unlink()
    elif invalid_case == "calibration_missing":
        paths["calibration_path"].unlink()
    elif invalid_case == "calibration_checksum":
        paths["calibration_path"].write_bytes(
            paths["calibration_path"].read_bytes() + b"tampered"
        )
    elif invalid_case == "calibration_parameters":
        artifact = json.loads(paths["calibration_path"].read_text(encoding="utf-8"))
        artifact["parameters"].pop("slope")
        _rewrite_calibration(paths, artifact)
    elif invalid_case == "model_manifest_checksum_binding":
        manifest = json.loads(
            paths["calibration_manifest_path"].read_text(encoding="utf-8")
        )
        manifest["model_manifest_sha256"] = "a" * 64
        _rewrite_json(paths["calibration_manifest_path"], manifest)
    elif invalid_case == "model_feature_order":
        manifest = json.loads(paths["model_manifest_path"].read_text(encoding="utf-8"))
        manifest["feature_names_and_order"] = list(reversed(FEATURE_COLUMNS))
        _rewrite_json(paths["model_manifest_path"], manifest)
    elif invalid_case == "calibration_feature_order":
        manifest = json.loads(
            paths["calibration_manifest_path"].read_text(encoding="utf-8")
        )
        manifest["feature_names_and_order"] = list(reversed(FEATURE_COLUMNS))
        _rewrite_json(paths["calibration_manifest_path"], manifest)
    elif invalid_case == "calibration_model_version_mismatch":
        manifest = json.loads(
            paths["calibration_manifest_path"].read_text(encoding="utf-8")
        )
        manifest["model_version"] = "incompatible-model-version"
        _rewrite_json(paths["calibration_manifest_path"], manifest)
    elif invalid_case == "approval_metadata_missing":
        manifest = json.loads(
            paths["calibration_manifest_path"].read_text(encoding="utf-8")
        )
        manifest.pop("serving_approved")
        _rewrite_json(paths["calibration_manifest_path"], manifest)
    elif invalid_case == "not_approved":
        manifest = json.loads(
            paths["calibration_manifest_path"].read_text(encoding="utf-8")
        )
        manifest["serving_approved"] = False
        _rewrite_json(paths["calibration_manifest_path"], manifest)

    app = _app(paths, RecordingLogger())
    with TestClient(app) as client:
        response = client.get("/ready")

    assert response.status_code == 503, invalid_case
    assert response.json()["error"]["code"] == "not_ready"


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("missing_slope", "Platt parameters must contain exactly intercept and slope"),
        ("non_finite_slope", "Platt parameters must be numeric"),
    ],
)
def test_loader_rejects_incomplete_or_non_finite_calibration_parameters(
    tmp_path,
    test_pipeline,
    mutation,
    message,
):
    paths = _write_portable_bundle(tmp_path, test_pipeline)
    artifact = json.loads(paths["calibration_path"].read_text(encoding="utf-8"))
    if mutation == "missing_slope":
        artifact["parameters"].pop("slope")
    else:
        artifact["parameters"]["slope"] = "Infinity"

    _rewrite_calibration(paths, artifact)
    with pytest.raises(ArtifactIntegrityError, match=message):
        _load(paths)


def test_calibration_export_default_approval_fails_closed(tmp_path, test_pipeline):
    paths = _write_portable_bundle(
        tmp_path,
        test_pipeline,
        serving_approved=False,
    )
    with pytest.raises(ArtifactIntegrityError, match="serving_approved"):
        _load(paths)
