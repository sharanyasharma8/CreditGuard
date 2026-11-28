"""Round-trip tests for serving-portable calibration JSON."""
from __future__ import annotations

import json

import numpy as np
import pytest

import development.calibration_security as calibration_security
from development.calibrate import (
    IsotonicCalibrator,
    PlattCalibrator,
    _persist_calibrator_authorized,
    sha256_file,
)
from serving.calibration import (
    PortableCalibrationError,
    apply_portable_calibrator,
)


def fixture_values():
    rng = np.random.default_rng(77)
    probs = np.linspace(0.01, 0.99, 160)
    true_probabilities = 1 / (
        1 + np.exp(-(-0.7 + 1.45 * np.log(probs / (1 - probs))))
    )
    labels = (rng.random(len(probs)) < true_probabilities).astype(int)
    return labels, probs


def synthetic_authorization(monkeypatch, model_metadata_record: dict):
    verified = {
        "hashes": {"dataset_sha256": "c" * 64},
        "model_metadata": {"logistic_regression": model_metadata_record},
    }
    monkeypatch.setattr(
        calibration_security,
        "_validate_github_oidc_token",
        lambda _token: {"test_only": True},
    )
    monkeypatch.setattr(
        calibration_security,
        "_verify_fixed_handoff",
        lambda: (verified, "a" * 64, "b" * 64),
    )
    return calibration_security._authorize_calibration_runtime(
        "synthetic-portable-test-token"
    )["authorization"]


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_portable_json_round_trip_matches_development_calibrator(tmp_path, method, monkeypatch):
    labels, raw_probability = fixture_values()
    model_path = tmp_path / "candidate.joblib"
    model_path.write_bytes(b"synthetic-model-fixture")
    model_manifest_path = tmp_path / "candidate.manifest.json"
    model_manifest = {
        "model_name": "logistic_regression",
        "artifact_sha256": sha256_file(model_path),
        "model_version": "fixture-1",
    }
    model_manifest_path.write_text(
        json.dumps(model_manifest, sort_keys=True),
        encoding="utf-8",
    )
    hashes = {
        "model_manifest_sha256": sha256_file(model_manifest_path),
        "dataset_sha256": "b" * 64,
        "training_split_sha256": "c" * 64,
        "validation_split_sha256": "d" * 64,
        "validation_labels_sha256": "e" * 64,
        "split_manifest_sha256": "f" * 64,
        "validation_predictions_sha256": "1" * 64,
    }
    model_metadata_record = {
        "artifact_path": model_path,
        "artifact_sha256": sha256_file(model_path),
        "manifest_path": model_manifest_path,
        "model_manifest_sha256": hashes["model_manifest_sha256"],
        "model_manifest": model_manifest,
        "model_version": "fixture-1",
        "feature_names_and_order": ["feature_a", "feature_b"],
        "training_model_identifier": "synthetic-run",
        "source_git_commit": "a" * 40,
        "training_source_revision": "",
        "integration_provenance": {},
    }
    authorization = synthetic_authorization(monkeypatch, model_metadata_record)
    calibrator = (
        PlattCalibrator().fit(raw_probability, labels, authorization=authorization)
        if method == "platt"
        else IsotonicCalibrator().fit(raw_probability, labels, authorization=authorization)
    )
    artifact_path, manifest_path = _persist_calibrator_authorized(
        calibrator,
        authorization=authorization,
        output_dir=tmp_path / "calibrators",
        model_name="logistic_regression",
        model_version="fixture-1",
        original_model_path=model_path,
        original_model_sha256=sha256_file(model_path),
        model_metadata_record=model_metadata_record,
        training_model_identifier="synthetic-run",
        feature_names_and_order=["feature_a", "feature_b"],
        oof_metrics={
            "log_loss": 0.45,
            "brier_score": 0.18,
            "validation_rows": len(labels),
            "duplicate_groups": len(labels),
            "folds": 5,
        },
        threshold=0.4,
        threshold_objective={
            "name": "weighted_false_negative_false_positive_cost",
            "selected_average_cost": 1.2,
            "default_0_50_average_cost": 1.4,
            "selection_rule": "Synthetic round-trip check.",
        },
        false_negative_cost=5.0,
        false_positive_cost=1.0,
        random_seed=42,
        source_commit="a" * 40,
        **hashes,
    )

    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    portable = apply_portable_calibrator(raw_probability, artifact)
    expected = calibrator.predict(raw_probability)

    np.testing.assert_allclose(portable, expected, rtol=0, atol=1e-12)
    assert set(artifact) == {"schema_version", "method", "clip", "parameters"}
    assert artifact["schema_version"] == "creditguard.calibration.v1"
    assert artifact["method"] == method
    assert 0 < artifact["clip"] < 0.5
    assert manifest["model_version"] == "fixture-1"
    assert manifest["calibration_method"] == method
    assert manifest["selected_threshold"] == 0.4
    assert manifest["false_negative_cost"] == 5.0
    assert manifest["false_positive_cost"] == 1.0
    assert manifest["serving_approved"] is False
    assert manifest["calibrator_sha256"] == sha256_file(artifact_path)
    assert manifest["model_manifest_sha256"] == hashes["model_manifest_sha256"]


def test_portable_consumer_rejects_missing_or_non_finite_parameters():
    base = {
        "schema_version": "creditguard.calibration.v1",
        "method": "platt",
        "clip": 1e-6,
    }
    with pytest.raises(PortableCalibrationError, match="intercept and slope"):
        apply_portable_calibrator([0.2], {**base, "parameters": {"slope": 1.0}})
    with pytest.raises(PortableCalibrationError, match="finite"):
        apply_portable_calibrator(
            [0.2],
            {**base, "parameters": {"intercept": float("inf"), "slope": 1.0}},
        )


def test_portable_isotonic_supports_constant_mapping_with_serving_shape():
    artifact = {
        "schema_version": "creditguard.calibration.v1",
        "method": "isotonic",
        "clip": 1e-6,
        "parameters": {
            "x_thresholds": [0.0, 1.0],
            "y_thresholds": [0.25, 0.25],
        },
    }
    output = apply_portable_calibrator([0.1, 0.4, 0.9], artifact)
    np.testing.assert_allclose(output, [0.25, 0.25, 0.25])


def test_portable_isotonic_rejects_single_threshold_unlike_serving_contract():
    artifact = {
        "schema_version": "creditguard.calibration.v1",
        "method": "isotonic",
        "clip": 1e-6,
        "parameters": {"x_thresholds": [0.4], "y_thresholds": [0.25]},
    }
    with pytest.raises(PortableCalibrationError, match="malformed"):
        apply_portable_calibrator([0.1, 0.4, 0.9], artifact)


def test_portable_consumer_rejects_invalid_schema_or_probabilities():
    with pytest.raises(PortableCalibrationError, match="schema_version"):
        apply_portable_calibrator(
            [0.2],
            {"schema_version": "wrong", "method": "platt"},
        )
    with pytest.raises(PortableCalibrationError, match="finite values"):
        apply_portable_calibrator(
            [np.nan],
            {
                "schema_version": "creditguard.calibration.v1",
                "method": "platt",
                "parameters": {"intercept": 0.0, "slope": 1.0},
            },
        )
