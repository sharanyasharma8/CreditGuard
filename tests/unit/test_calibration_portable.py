"""Round-trip tests for serving-portable calibration JSON."""
from __future__ import annotations

import json

import joblib
import numpy as np
import pytest

from serving.calibration import (
    PortableCalibrationError,
    apply_portable_calibrator,
)
from src.development.calibrate import (
    IsotonicCalibrator,
    PlattCalibrator,
    persist_calibrator,
    sha256_file,
)


def fixture_values():
    rng = np.random.default_rng(77)
    probs = np.linspace(0.01, 0.99, 160)
    true_probabilities = 1 / (
        1 + np.exp(-(-0.7 + 1.45 * np.log(probs / (1 - probs))))
    )
    labels = (rng.random(len(probs)) < true_probabilities).astype(int)
    return labels, probs


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_portable_json_round_trip_matches_development_calibrator(tmp_path, method):
    labels, raw_probability = fixture_values()
    calibrator = (
        PlattCalibrator().fit(raw_probability, labels)
        if method == "platt"
        else IsotonicCalibrator().fit(raw_probability, labels)
    )
    model_path = tmp_path / "candidate.joblib"
    joblib.dump({"candidate": "synthetic-fixture"}, model_path)
    hashes = {
        "model_manifest_sha256": "a" * 64,
        "dataset_sha256": "b" * 64,
        "training_split_sha256": "c" * 64,
        "validation_split_sha256": "d" * 64,
        "validation_labels_sha256": "e" * 64,
        "split_manifest_sha256": "f" * 64,
        "validation_predictions_sha256": "1" * 64,
    }
    artifact_path, manifest_path = persist_calibrator(
        calibrator,
        output_dir=tmp_path / "calibrators",
        model_name="logistic_regression",
        model_version="fixture-1",
        original_model_path=model_path,
        original_model_sha256=sha256_file(model_path),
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
    assert artifact["format"] == "creditguard.portable-calibrator"
    assert artifact["calibration_method"] == method
    assert artifact["input_schema"]["probability_field"] == "raw_probability"
    assert artifact["model"]["feature_names_and_order"] == ["feature_a", "feature_b"]
    assert artifact["threshold"]["false_negative_cost"] == 5.0
    assert artifact["threshold"]["false_positive_cost"] == 1.0
    assert manifest["calibrator_sha256"] == sha256_file(artifact_path)
    assert manifest["model_manifest_sha256"] == hashes["model_manifest_sha256"]
    assert "joblib" not in artifact_path.read_text(encoding="utf-8").lower()


def test_portable_consumer_rejects_missing_or_non_finite_parameters():
    base = {
        "format": "creditguard.portable-calibrator",
        "schema_version": 1,
        "calibration_method": "platt",
        "probability_clip": 1e-6,
    }
    with pytest.raises(PortableCalibrationError, match="intercept and slope"):
        apply_portable_calibrator([0.2], {**base, "parameters": {"slope": 1.0}})
    with pytest.raises(PortableCalibrationError, match="finite"):
        apply_portable_calibrator(
            [0.2],
            {**base, "parameters": {"intercept": float("inf"), "slope": 1.0}},
        )


def test_portable_isotonic_supports_single_observed_level():
    artifact = {
        "format": "creditguard.portable-calibrator",
        "schema_version": 1,
        "calibration_method": "isotonic",
        "probability_clip": 1e-6,
        "parameters": {"x_thresholds": [0.4], "y_thresholds": [0.25]},
    }
    output = apply_portable_calibrator([0.1, 0.4, 0.9], artifact)
    np.testing.assert_allclose(output, [0.25, 0.25, 0.25])


def test_portable_consumer_rejects_invalid_schema_or_probabilities():
    with pytest.raises(PortableCalibrationError, match="format"):
        apply_portable_calibrator(
            [0.2],
            {"schema_version": 1, "calibration_method": "platt"},
        )
    with pytest.raises(PortableCalibrationError, match="finite values"):
        apply_portable_calibrator(
            [np.nan],
            {
                "format": "creditguard.portable-calibrator",
                "schema_version": 1,
                "calibration_method": "platt",
                "parameters": {"intercept": 0.0, "slope": 1.0},
            },
        )
