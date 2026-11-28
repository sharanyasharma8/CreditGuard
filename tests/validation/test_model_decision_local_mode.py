"""Regression tests for Account 5's clean-clone local input mode."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from run_model_decision_diagnostics import (  # noqa: E402
    validate_local_prediction_export,
)

HASH_DATASET = "a" * 64
HASH_TRAIN = "b" * 64
HASH_VALIDATION = "c" * 64


def prediction_fixture() -> tuple[pd.DataFrame, dict[str, object]]:
    labels = np.asarray([0, 1, 0, 1], dtype=np.int8)
    row_keys = [
        "uci-00001",
        "uci-00002",
        "uci-00003",
        "uci-00004",
    ]
    validation = {"y": labels, "row_keys": row_keys}
    rows = []
    for candidate_index, candidate in enumerate(
        ("logistic_regression", "random_forest", "xgboost")
    ):
        probabilities = np.asarray(
            [0.12, 0.81, 0.24, 0.76],
            dtype=float,
        ) + candidate_index * 0.01
        for position in reversed(range(len(labels))):
            rows.append(
                {
                    "model_name": candidate,
                    "row_key": row_keys[position],
                    "target_label": int(labels[position]),
                    "validation_position": position,
                    "raw_probability": probabilities[position],
                    "dataset_sha256": HASH_DATASET,
                    "training_split_sha256": HASH_TRAIN,
                    "validation_split_sha256": HASH_VALIDATION,
                }
            )
    return pd.DataFrame(rows), validation


def test_local_prediction_export_aligns_positions_and_all_three_models():
    predictions, validation = prediction_fixture()
    probabilities = validate_local_prediction_export(
        predictions,
        validation,
        dataset_sha256=HASH_DATASET,
        training_split_sha256=HASH_TRAIN,
        validation_split_sha256=HASH_VALIDATION,
    )
    assert set(probabilities) == {
        "logistic_regression",
        "random_forest",
        "xgboost",
    }
    for candidate_index, candidate in enumerate(probabilities):
        expected = np.asarray([0.12, 0.81, 0.24, 0.76]) + candidate_index * 0.01
        np.testing.assert_allclose(probabilities[candidate], expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    ("column", "value", "error_match"),
    [
        ("row_key", "uci-99999", "row keys/order"),
        ("target_label", 0, "labels do not match"),
        ("dataset_sha256", "f" * 64, "provenance mismatch"),
        ("raw_probability", np.nan, "finite and in"),
    ],
)
def test_local_prediction_export_rejects_tampered_validation_rows(
    column: str,
    value: object,
    error_match: str,
):
    predictions, validation = prediction_fixture()
    predictions.loc[0, column] = value
    with pytest.raises(RuntimeError, match=error_match):
        validate_local_prediction_export(
            predictions,
            validation,
            dataset_sha256=HASH_DATASET,
            training_split_sha256=HASH_TRAIN,
            validation_split_sha256=HASH_VALIDATION,
        )


def test_local_prediction_export_rejects_missing_candidate_coverage():
    predictions, validation = prediction_fixture()
    predictions = predictions.loc[
        predictions["model_name"] != "xgboost"
    ]
    with pytest.raises(RuntimeError, match="all three candidates"):
        validate_local_prediction_export(
            predictions,
            validation,
            dataset_sha256=HASH_DATASET,
            training_split_sha256=HASH_TRAIN,
            validation_split_sha256=HASH_VALIDATION,
        )


def test_local_prediction_export_rejects_incomplete_positions():
    predictions, validation = prediction_fixture()
    mask = predictions["model_name"] == "random_forest"
    predictions.loc[mask, "validation_position"] = 0
    with pytest.raises(RuntimeError, match="positions are incomplete"):
        validate_local_prediction_export(
            predictions,
            validation,
            dataset_sha256=HASH_DATASET,
            training_split_sha256=HASH_TRAIN,
            validation_split_sha256=HASH_VALIDATION,
        )
