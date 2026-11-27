"""Tests for MLflow metadata contracts that do not require a tracking server."""

from __future__ import annotations

import pytest


class FakeMlflow:
    def __init__(self) -> None:
        self.params = None
        self.tags = None

    def log_params(self, values: dict[str, str]) -> None:
        self.params = values

    def set_tags(self, values: dict[str, str]) -> None:
        self.tags = values


def test_experiment_name_matches_phase_assignment() -> None:
    pytest.importorskip("sklearn")
    from development.train import EXPERIMENT_NAME

    assert EXPERIMENT_NAME == "creditguard-phase1-model-development"


def test_training_metadata_separates_params_and_provenance_tags() -> None:
    pytest.importorskip("sklearn")
    from development.train import _log_tracking_metadata

    mlflow = FakeMlflow()
    _log_tracking_metadata(
        mlflow,
        {
            "model_name": "logistic_regression",
            "cv_folds": 5,
            "random_seed": 42,
            "source_commit": "abc123",
            "dataset_sha256": "deadbeef",
            "training_input_sha256": "feedface",
        },
    )

    assert mlflow.params == {
        "model_name": "logistic_regression",
        "cv_folds": "5",
        "random_seed": "42",
        "training_input_sha256": "feedface",
    }
    assert mlflow.tags == {"source_commit": "abc123", "dataset_sha256": "deadbeef"}
