"""Tests for experiment metadata logging."""

from __future__ import annotations

from development.train import EXPERIMENT_NAME, _log_tracking_metadata


class FakeMlflow:
    def __init__(self) -> None:
        self.params = None
        self.tags = None

    def log_params(self, values: dict[str, str]) -> None:
        self.params = values

    def set_tags(self, values: dict[str, str]) -> None:
        self.tags = values


def test_experiment_name_is_stable() -> None:
    assert EXPERIMENT_NAME == "creditguard-model-development"


def test_training_metadata_separates_parameters_and_provenance_tags() -> None:
    mlflow = FakeMlflow()
    _log_tracking_metadata(
        mlflow,
        {
            "model_name": "logistic_regression",
            "cv_folds": 5,
            "random_seed": 42,
            "source_commit": "abc123",
            "dataset_sha256": "deadbeef",
            "training_split_sha256": "feedface",
        },
    )

    assert mlflow.params == {
        "model_name": "logistic_regression",
        "cv_folds": "5",
        "random_seed": "42",
        "training_split_sha256": "feedface",
    }
    assert mlflow.tags == {"source_commit": "abc123", "dataset_sha256": "deadbeef"}
