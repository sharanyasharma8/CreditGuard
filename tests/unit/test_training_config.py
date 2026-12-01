"""Regression tests for the registered end-to-end model-training configuration."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest
import yaml
from sklearn.model_selection import RandomizedSearchCV
from sklearn.preprocessing import StandardScaler

from development.train import TrainingConfigurationError, build_search

ROOT = Path(__file__).resolve().parents[2]


def _load_project_params() -> dict:
    loaded = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError("params.yaml must contain a mapping at its root")
    return loaded


def test_registered_xgboost_search_space_builds_without_fitting() -> None:
    params = _load_project_params()
    config = params["models"]["xgboost"]

    search = build_search("xgboost", StandardScaler(), params)

    assert isinstance(search, RandomizedSearchCV)
    assert search.n_iter == 40
    assert search.param_distributions == {
        "learning_rate": [0.03, 0.05, 0.1],
        "max_depth": [2, 3, 4, 5],
        "n_estimators": [200, 400, 600],
        "subsample": [0.7, 0.85, 1.0],
        "colsample_bytree": [0.7, 0.85, 1.0],
        "min_child_weight": [1, 3, 5],
        "reg_lambda": [1, 5, 10],
    }
    assert config["early_stopping_rounds"] == 25
    assert config["scale_pos_weight"] == 1.0


def test_historical_missing_xgboost_space_fails_with_actionable_error() -> None:
    params = deepcopy(_load_project_params())
    config = params["models"]["xgboost"]
    for name in (
        "learning_rate",
        "max_depth",
        "n_estimators",
        "subsample",
        "colsample_bytree",
        "min_child_weight",
        "reg_lambda",
    ):
        config.pop(name)

    with pytest.raises(
        TrainingConfigurationError,
        match="Missing XGBoost search values: learning_rate",
    ):
        build_search("xgboost", StandardScaler(), params)
