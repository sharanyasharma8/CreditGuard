"""Unit tests for leakage-aware candidate pipeline construction and CV."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def params() -> dict:
    return {
        "project": {"version": "0.1.0"},
        "reproducibility": {"random_seed": 42},
        "models": {
            "logistic_regression": {
                "scoring": "neg_log_loss",
                "cv_folds": 5,
                "C": [0.01, 0.1, 1.0, 10.0, 100.0],
            },
            "random_forest": {
                "scoring": "neg_log_loss",
                "cv_folds": 5,
                "iterations": 40,
                "n_estimators": [10, 15],
                "max_depth": [None, 5],
                "min_samples_leaf": [1, 2],
                "max_features": ["sqrt", "log2"],
            },
            "xgboost": {"scoring": "neg_log_loss", "cv_folds": 5, "early_stopping": True,
                        "scale_pos_weight": 1.0},
        },
    }


@pytest.fixture
def preprocessor():
    pytest.importorskip("sklearn")
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    return ColumnTransformer(
        [("numeric", Pipeline([("imputer", SimpleImputer()), ("scale", StandardScaler())]),
          ["a", "b", "c", "d", "e", "f"])],
        remainder="drop",
    )


def _sample_frame() -> tuple[pd.DataFrame, pd.Series]:
    pytest.importorskip("sklearn")
    from sklearn.datasets import make_classification

    values, target = make_classification(
        n_samples=150,
        n_features=6,
        n_informative=4,
        n_redundant=0,
        random_state=42,
    )
    frame = pd.DataFrame(values, columns=list("abcdef"), index=np.arange(1000, 1150))
    labels = pd.Series(target, index=frame.index, name="target")
    return frame, labels


def test_all_estimator_factories_initialise(params: dict) -> None:
    pytest.importorskip("sklearn")
    pytest.importorskip("xgboost")
    from development.train import create_estimator

    logistic = create_estimator("logistic_regression", params["models"]["logistic_regression"], 42)
    forest = create_estimator("random_forest", params["models"]["random_forest"], 42)
    xgboost = create_estimator("xgboost", params["models"]["xgboost"], 42)

    assert logistic.max_iter >= 1000
    assert logistic.class_weight is None
    assert forest.random_state == 42
    assert forest.oob_score is True
    assert xgboost.get_params()["objective"] == "binary:logistic"
    assert xgboost.get_params()["scale_pos_weight"] == 1.0
    assert xgboost.get_params()["random_state"] == 42


def test_preprocessor_is_inside_pipeline_and_cloned(params: dict, preprocessor) -> None:
    pytest.importorskip("sklearn")
    from development.train import build_pipeline

    candidate = build_pipeline(
        "logistic_regression", preprocessor, params["models"]["logistic_regression"], 42
    )
    assert candidate.steps[0][0] == "preprocessor"
    assert candidate.named_steps["preprocessor"] is not preprocessor


def test_logistic_search_is_five_fold_stratified_and_multimetric(
    params: dict, preprocessor
) -> None:
    pytest.importorskip("sklearn")
    from sklearn.model_selection import GridSearchCV, StratifiedKFold

    from development.train import build_search

    search = build_search("logistic_regression", preprocessor, params)
    assert isinstance(search, GridSearchCV)
    assert isinstance(search.cv, StratifiedKFold)
    assert search.cv.n_splits == 5
    assert search.cv.shuffle is True
    assert search.cv.random_state == 42
    assert search.scoring["neg_log_loss"] == "neg_log_loss"
    assert search.refit == "neg_log_loss"
    assert search.param_grid == {"classifier__C": [0.01, 0.1, 1.0, 10.0, 100.0]}


def test_random_forest_search_uses_configured_iteration_pattern(
    params: dict, preprocessor
) -> None:
    pytest.importorskip("sklearn")
    from sklearn.model_selection import RandomizedSearchCV

    from development.train import build_search

    search = build_search("random_forest", preprocessor, params)
    assert isinstance(search, RandomizedSearchCV)
    assert search.n_iter == 40
    assert search.random_state == 42
    assert search.refit == "neg_log_loss"
    assert set(search.param_distributions) == {
        "classifier__n_estimators",
        "classifier__max_depth",
        "classifier__min_samples_leaf",
        "classifier__max_features",
    }


def test_search_fits_pipeline_and_returns_probability_predictions(
    params: dict, preprocessor
) -> None:
    pytest.importorskip("sklearn")
    from development.train import build_search

    X, y = _sample_frame()
    search = build_search("logistic_regression", preprocessor, params)
    search.fit(X, y)
    probabilities = search.best_estimator_.predict_proba(X.iloc[:7])

    assert probabilities.shape == (7, 2)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert "mean_test_roc_auc" in search.cv_results_
    assert "mean_test_neg_log_loss" in search.cv_results_


class FitRecordingTransformer:
    """Minimal sklearn-compatible transformer used to observe fold-level fit sizes."""

    fit_lengths: list[int] = []

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "FitRecordingTransformer":
        type(self).fit_lengths.append(len(X))
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return X.to_numpy()

    def get_params(self, deep: bool = True) -> dict:
        return {}

    def set_params(self, **params: object) -> "FitRecordingTransformer":
        return self


def test_preprocessing_is_refitted_inside_each_cv_fold(params: dict) -> None:
    pytest.importorskip("sklearn")
    from development.train import build_search

    X, y = _sample_frame()
    FitRecordingTransformer.fit_lengths = []
    search = build_search(
        "logistic_regression", FitRecordingTransformer(), params
    )
    search.fit(X, y)

    # Five C values x five folds each use 80% of rows; the final best-estimator refit
    # sees all rows. No transformer fit during CV can observe the whole training set.
    assert FitRecordingTransformer.fit_lengths.count(120) == 25
    assert FitRecordingTransformer.fit_lengths[-1] == len(X)


def test_validation_alignment_rejects_reordered_labels() -> None:
    pytest.importorskip("sklearn")
    from development.train import _validate_inputs

    X, y = _sample_frame()
    with pytest.raises(ValueError, match="indices must be identical"):
        _validate_inputs(X.iloc[:100], y.iloc[:100], X.iloc[100:], y.iloc[100:].iloc[::-1])


def test_validation_alignment_rejects_protected_attributes() -> None:
    pytest.importorskip("sklearn")
    from development.train import _validate_inputs

    X, y = _sample_frame()
    X = X.rename(columns={"a": "SEX"})
    with pytest.raises(ValueError, match="Excluded model features"):
        _validate_inputs(X.iloc[:100], y.iloc[:100], X.iloc[100:], y.iloc[100:])


def test_xgboost_search_is_blocked_until_fold_safe_policy_is_approved(
    params: dict, preprocessor
) -> None:
    pytest.importorskip("sklearn")
    from development.train import TrainingConfigurationError, build_search

    with pytest.raises(TrainingConfigurationError, match="fold-local early-stopping"):
        build_search("xgboost", None, params)


class FakeActiveRun:
    def __init__(self, run_id: str) -> None:
        from types import SimpleNamespace

        self.info = SimpleNamespace(run_id=run_id)

    def __enter__(self) -> "FakeActiveRun":
        return self

    def __exit__(self, exc_type, exc, traceback) -> bool:
        return False


class FakeMlflowClient:
    def __init__(self) -> None:
        self._run_number = 0
        self.params: list[dict] = []
        self.tags: list[dict] = []
        self.metrics: list[dict] = []
        self.artifacts: list[str] = []

    def set_tracking_uri(self, uri: str) -> None:
        self.tracking_uri = uri

    def set_experiment(self, name: str) -> None:
        self.experiment_name = name

    def start_run(self, **kwargs) -> FakeActiveRun:
        self._run_number += 1
        return FakeActiveRun(f"fake-run-{self._run_number}")

    def log_param(self, key: str, value: str) -> None:
        self.params.append({key: value})

    def log_params(self, values: dict) -> None:
        self.params.append(values)

    def set_tag(self, key: str, value: str) -> None:
        self.tags.append({key: value})

    def set_tags(self, values: dict) -> None:
        self.tags.append(values)

    def log_metric(self, key: str, value: float) -> None:
        self.metrics.append({key: value})

    def log_metrics(self, values: dict) -> None:
        self.metrics.append(values)

    def log_dict(self, value: dict, artifact_file: str) -> None:
        return None

    def log_artifact(self, local_path: str) -> None:
        self.artifacts.append(local_path)


def test_training_workflow_writes_real_candidate_artifacts_and_raw_validation_rows(
    params: dict, preprocessor, tmp_path, monkeypatch
) -> None:
    pytest.importorskip("sklearn")
    from development.train import MODEL_ORDER, train_models

    X, y = _sample_frame()
    X_train, y_train = X.iloc[:100], y.iloc[:100]
    X_validation, y_validation = X.iloc[100:], y.iloc[100:]
    model_preprocessors = {
        name: preprocessor for name in MODEL_ORDER if name != "xgboost"
    }
    params["models"]["random_forest"]["iterations"] = 1

    captured: dict[str, object] = {}

    def capture_parquet(frame: pd.DataFrame, path, index: bool = False) -> None:
        captured["predictions"] = frame.copy()
        Path(path).write_bytes(b"parquet-writer-stub")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", capture_parquet)
    mlflow = FakeMlflowClient()
    summary = train_models(
        X_train,
        y_train,
        X_validation,
        y_validation,
        model_preprocessors,
        params,
        tmp_path / "models",
        tmp_path / "reports" / "model_cv_comparison.csv",
        tmp_path / "data" / "validation_predictions.parquet",
        dataset_sha256="source-dataset-sha256",
        training_split_sha256="train-split-sha256",
        validation_split_sha256="validation-split-sha256",
        test_split_sha256="test-split-sha256",
        source_commit="unit-test-commit",
        mlflow_module=mlflow,
    )

    assert set(summary.results) == {"logistic_regression", "random_forest"}
    assert "xgboost" in summary.blocked
    assert summary.comparison_path and summary.comparison_path.is_file()
    comparison = pd.read_csv(summary.comparison_path)
    assert set(comparison["model"]) == {"logistic_regression", "random_forest", "xgboost"}
    assert comparison.set_index("model").loc["xgboost", "status"] == "blocked"
    assert comparison.set_index("model").loc["logistic_regression", "status"] == "trained"
    assert summary.validation_predictions_path and summary.validation_predictions_path.is_file()
    logistic_artifact = tmp_path / "models" / "logistic_regression.joblib"
    forest_artifact = tmp_path / "models" / "random_forest.joblib"
    logistic_manifest_path = tmp_path / "models" / "logistic_regression.manifest.json"
    forest_manifest_path = tmp_path / "models" / "random_forest.manifest.json"
    assert logistic_manifest_path.is_file()
    assert forest_manifest_path.is_file()

    import json

    import joblib

    manifest = json.loads(logistic_manifest_path.read_text(encoding="utf-8"))
    assert manifest["dataset_sha256"] == "source-dataset-sha256"
    assert manifest["training_split_sha256"] == "train-split-sha256"
    assert manifest["validation_split_sha256"] == "validation-split-sha256"
    assert manifest["test_split_sha256"] == "test-split-sha256"
    assert manifest["source_git_commit"] == "unit-test-commit"
    assert manifest["test_split_accessed"] is False
    assert len(manifest["artifact_sha256"]) == 64
    loaded_pipeline = joblib.load(logistic_artifact)
    expected = summary.results["logistic_regression"].best_estimator.predict_proba(X_validation)
    actual = loaded_pipeline.predict_proba(X_validation)
    assert np.allclose(expected, actual)
    assert forest_artifact.is_file()

    predictions = captured["predictions"]
    assert isinstance(predictions, pd.DataFrame)
    assert predictions["model_name"].nunique() == 2
    assert predictions.groupby("model_name").size().eq(len(X_validation)).all()
    for _, group in predictions.groupby("model_name", sort=False):
        assert group["row_index"].tolist() == X_validation.index.tolist()
        assert group["y_true"].tolist() == y_validation.tolist()
        assert group["validation_position"].tolist() == list(range(len(X_validation)))
        assert group["probability_raw"].between(0.0, 1.0).all()

    assert mlflow.experiment_name == "creditguard-phase1-model-development"
    assert mlflow.tracking_uri == "file:./mlruns"
    assert any("training_split_sha256" in logged for logged in mlflow.params)
