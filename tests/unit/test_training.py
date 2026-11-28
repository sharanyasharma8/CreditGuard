"""Tests for group-aware model search, refitting and validation export."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.datasets import make_classification
from sklearn.model_selection import StratifiedGroupKFold


def _make_grouped_data(n_groups: int = 150):
    values, target = make_classification(
        n_samples=n_groups,
        n_features=6,
        n_informative=4,
        n_redundant=0,
        class_sep=1.0,
        random_state=42,
    )
    values = np.repeat(values, 2, axis=0)
    target = np.repeat(target, 2)
    groups = np.repeat(np.arange(n_groups), 2)
    index = pd.Index(np.arange(5000, 5000 + len(target)), name="source_row")
    X = pd.DataFrame(values, columns=list("abcdef"), index=index)
    y = pd.Series(target, index=index, name="target")
    group_ids = pd.Series(groups, index=index, name="duplicate_group_id")
    return X, y, group_ids


@pytest.fixture
def params() -> dict:
    return {
        "project": {"version": "0.1.0"},
        "reproducibility": {"random_seed": 42},
        "models": {
            "logistic_regression": {
                "scoring": "neg_log_loss",
                "cv_folds": 5,
                "C": [0.1, 1.0],
                "max_iter": 1000,
            },
            "random_forest": {
                "scoring": "neg_log_loss",
                "cv_folds": 5,
                "iterations": 2,
                "n_estimators": [20, 30],
                "max_depth": [3, 5],
                "min_samples_leaf": [1, 2],
                "max_features": ["sqrt"],
                "n_jobs": 1,
            },
            "xgboost": {
                "scoring": "neg_log_loss",
                "cv_folds": 5,
                "iterations": 2,
                "scale_pos_weight": 1.0,
                "early_stopping_rounds": 3,
                "inner_cv_folds": 5,
                "learning_rate": [0.05, 0.1],
                "max_depth": [2, 3],
                "n_estimators": [12, 18],
                "subsample": [0.8, 1.0],
                "colsample_bytree": [0.8, 1.0],
                "min_child_weight": [1, 3],
                "reg_lambda": [1.0, 3.0],
                "n_jobs": 1,
            },
        },
    }


@pytest.fixture
def preprocessor():
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer()),
            ("scaler", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        transformers=[("numeric", numeric, list("abcdef"))],
        remainder="drop",
    )


def test_group_cv_keeps_repeated_feature_vectors_together() -> None:
    from development.train import build_group_cv

    X, y, groups = _make_grouped_data()
    assert X.duplicated().any()

    cv, folds = build_group_cv(X, y, groups, requested_folds=5, random_seed=42)

    assert isinstance(cv, StratifiedGroupKFold)
    assert len(folds) == 5
    for train_pos, valid_pos in folds:
        train_groups = set(groups.iloc[train_pos])
        valid_groups = set(groups.iloc[valid_pos])
        assert train_groups.isdisjoint(valid_groups)
        assert set(y.iloc[train_pos]) == {0, 1}
        assert set(y.iloc[valid_pos]) == {0, 1}


def test_group_cv_reduces_fold_count_only_when_five_are_not_feasible() -> None:
    from development.train import build_group_cv

    X, y, groups = _make_grouped_data(n_groups=12)
    _, folds = build_group_cv(X, y, groups, requested_folds=5, random_seed=42)

    assert 2 <= len(folds) <= 5
    for train_pos, valid_pos in folds:
        assert set(groups.iloc[train_pos]).isdisjoint(set(groups.iloc[valid_pos]))


def test_group_cv_keeps_conflicting_target_feature_groups_together() -> None:
    from development.train import build_group_cv

    X, y, groups = _make_grouped_data()
    X.iloc[1] = X.iloc[0]
    groups.iloc[1] = groups.iloc[0]
    y.iloc[1] = 1 - y.iloc[1]

    assert X.iloc[0].equals(X.iloc[1])
    assert y.iloc[0] != y.iloc[1]

    _, folds = build_group_cv(X, y, groups, requested_folds=5, random_seed=42)
    for train_pos, valid_pos in folds:
        train_groups = set(groups.iloc[train_pos])
        valid_groups = set(groups.iloc[valid_pos])
        assert train_groups.isdisjoint(valid_groups)


def test_all_searches_use_stratified_group_folds(params: dict, preprocessor) -> None:
    from development.train import build_group_cv, build_search

    X, y, groups = _make_grouped_data()
    cv, folds = build_group_cv(X, y, groups, 5, 42)

    for name in ("logistic_regression", "random_forest", "xgboost"):
        search = build_search(name, preprocessor, params, cv)
        assert isinstance(search.cv, StratifiedGroupKFold)
        assert len(folds) == 5
        assert search.refit is False
        assert search.scoring["neg_log_loss"] == "neg_log_loss"
        assert search.scoring["roc_auc"] == "roc_auc"


class IndexRecordingTransformer(BaseEstimator, TransformerMixin):
    fit_indices: list[tuple[int, ...]] = []

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None):
        type(self).fit_indices.append(tuple(int(value) for value in X.index))
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return X.to_numpy(dtype=float)


def test_xgboost_portable_artifact_loads_in_clean_process_without_development_import(
    tmp_path: Path,
) -> None:
    pytest.importorskip("xgboost")
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    from development.train import GroupAwareXGBClassifier, _portable_inference_estimator

    feature_names = [
        "LIMIT_BAL", "EDUCATION", "AGE",
        "PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
        "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
        "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
    ]
    values, target = make_classification(
        n_samples=120,
        n_features=21,
        n_informative=10,
        n_redundant=0,
        random_state=42,
    )
    values = np.repeat(values, 2, axis=0)
    target = np.repeat(target, 2)
    groups = np.repeat(np.arange(120), 2)
    index = pd.Index(np.arange(9000, 9000 + len(target)), name="source_row")
    X = pd.DataFrame(values, columns=feature_names, index=index)
    y = pd.Series(target, index=index, name="target")
    group_ids = pd.Series(groups, index=index, name="duplicate_group_id")

    fitted = GroupAwareXGBClassifier(
        preprocessor=StandardScaler(),
        learning_rate=0.1,
        max_depth=2,
        n_estimators=12,
        early_stopping_rounds=2,
        inner_cv_folds=5,
        random_seed=42,
        n_jobs=1,
    ).fit_final(X, y, group_ids)
    portable = _portable_inference_estimator(fitted, "xgboost", feature_names)

    assert isinstance(portable, Pipeline)
    assert [name for name, _ in portable.steps] == ["preprocessor", "model"]
    assert list(portable.feature_names_in_) == feature_names
    assert callable(portable.predict_proba)

    artifact_path = tmp_path / "portable-xgboost.joblib"
    features_path = tmp_path / "validation-features.csv"
    expected_path = tmp_path / "expected-probabilities.npy"
    actual_path = tmp_path / "actual-probabilities.npy"
    sample = X.iloc[:16]
    joblib.dump(portable, artifact_path)
    sample.to_csv(features_path, index=False)
    np.save(expected_path, fitted.predict_proba(sample))

    clean_process = r'''
import importlib.abc
import json
import sys

class BlockDevelopmentImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if (fullname == "development" or fullname.startswith("development.")
                or fullname == "src.development" or fullname.startswith("src.development.")):
            raise AssertionError("portable inference tried to import the development package")
        return None

sys.meta_path.insert(0, BlockDevelopmentImports())

import joblib
import numpy as np
import pandas as pd

artifact_path, features_path, feature_names_json, output_path = sys.argv[1:]
model = joblib.load(artifact_path)
assert type(model).__module__ == "sklearn.pipeline"
assert model.__class__.__name__ == "Pipeline"
assert [name for name, _ in model.steps] == ["preprocessor", "model"]
assert callable(getattr(model, "predict_proba", None))
expected_names = json.loads(feature_names_json)
assert list(model.feature_names_in_) == expected_names
assert model.n_features_in_ == len(expected_names) == 21
assert np.array_equal(np.asarray(model.classes_), np.asarray([0, 1]))
features = pd.read_csv(features_path)
assert features.columns.tolist() == expected_names
probabilities = model.predict_proba(features)
assert probabilities.shape == (len(features), 2)
assert not any(
    name == "development" or name.startswith("development.")
    or name == "src.development" or name.startswith("src.development.")
    for name in sys.modules
)
np.save(output_path, probabilities)
'''
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            clean_process,
            str(artifact_path),
            str(features_path),
            json.dumps(feature_names),
            str(actual_path),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )
    np.testing.assert_allclose(
        np.load(actual_path),
        np.load(expected_path),
        rtol=1e-7,
        atol=1e-8,
    )


def test_xgboost_early_stopping_is_group_isolated_and_final_refit_uses_all_training_rows():
    pytest.importorskip("xgboost")
    from development.train import GroupAwareXGBClassifier, build_group_cv

    X, y, groups = _make_grouped_data()
    _, folds = build_group_cv(X, y, groups, 5, 42)
    expected_fit, expected_stop = folds[0]
    fit_indices = set(X.iloc[expected_fit].index)
    stop_indices = set(X.iloc[expected_stop].index)
    fit_groups = set(groups.iloc[expected_fit])
    stop_groups = set(groups.iloc[expected_stop])

    assert fit_groups.isdisjoint(stop_groups)

    IndexRecordingTransformer.fit_indices = []
    model = GroupAwareXGBClassifier(
        preprocessor=IndexRecordingTransformer(),
        n_estimators=12,
        early_stopping_rounds=2,
        inner_cv_folds=5,
        random_seed=42,
        n_jobs=1,
    )
    model.fit(X, y, early_stopping_groups=groups)

    assert set(IndexRecordingTransformer.fit_indices[0]) == fit_indices
    assert set(IndexRecordingTransformer.fit_indices[0]).isdisjoint(stop_indices)
    assert set(model.inner_train_indices_).isdisjoint(model.inner_stop_indices_)

    model.fit_final(X, y, groups)
    assert IndexRecordingTransformer.fit_indices[-1] == tuple(X.index)
    assert model.final_n_estimators_ >= 1
    probabilities = model.predict_proba(X.iloc[:10])
    assert probabilities.shape == (10, 2)


class FakeActiveRun:
    def __init__(self, run_id: str) -> None:
        from types import SimpleNamespace

        self.info = SimpleNamespace(run_id=run_id)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False


class FakeMlflow:
    def __init__(self) -> None:
        self.run_number = 0
        self.params = []
        self.tags = []
        self.metrics = []
        self.artifacts = []
        self.logged_dicts = []

    def set_tracking_uri(self, uri: str) -> None:
        self.tracking_uri = uri

    def set_experiment(self, name: str) -> None:
        self.experiment_name = name

    def start_run(self, **kwargs):
        self.run_number += 1
        return FakeActiveRun(f"fake-run-{self.run_number}")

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
        self.logged_dicts.append(artifact_file)

    def log_artifact(self, local_path: str) -> None:
        self.artifacts.append(local_path)


def test_experiment_metadata_separates_parameters_and_provenance_tags() -> None:
    from development.train import _log_tracking_metadata

    mlflow = FakeMlflow()
    _log_tracking_metadata(
        mlflow,
        {
            "model_name": "logistic_regression",
            "random_seed": 42,
            "source_commit": "abc123",
            "dataset_sha256": "deadbeef",
            "training_split_sha256": "feedface",
        },
    )

    assert mlflow.params == [{
        "model_name": "logistic_regression",
        "random_seed": "42",
        "training_split_sha256": "feedface",
    }]
    assert mlflow.tags == [{
        "source_commit": "abc123",
        "dataset_sha256": "deadbeef",
    }]


def test_three_candidates_write_fitted_models_and_aligned_validation_predictions(
    params: dict,
    preprocessor,
    tmp_path: Path,
    monkeypatch,
) -> None:
    pytest.importorskip("xgboost")
    from sklearn.pipeline import Pipeline

    from development.train import MODEL_ORDER, _sha256_file, train_models

    X, y, groups = _make_grouped_data()
    X_train, y_train, groups_train = X.iloc[:200], y.iloc[:200], groups.iloc[:200]
    X_validation, y_validation = X.iloc[200:], y.iloc[200:]
    row_keys_validation = pd.Series(
        [f"uci-{int(value):05d}" for value in X_validation.index],
        index=X_validation.index,
        name="row_key",
    )
    preprocessors = {name: preprocessor for name in MODEL_ORDER}
    captured = {}

    def write_parquet(frame: pd.DataFrame, path, index: bool = False) -> None:
        captured["predictions"] = frame.copy()
        Path(path).write_bytes(b"parquet-test-placeholder")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", write_parquet)
    mlflow = FakeMlflow()

    result = train_models(
        X_train=X_train,
        y_train=y_train,
        groups_train=groups_train,
        X_validation=X_validation,
        y_validation=y_validation,
        row_keys_validation=row_keys_validation,
        preprocessors=preprocessors,
        params=params,
        artifact_dir=tmp_path / "models",
        comparison_path=tmp_path / "reports" / "tables" / "model_cv_comparison.csv",
        predictions_path=tmp_path / "data" / "validation_predictions.parquet",
        dataset_sha256="dataset-hash",
        training_split_sha256="training-hash",
        validation_split_sha256="validation-hash",
        source_commit="test-revision",
        mlflow_module=mlflow,
    )

    assert set(result.results) == set(MODEL_ORDER)
    assert result.comparison_path.is_file()
    assert result.validation_predictions_path.is_file()
    assert set(result.mlflow_run_ids) == set(MODEL_ORDER)
    assert result.experiment_name == "creditguard-model-development"
    assert result.tracking_uri == "sqlite:///mlflow.db"

    comparison = pd.read_csv(result.comparison_path)
    assert set(comparison["model_name"]) == set(MODEL_ORDER)
    assert comparison["status"].eq("trained").all()
    assert comparison["cv_folds"].eq(5).all()
    assert comparison["cv_log_loss_mean"].notna().all()
    assert comparison["cv_log_loss_std"].notna().all()
    assert comparison["cv_roc_auc_mean"].notna().all()
    assert comparison["cv_roc_auc_std"].notna().all()

    predictions = captured["predictions"]
    assert set(predictions["model_name"]) == set(MODEL_ORDER)
    assert predictions.groupby("model_name").size().eq(len(X_validation)).all()
    for name, frame in predictions.groupby("model_name", sort=False):
        assert frame["row_key"].tolist() == row_keys_validation.tolist()
        assert frame["row_key"].tolist() != X_validation.index.tolist()
        assert frame["target_label"].tolist() == y_validation.tolist()
        assert frame["validation_position"].tolist() == list(range(len(X_validation)))
        assert frame["raw_probability"].between(0.0, 1.0).all()
        assert frame["dataset_sha256"].eq("dataset-hash").all()
        assert frame["training_split_sha256"].eq("training-hash").all()
        assert frame["validation_split_sha256"].eq("validation-hash").all()

    for name in MODEL_ORDER:
        fitted = result.results[name]
        assert fitted.artifact_path.is_file()
        assert fitted.manifest_path.is_file()
        manifest = json.loads(fitted.manifest_path.read_text(encoding="utf-8"))
        loaded = joblib.load(fitted.artifact_path)
        assert isinstance(loaded, Pipeline)
        assert type(loaded).__module__ == "sklearn.pipeline"
        assert [step_name for step_name, _ in loaded.steps] == [
            "preprocessor",
            "model",
        ]
        assert manifest["model_name"] == name
        assert manifest["model_version"] == "0.1.0"
        assert manifest["artifact_filename"] == fitted.artifact_path.name
        assert manifest["artifact_format"] == "sklearn.pipeline.Pipeline"
        assert manifest["artifact_steps"] == ["preprocessor", "model"]
        assert manifest["artifact_sha256"] == _sha256_file(fitted.artifact_path)
        assert manifest["feature_names_and_order"] == X_train.columns.tolist()
        assert list(loaded.feature_names_in_) == X_train.columns.tolist()
        assert np.array_equal(np.asarray(loaded.classes_), np.asarray([0, 1]))
        assert manifest["source_git_commit"] == "test-revision"
        assert manifest["test_data_accessed"] is False
        assert manifest["validation_used_for_search"] is False
        import importlib.metadata

        for distribution in ("numpy", "pandas", "scikit-learn", "joblib"):
            assert manifest["dependency_versions"][distribution] == (
                importlib.metadata.version(distribution)
            )
        if name == "xgboost":
            assert manifest["dependency_versions"]["xgboost"] == (
                importlib.metadata.version("xgboost")
            )
            assert type(loaded.named_steps["model"]).__module__.startswith("xgboost.")
            assert not type(loaded).__module__.startswith("development.")
        expected = fitted.best_estimator.predict_proba(X_validation)[:, 1]
        actual = loaded.predict_proba(X_validation)[:, 1]
        assert np.allclose(expected, actual)

    xgb_manifest = json.loads(
        result.results["xgboost"].manifest_path.read_text(encoding="utf-8")
    )
    assert xgb_manifest["best_hyperparameters"]["n_estimators"] in [12, 18]
    assert result.results["xgboost"].best_estimator.final_n_estimators_ >= 1
    assert mlflow.artifacts
    assert mlflow.experiment_name == result.experiment_name


def test_data_split_adapter_requires_training_duplicate_group_ids(tmp_path: Path) -> None:
    from development.train import TrainingConfigurationError, run_training_from_splits

    class OldSplitInterface:
        X_train = pd.DataFrame({"a": [0.0, 1.0]})
        y_train = pd.Series([0, 1])
        X_validation = pd.DataFrame({"a": [0.5, 0.6]})
        y_validation = pd.Series([0, 1])

    with pytest.raises(
        TrainingConfigurationError,
        match="duplicate_group_ids_train",
    ):
        run_training_from_splits(OldSplitInterface(), {}, tmp_path)


def test_split_adapter_passes_training_groups_without_reading_test_data(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from development import features, train

    X_train = pd.DataFrame({"value": [0.0, 1.0, 2.0, 3.0]}, index=[10, 11, 12, 13])
    y_train = pd.Series([0, 1, 0, 1], index=X_train.index, name="target")
    groups_train = pd.Series([100, 101, 102, 103], index=X_train.index)
    X_validation = pd.DataFrame({"value": [4.0, 5.0]}, index=[20, 21])
    y_validation = pd.Series([0, 1], index=X_validation.index, name="target")

    manifest_path = tmp_path / "split_manifest.json"
    manifest_path.write_text(
        json.dumps({"source_dataframe_sha256": "dataset-hash"}),
        encoding="utf-8",
    )

    class PreparedSplits:
        def __init__(self) -> None:
            self.hashes = {
                "train": "training-hash",
                "validation": "validation-hash",
            }
            self.split_manifest_path = manifest_path
            self.duplicate_group_ids_train = groups_train
            self.X_train = X_train
            self.y_train = y_train
            self.X_validation = X_validation
            self.y_validation = y_validation
            self.row_keys_validation = pd.Series(
                ["uci-00021", "uci-00022"],
                index=X_validation.index,
                name="row_key",
            )

        @property
        def X_test(self):
            raise AssertionError("The test features must not be read.")

        @property
        def y_test(self):
            raise AssertionError("The test labels must not be read.")

    captured = {}

    def build_preprocessor(model_name: str):
        return model_name

    def fake_train_models(**kwargs):
        captured.update(kwargs)
        return "training-called"

    monkeypatch.setattr(
        features,
        "build_preprocessor",
        build_preprocessor,
        raising=False,
    )
    monkeypatch.setattr(train, "train_models", fake_train_models)

    result = train.run_training_from_splits(
        PreparedSplits(),
        {"models": {}, "reproducibility": {"random_seed": 42}},
        tmp_path,
    )

    assert result == "training-called"
    assert captured["groups_train"].equals(groups_train)
    assert captured["groups_train"].index.equals(X_train.index)
    assert captured["row_keys_validation"].tolist() == ["uci-00021", "uci-00022"]
    assert captured["row_keys_validation"].index.equals(X_validation.index)
    assert captured["dataset_sha256"] == "dataset-hash"
    assert captured["training_split_sha256"] == "training-hash"
    assert captured["validation_split_sha256"] == "validation-hash"
