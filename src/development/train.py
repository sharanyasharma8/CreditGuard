"""Group-aware model search, final fitting, tracking and validation export."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import logging
import platform
import subprocess
import time
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedGroupKFold,
)
from sklearn.pipeline import Pipeline

LOGGER = logging.getLogger(__name__)
EXPERIMENT_NAME = "creditguard-model-development"
DEFAULT_MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
MODEL_ORDER = ("logistic_regression", "random_forest", "xgboost")
EXCLUDED_FEATURES = frozenset({"ID", "SEX", "MARRIAGE"})
SCORING = {"neg_log_loss": "neg_log_loss", "roc_auc": "roc_auc"}


class TrainingConfigurationError(ValueError):
    """Raised when a safe and reproducible training run cannot be configured."""


@dataclass(frozen=True)
class CandidateTrainingResult:
    """Fitted candidate and its measured cross-validation results."""

    model_name: str
    best_estimator: BaseEstimator = field(repr=False)
    best_params: Mapping[str, Any]
    cv_metrics: Mapping[str, float]
    cv_folds: int
    training_time_seconds: float
    artifact_path: Path
    manifest_path: Path
    mlflow_run_id: str
    oob_score: float | None = None
    convergence_warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class TrainingSummary:
    """Paths and run identifiers produced by a complete candidate training run."""

    results: Mapping[str, CandidateTrainingResult]
    parent_run_id: str
    comparison_path: Path
    validation_predictions_path: Path
    tracking_uri: str
    experiment_name: str
    mlflow_run_ids: Mapping[str, str]


def _as_series(values: Any, index: pd.Index, name: str) -> pd.Series:
    if isinstance(values, pd.Series):
        result = values.copy()
    else:
        result = pd.Series(values, index=index, name=name)
    if not result.index.equals(index):
        raise ValueError(f"{name} must have the same ordered index as the feature frame.")
    if result.isna().any():
        raise ValueError(f"{name} must not contain missing values.")
    return result


def _group_class_counts(y: pd.Series, groups: pd.Series) -> pd.Series:
    unique_pairs = pd.DataFrame({"group": groups, "target": y}).drop_duplicates()
    return unique_pairs.groupby("target")["group"].nunique()


def build_group_cv(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    requested_folds: int,
    random_seed: int,
) -> tuple[StratifiedGroupKFold, list[tuple[np.ndarray, np.ndarray]]]:
    """Create the largest feasible stratified group split and verify every fold."""
    if requested_folds < 2:
        raise ValueError("Cross-validation requires at least two folds.")
    if not X.index.equals(y.index) or not X.index.equals(groups.index):
        raise ValueError("Features, labels and duplicate groups must have identical indices.")
    if groups.isna().any():
        raise ValueError("Duplicate group IDs must not contain missing values.")
    if set(pd.unique(y)) != {0, 1}:
        raise ValueError("Training labels must contain both binary classes.")
    counts = _group_class_counts(y, groups)
    if set(counts.index) != {0, 1}:
        raise ValueError("Both target classes must be represented by independent groups.")

    max_folds = min(requested_folds, int(counts.min()))
    for n_splits in range(max_folds, 1, -1):
        cv = StratifiedGroupKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=random_seed,
        )
        folds = list(cv.split(X, y, groups))
        valid = True
        for train_pos, valid_pos in folds:
            y_train = y.iloc[train_pos]
            y_valid = y.iloc[valid_pos]
            train_groups = set(groups.iloc[train_pos])
            valid_groups = set(groups.iloc[valid_pos])
            if train_groups.intersection(valid_groups):
                valid = False
                break
            if set(pd.unique(y_train)) != {0, 1}:
                valid = False
                break
            if set(pd.unique(y_valid)) != {0, 1}:
                valid = False
                break
        if valid:
            return cv, folds

    raise ValueError(
        "At least two valid group-aware folds with both target classes are required."
    )


def _new_xgboost_classifier(
    *,
    learning_rate: float,
    max_depth: int,
    n_estimators: int,
    subsample: float,
    colsample_bytree: float,
    min_child_weight: float,
    reg_lambda: float,
    scale_pos_weight: float,
    random_seed: int,
    n_jobs: int,
    early_stopping_rounds: int | None,
) -> BaseEstimator:
    try:
        from xgboost import XGBClassifier
    except ImportError as error:
        raise TrainingConfigurationError(
            "XGBoost is required. Install the serving and development requirements."
        ) from error

    options: dict[str, Any] = {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "tree_method": "hist",
        "learning_rate": learning_rate,
        "max_depth": max_depth,
        "n_estimators": n_estimators,
        "subsample": subsample,
        "colsample_bytree": colsample_bytree,
        "min_child_weight": min_child_weight,
        "reg_lambda": reg_lambda,
        "scale_pos_weight": scale_pos_weight,
        "random_state": random_seed,
        "n_jobs": n_jobs,
        "verbosity": 0,
    }
    if early_stopping_rounds is not None:
        options["early_stopping_rounds"] = early_stopping_rounds
    return XGBClassifier(**options)


class GroupAwareXGBClassifier(ClassifierMixin, BaseEstimator):
    """XGBoost estimator with a group-isolated early-stopping fold.

    During cross-validation, the preprocessor is fitted on the inner fit portion
    of the outer training fold only. The outer validation fold is never used for
    early stopping. Final fitting first estimates the tree count on an internal
    group-isolated holdout, then refits preprocessing and XGBoost on all training
    rows using that fixed tree count.
    """

    def __init__(
        self,
        preprocessor: BaseEstimator,
        learning_rate: float = 0.05,
        max_depth: int = 3,
        n_estimators: int = 400,
        subsample: float = 0.85,
        colsample_bytree: float = 0.85,
        min_child_weight: float = 1.0,
        reg_lambda: float = 1.0,
        scale_pos_weight: float = 1.0,
        early_stopping_rounds: int = 25,
        inner_cv_folds: int = 5,
        random_seed: int = 42,
        n_jobs: int = 1,
    ) -> None:
        self.preprocessor = preprocessor
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.n_estimators = n_estimators
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.min_child_weight = min_child_weight
        self.reg_lambda = reg_lambda
        self.scale_pos_weight = scale_pos_weight
        self.early_stopping_rounds = early_stopping_rounds
        self.inner_cv_folds = inner_cv_folds
        self.random_seed = random_seed
        self.n_jobs = n_jobs

    def _split_inner(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        groups: pd.Series,
    ) -> tuple[np.ndarray, np.ndarray]:
        _, folds = build_group_cv(
            X,
            y,
            groups,
            self.inner_cv_folds,
            self.random_seed,
        )
        train_pos, stop_pos = folds[0]
        if set(groups.iloc[train_pos]).intersection(groups.iloc[stop_pos]):
            raise RuntimeError("An early-stopping duplicate group crossed its inner split.")
        return train_pos, stop_pos

    def _make_model(
        self,
        n_estimators: int,
        early_stopping: bool,
    ) -> BaseEstimator:
        return _new_xgboost_classifier(
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            n_estimators=n_estimators,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            min_child_weight=self.min_child_weight,
            reg_lambda=self.reg_lambda,
            scale_pos_weight=self.scale_pos_weight,
            random_seed=self.random_seed,
            n_jobs=self.n_jobs,
            early_stopping_rounds=(
                self.early_stopping_rounds if early_stopping else None
            ),
        )

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        early_stopping_groups: pd.Series | np.ndarray | None = None,
    ) -> GroupAwareXGBClassifier:
        if early_stopping_groups is None:
            raise ValueError("XGBoost fitting requires duplicate group IDs.")
        y = _as_series(y, X.index, "y")
        groups = _as_series(early_stopping_groups, X.index, "early_stopping_groups")
        train_pos, stop_pos = self._split_inner(X, y, groups)

        X_fit = X.iloc[train_pos]
        y_fit = y.iloc[train_pos]
        X_stop = X.iloc[stop_pos]
        y_stop = y.iloc[stop_pos]

        self.preprocessor_ = clone(self.preprocessor)
        X_fit_transformed = self.preprocessor_.fit_transform(X_fit, y_fit)
        X_stop_transformed = self.preprocessor_.transform(X_stop)

        self.model_ = self._make_model(self.n_estimators, early_stopping=True)
        self.model_.fit(
            X_fit_transformed,
            y_fit,
            eval_set=[(X_stop_transformed, y_stop)],
            verbose=False,
        )
        self.classes_ = np.asarray(self.model_.classes_)
        self.best_iteration_ = int(
            getattr(self.model_, "best_iteration", self.n_estimators - 1)
        )
        self.inner_train_indices_ = tuple(X_fit.index)
        self.inner_stop_indices_ = tuple(X_stop.index)
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def fit_final(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        groups: pd.Series,
    ) -> GroupAwareXGBClassifier:
        """Select tree count internally, then refit on the complete training split."""
        self.fit(X, y, early_stopping_groups=groups)
        final_trees = max(1, self.best_iteration_ + 1)

        self.preprocessor_ = clone(self.preprocessor)
        X_full = self.preprocessor_.fit_transform(X, y)
        self.model_ = self._make_model(final_trees, early_stopping=False)
        self.model_.fit(X_full, y, verbose=False)
        self.final_n_estimators_ = final_trees
        self.classes_ = np.asarray(self.model_.classes_)
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not hasattr(self, "model_"):
            raise RuntimeError("The XGBoost estimator has not been fitted.")
        X_transformed = self.preprocessor_.transform(X)
        return self.model_.predict_proba(X_transformed)


def create_estimator(
    model_name: str,
    model_config: Mapping[str, Any],
    random_seed: int,
    preprocessor: BaseEstimator | None = None,
) -> BaseEstimator:
    """Create an unfitted candidate estimator with reproducible fixed settings."""
    if model_name == "logistic_regression":
        return LogisticRegression(
            solver="lbfgs",
            max_iter=int(model_config.get("max_iter", 2000)),
            random_state=random_seed,
        )
    if model_name == "random_forest":
        return RandomForestClassifier(
            random_state=random_seed,
            oob_score=True,
            n_jobs=int(model_config.get("n_jobs", 1)),
        )
    if model_name == "xgboost":
        if preprocessor is None:
            raise ValueError("XGBoost requires its model-specific preprocessor.")
        if float(model_config.get("scale_pos_weight", 1.0)) != 1.0:
            raise TrainingConfigurationError("XGBoost scale_pos_weight must remain 1.0.")
        return GroupAwareXGBClassifier(
            preprocessor=clone(preprocessor),
            learning_rate=float(model_config.get("learning_rate", [0.05])[0]),
            max_depth=int(model_config.get("max_depth", [3])[0]),
            n_estimators=int(model_config.get("n_estimators", [400])[0]),
            subsample=float(model_config.get("subsample", [0.85])[0]),
            colsample_bytree=float(model_config.get("colsample_bytree", [0.85])[0]),
            min_child_weight=float(model_config.get("min_child_weight", [1])[0]),
            reg_lambda=float(model_config.get("reg_lambda", [1.0])[0]),
            scale_pos_weight=1.0,
            early_stopping_rounds=int(model_config.get("early_stopping_rounds", 25)),
            inner_cv_folds=int(model_config.get("inner_cv_folds", 5)),
            random_seed=random_seed,
            n_jobs=int(model_config.get("n_jobs", 1)),
        )
    raise ValueError(f"Unknown model name: {model_name}")


def build_pipeline(
    model_name: str,
    preprocessor: BaseEstimator,
    model_config: Mapping[str, Any],
    random_seed: int,
) -> BaseEstimator:
    """Build the preprocessing and estimator pipeline for a candidate."""
    if model_name == "xgboost":
        return create_estimator(model_name, model_config, random_seed, preprocessor)
    model = create_estimator(model_name, model_config, random_seed)
    return Pipeline(
        steps=[
            ("preprocessor", clone(preprocessor)),
            ("model", model),
        ]
    )


def build_search(
    model_name: str,
    preprocessor: BaseEstimator,
    params: Mapping[str, Any],
    cv: StratifiedGroupKFold | None = None,
) -> GridSearchCV | RandomizedSearchCV:
    """Build a training-only search using the supplied group-aware CV splitter."""
    models = params.get("models", {})
    if model_name not in models:
        raise TrainingConfigurationError(f"Missing models.{model_name} in params.yaml.")
    config = models[model_name]
    if config.get("scoring", "neg_log_loss") != "neg_log_loss":
        raise TrainingConfigurationError("The primary search metric must be neg_log_loss.")

    random_seed = int(params.get("reproducibility", {}).get("random_seed", 42))
    model = build_pipeline(model_name, preprocessor, config, random_seed)
    common = {
        "estimator": model,
        "scoring": SCORING,
        "refit": False,
        "cv": cv,
        "return_train_score": True,
        "error_score": "raise",
        "n_jobs": int(config.get("search_n_jobs", 1)),
    }

    if model_name == "logistic_regression":
        values = config.get("C")
        if not values:
            raise TrainingConfigurationError("models.logistic_regression.C is required.")
        return GridSearchCV(
            param_grid={"model__C": list(values)},
            **common,
        )

    if model_name == "random_forest":
        required = ("n_estimators", "max_depth", "min_samples_leaf", "max_features")
        missing = [name for name in required if not config.get(name)]
        if missing:
            raise TrainingConfigurationError(
                f"Missing Random Forest search values: {', '.join(missing)}."
            )
        distributions = {
            f"model__{name}": list(config[name]) for name in required
        }
        return RandomizedSearchCV(
            param_distributions=distributions,
            n_iter=int(config.get("iterations", 40)),
            random_state=random_seed,
            **common,
        )

    if model_name == "xgboost":
        required = (
            "learning_rate",
            "max_depth",
            "n_estimators",
            "subsample",
            "colsample_bytree",
            "min_child_weight",
            "reg_lambda",
        )
        missing = [name for name in required if not config.get(name)]
        if missing:
            raise TrainingConfigurationError(
                f"Missing XGBoost search values: {', '.join(missing)}."
            )
        if int(config.get("early_stopping_rounds", 0)) < 1:
            raise TrainingConfigurationError("XGBoost early_stopping_rounds must be positive.")
        if float(config.get("scale_pos_weight", 1.0)) != 1.0:
            raise TrainingConfigurationError("XGBoost scale_pos_weight must remain 1.0.")
        distributions = {name: list(config[name]) for name in required}
        return RandomizedSearchCV(
            param_distributions=distributions,
            n_iter=int(config.get("iterations", 40)),
            random_state=random_seed,
            **common,
        )

    raise ValueError(f"Unknown model name: {model_name}")


def _validate_inputs(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    groups_train: pd.Series,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
    row_keys_validation: pd.Series,
) -> None:
    for name, X, y in (
        ("training", X_train, y_train),
        ("validation", X_validation, y_validation),
    ):
        if not isinstance(X, pd.DataFrame) or not isinstance(y, pd.Series):
            raise TypeError(f"{name} features must be a DataFrame and labels a Series.")
        if X.empty or not X.columns.is_unique or not X.index.is_unique:
            raise ValueError(f"{name} features must be non-empty with unique columns and indices.")
        if not X.index.equals(y.index):
            raise ValueError(f"{name} features and labels must have identical ordered indices.")
        if y.isna().any() or set(pd.unique(y)) != {0, 1}:
            raise ValueError(f"{name} labels must contain both non-null classes 0 and 1.")
        forbidden = sorted(EXCLUDED_FEATURES.intersection(map(str, X.columns)))
        if forbidden:
            raise ValueError(f"Excluded model features found in {name} input: {forbidden}.")

    groups_train = _as_series(groups_train, X_train.index, "groups_train")
    row_keys_validation = _as_series(
        row_keys_validation,
        X_validation.index,
        "row_keys_validation",
    )
    if not row_keys_validation.map(
        lambda value: isinstance(value, str) and bool(value.strip())
    ).all():
        raise ValueError("Validation row keys must be non-empty strings.")
    if not row_keys_validation.is_unique:
        raise ValueError("Validation row keys must be unique.")
    if not X_train.columns.tolist() == X_validation.columns.tolist():
        raise ValueError("Training and validation feature names/order must match exactly.")
    if not X_train.index.intersection(X_validation.index).empty:
        raise ValueError("Training and validation rows must not overlap.")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _hash_training_input(X: pd.DataFrame, y: pd.Series) -> str:
    digest = hashlib.sha256()
    digest.update(json.dumps([str(name) for name in X.columns]).encode("utf-8"))
    digest.update(pd.util.hash_pandas_object(X, index=True).to_numpy().tobytes())
    digest.update(pd.util.hash_pandas_object(y, index=True).to_numpy().tobytes())
    return digest.hexdigest()


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


def _dependency_versions() -> dict[str, str | None]:
    names = ("numpy", "pandas", "scikit-learn", "xgboost", "mlflow", "joblib", "pyarrow")
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _best_search_result(
    search: GridSearchCV | RandomizedSearchCV,
) -> tuple[int, dict[str, Any]]:
    scores = np.asarray(search.cv_results_["mean_test_neg_log_loss"], dtype=float)
    if not np.isfinite(scores).any():
        raise RuntimeError("All candidate searches returned an invalid log-loss score.")
    best_index = int(np.nanargmax(scores))
    return best_index, dict(search.cv_results_["params"][best_index])


def _cv_metrics(
    search: GridSearchCV | RandomizedSearchCV,
    best_index: int,
    n_folds: int,
) -> dict[str, float]:
    values = search.cv_results_
    metrics = {
        "cv_log_loss_mean": -float(values["mean_test_neg_log_loss"][best_index]),
        "cv_log_loss_std": float(values["std_test_neg_log_loss"][best_index]),
        "cv_roc_auc_mean": float(values["mean_test_roc_auc"][best_index]),
        "cv_roc_auc_std": float(values["std_test_roc_auc"][best_index]),
        "cv_train_log_loss_mean": -float(values["mean_train_neg_log_loss"][best_index]),
        "cv_train_log_loss_std": float(values["std_train_neg_log_loss"][best_index]),
        "cv_train_roc_auc_mean": float(values["mean_train_roc_auc"][best_index]),
        "cv_train_roc_auc_std": float(values["std_train_roc_auc"][best_index]),
    }
    for fold in range(n_folds):
        metrics[f"fold_{fold + 1}_validation_log_loss"] = -float(
            values[f"split{fold}_test_neg_log_loss"][best_index]
        )
        metrics[f"fold_{fold + 1}_validation_roc_auc"] = float(
            values[f"split{fold}_test_roc_auc"][best_index]
        )
        metrics[f"fold_{fold + 1}_train_log_loss"] = -float(
            values[f"split{fold}_train_neg_log_loss"][best_index]
        )
        metrics[f"fold_{fold + 1}_train_roc_auc"] = float(
            values[f"split{fold}_train_roc_auc"][best_index]
        )
    return metrics


def _mlflow_module(module: Any | None) -> Any:
    if module is not None:
        return module
    try:
        import mlflow
    except ImportError as error:
        raise RuntimeError("MLflow is required. Install the development requirements.") from error
    return mlflow


def _active_run_id(run: Any) -> str:
    info = getattr(run, "info", None)
    run_id = getattr(info, "run_id", None) or getattr(run, "run_id", None)
    if not run_id:
        raise RuntimeError("The tracking service did not return a run ID.")
    return str(run_id)


def _log_tracking_metadata(mlflow: Any, metadata: Mapping[str, Any]) -> None:
    params = {
        str(key): str(value)[:500]
        for key, value in metadata.items()
        if value is not None and key not in {"source_commit", "dataset_sha256"}
    }
    tags = {
        str(key): str(value)[:500]
        for key, value in metadata.items()
        if value is not None and key in {"source_commit", "dataset_sha256"}
    }
    if params:
        mlflow.log_params(params)
    if tags:
        mlflow.set_tags(tags)


def _source_commit(value: str | None) -> str | None:
    if value:
        return value
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def _fit_final_estimator(
    model_name: str,
    preprocessor: BaseEstimator,
    config: Mapping[str, Any],
    best_params: Mapping[str, Any],
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    random_seed: int,
) -> BaseEstimator:
    if model_name == "xgboost":
        estimator = GroupAwareXGBClassifier(
            preprocessor=clone(preprocessor),
            learning_rate=float(best_params["learning_rate"]),
            max_depth=int(best_params["max_depth"]),
            n_estimators=int(best_params["n_estimators"]),
            subsample=float(best_params["subsample"]),
            colsample_bytree=float(best_params["colsample_bytree"]),
            min_child_weight=float(best_params["min_child_weight"]),
            reg_lambda=float(best_params["reg_lambda"]),
            scale_pos_weight=1.0,
            early_stopping_rounds=int(config["early_stopping_rounds"]),
            inner_cv_folds=int(config.get("inner_cv_folds", 5)),
            random_seed=random_seed,
            n_jobs=int(config.get("n_jobs", 1)),
        )
        return estimator.fit_final(X, y, groups)

    model = create_estimator(model_name, config, random_seed)
    pipeline = Pipeline(
        steps=[
            ("preprocessor", clone(preprocessor)),
            ("model", model),
        ]
    )
    pipeline.set_params(**best_params)
    return pipeline.fit(X, y)


def _get_fitted_model(estimator: BaseEstimator, model_name: str) -> BaseEstimator:
    if model_name == "xgboost":
        return estimator.model_
    return estimator.named_steps["model"]


def _get_preprocessor(estimator: BaseEstimator, model_name: str) -> BaseEstimator:
    if model_name == "xgboost":
        return estimator.preprocessor_
    return estimator.named_steps["preprocessor"]


def _portable_inference_estimator(
    estimator: BaseEstimator,
    model_name: str,
    feature_names: list[str],
) -> BaseEstimator:
    """Export fitted inference components without the development-only XGBoost class.

    The XGBoost search/refit wrapper is needed only during training. Its fitted
    preprocessor and classifier are standard scikit-learn/XGBoost objects, so
    placing those exact fitted components in a Pipeline preserves predictions
    while removing the custom class from the serialized object graph.
    """
    if model_name != "xgboost":
        return estimator
    if not isinstance(estimator, GroupAwareXGBClassifier):
        raise TypeError("XGBoost export requires a fitted GroupAwareXGBClassifier.")
    if not hasattr(estimator, "preprocessor_") or not hasattr(estimator, "model_"):
        raise ValueError("XGBoost export requires fitted preprocessing and model components.")
    if not callable(getattr(estimator.model_, "predict_proba", None)):
        raise TypeError("The fitted XGBoost estimator must expose predict_proba.")

    ordered_names = [str(name) for name in feature_names]
    if not ordered_names or len(set(ordered_names)) != len(ordered_names):
        raise ValueError("Portable artifact feature names must be non-empty and unique.")
    fitted_names = getattr(estimator, "feature_names_in_", None)
    if fitted_names is None or [str(name) for name in fitted_names] != ordered_names:
        raise ValueError("Fitted XGBoost feature order differs from the export schema.")
    preprocessor_names = getattr(estimator.preprocessor_, "feature_names_in_", None)
    if preprocessor_names is not None:
        if [str(name) for name in preprocessor_names] != ordered_names:
            raise ValueError(
                "Fitted XGBoost preprocessor feature order differs from the export schema."
            )

    portable = Pipeline(
        steps=[
            ("preprocessor", estimator.preprocessor_),
            ("model", estimator.model_),
        ]
    )
    # Pipeline is created from already-fitted components; preserve the raw
    # input schema explicitly because Pipeline.fit is intentionally not called.
    portable.n_features_in_ = len(ordered_names)
    portable.feature_names_in_ = np.asarray(ordered_names, dtype=object)
    return portable


def train_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    groups_train: pd.Series,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
    row_keys_validation: pd.Series,
    preprocessors: Mapping[str, BaseEstimator],
    params: Mapping[str, Any],
    artifact_dir: Path,
    comparison_path: Path,
    predictions_path: Path,
    *,
    dataset_sha256: str,
    training_split_sha256: str,
    validation_split_sha256: str,
    source_commit: str | None = None,
    model_version: str | None = None,
    mlflow_tracking_uri: str | None = None,
    mlflow_module: Any | None = None,
) -> TrainingSummary:
    """Tune on training rows, refit on all training rows and export validation scores."""
    _validate_inputs(
        X_train,
        y_train,
        groups_train,
        X_validation,
        y_validation,
        row_keys_validation,
    )
    if not dataset_sha256 or not training_split_sha256 or not validation_split_sha256:
        raise ValueError("Dataset, training and validation split hashes are required.")

    missing = [name for name in MODEL_ORDER if name not in preprocessors]
    if missing:
        raise ValueError(f"Missing preprocessors for: {', '.join(missing)}.")

    seed = int(params.get("reproducibility", {}).get("random_seed", 42))
    model_configs = params.get("models", {})
    cv_splitters: dict[str, StratifiedGroupKFold] = {}
    cv_folds: dict[str, int] = {}
    for name in MODEL_ORDER:
        config = model_configs.get(name, {})
        requested = int(config.get("cv_folds", 5))
        cv, folds = build_group_cv(X_train, y_train, groups_train, requested, seed)
        cv_splitters[name] = cv
        cv_folds[name] = len(folds)

    mlflow = _mlflow_module(mlflow_module)
    tracking_uri = mlflow_tracking_uri or DEFAULT_MLFLOW_TRACKING_URI
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)

    artifact_dir = Path(artifact_dir)
    comparison_path = Path(comparison_path)
    predictions_path = Path(predictions_path)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    comparison_path.parent.mkdir(parents=True, exist_ok=True)
    predictions_path.parent.mkdir(parents=True, exist_ok=True)

    train_hash = _hash_training_input(X_train, y_train)
    version = model_version or str(params.get("project", {}).get("version", "0.1.0"))
    commit = _source_commit(source_commit)
    common_manifest = {
        "model_version": version,
        "training_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_sha256": dataset_sha256,
        "training_split_sha256": training_split_sha256,
        "validation_split_sha256": validation_split_sha256,
        "training_input_sha256": train_hash,
        "feature_names_and_order": [str(name) for name in X_train.columns],
        "excluded_columns": sorted(EXCLUDED_FEATURES),
        "sensitive_attributes_excluded": ["SEX", "MARRIAGE"],
        "random_seed": seed,
        "python_version": platform.python_version(),
        "dependency_versions": _dependency_versions(),
        "source_git_commit": commit,
        "test_data_accessed": False,
        "validation_used_for_search": False,
    }

    results: dict[str, CandidateTrainingResult] = {}
    predictions: list[pd.DataFrame] = []
    comparison_rows: list[dict[str, Any]] = []
    run_ids: dict[str, str] = {}

    with mlflow.start_run(run_name="candidate-model-searches") as parent_run:
        parent_run_id = _active_run_id(parent_run)

        for name in MODEL_ORDER:
            config = model_configs[name]
            preprocessor = preprocessors[name]
            search = build_search(name, preprocessor, params, cv_splitters[name])
            started = time.perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                if name == "xgboost":
                    search.fit(
                        X_train,
                        y_train,
                        groups=groups_train,
                        early_stopping_groups=groups_train,
                    )
                else:
                    search.fit(X_train, y_train, groups=groups_train)
            search_warnings = [
                str(item.message)
                for item in caught
                if issubclass(item.category, ConvergenceWarning)
            ]

            best_index, best_params = _best_search_result(search)
            metrics = _cv_metrics(search, best_index, cv_folds[name])
            generalization_gap = None
            if name == "random_forest":
                generalization_gap = {
                    "cv_log_loss_validation_minus_train": (
                        metrics["cv_log_loss_mean"] - metrics["cv_train_log_loss_mean"]
                    ),
                    "cv_roc_auc_train_minus_validation": (
                        metrics["cv_train_roc_auc_mean"] - metrics["cv_roc_auc_mean"]
                    ),
                    "interpretation": "diagnostic_only",
                    "hyperparameters_changed_to_reduce_gap": False,
                }
            with warnings.catch_warnings(record=True) as refit_warnings:
                warnings.simplefilter("always", ConvergenceWarning)
                estimator = _fit_final_estimator(
                    name,
                    preprocessor,
                    config,
                    best_params,
                    X_train,
                    y_train,
                    groups_train,
                    seed,
                )
            refit_warnings_text = [
                str(item.message)
                for item in refit_warnings
                if issubclass(item.category, ConvergenceWarning)
            ]
            warning_text = tuple(search_warnings + refit_warnings_text)
            elapsed = time.perf_counter() - started

            fitted_model = _get_fitted_model(estimator, name)
            oob_score = (
                float(fitted_model.oob_score_)
                if name == "random_forest" and hasattr(fitted_model, "oob_score_")
                else None
            )
            artifact_path = artifact_dir / f"{name}.joblib"
            manifest_path = artifact_dir / f"{name}.manifest.json"
            artifact_estimator = _portable_inference_estimator(
                estimator,
                name,
                [str(column) for column in X_train.columns],
            )
            joblib.dump(artifact_estimator, artifact_path)
            artifact_hash = _sha256_file(artifact_path)

            with mlflow.start_run(run_name=f"{name}-search", nested=True) as child_run:
                run_id = _active_run_id(child_run)
                run_ids[name] = run_id
                manifest = {
                    **common_manifest,
                    "model_name": name,
                    "algorithm": fitted_model.__class__.__name__,
                    "cross_validation_folds": cv_folds[name],
                    "search_configuration": _json_safe(config),
                    "best_hyperparameters": _json_safe(best_params),
                    "cross_validation_metrics": metrics,
                    "oob_score": oob_score,
                    "convergence_warnings": list(warning_text),
                    "training_time_seconds": elapsed,
                    "artifact_filename": artifact_path.name,
                    "artifact_sha256": artifact_hash,
                    "artifact_format": (
                        f"{artifact_estimator.__class__.__module__}."
                        f"{artifact_estimator.__class__.__qualname__}"
                    ),
                    "artifact_steps": (
                        [step_name for step_name, _ in artifact_estimator.steps]
                        if isinstance(artifact_estimator, Pipeline)
                        else []
                    ),
                    "generalization_gap": generalization_gap,
                    "mlflow_experiment": EXPERIMENT_NAME,
                    "mlflow_run_id": run_id,
                }
                manifest_path.write_text(
                    json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )

                mlflow.log_params({
                    "model_name": name,
                    "random_seed": seed,
                    "cross_validation_folds": cv_folds[name],
                    "training_split_sha256": training_split_sha256,
                    "validation_split_sha256": validation_split_sha256,
                    **{f"best_{key}": str(value) for key, value in best_params.items()},
                })
                _log_tracking_metadata(mlflow, {
                    "model_name": name,
                    "random_seed": seed,
                    "training_split_sha256": training_split_sha256,
                    "validation_split_sha256": validation_split_sha256,
                    "cross_validation_folds": cv_folds[name],
                    "source_commit": commit,
                    "dataset_sha256": dataset_sha256,
                })
                mlflow.set_tags({
                    "dataset_sha256": dataset_sha256,
                    "source_commit": commit or "unavailable",
                    "artifact_sha256": artifact_hash,
                })
                mlflow.log_metrics(metrics)
                mlflow.log_metric("training_time_seconds", elapsed)
                mlflow.log_metric("convergence_warning_count", float(len(warning_text)))
                if oob_score is not None:
                    mlflow.log_metric("oob_score", oob_score)
                if warning_text:
                    mlflow.log_dict(
                        {"warnings": list(warning_text)},
                        f"{name}_warnings.json",
                    )
                mlflow.log_dict(
                    _json_safe(config),
                    f"{name}_search_configuration.json",
                )
                mlflow.log_artifact(str(artifact_path))
                mlflow.log_artifact(str(manifest_path))

            results[name] = CandidateTrainingResult(
                model_name=name,
                best_estimator=estimator,
                best_params=_json_safe(best_params),
                cv_metrics=metrics,
                cv_folds=cv_folds[name],
                training_time_seconds=elapsed,
                artifact_path=artifact_path,
                manifest_path=manifest_path,
                mlflow_run_id=run_id,
                oob_score=oob_score,
                convergence_warnings=warning_text,
            )

            comparison_rows.append({
                "model_name": name,
                "status": "trained",
                "cv_folds": cv_folds[name],
                "cv_log_loss_mean": metrics["cv_log_loss_mean"],
                "cv_log_loss_std": metrics["cv_log_loss_std"],
                "cv_roc_auc_mean": metrics["cv_roc_auc_mean"],
                "cv_roc_auc_std": metrics["cv_roc_auc_std"],
                "cv_train_log_loss_mean": metrics["cv_train_log_loss_mean"],
                "cv_train_roc_auc_mean": metrics["cv_train_roc_auc_mean"],
                "cv_log_loss_generalization_gap": (
                    metrics["cv_log_loss_mean"] - metrics["cv_train_log_loss_mean"]
                ),
                "cv_roc_auc_generalization_gap": (
                    metrics["cv_train_roc_auc_mean"] - metrics["cv_roc_auc_mean"]
                ),
                "best_params": json.dumps(_json_safe(best_params), sort_keys=True),
                "training_time_seconds": elapsed,
                "oob_score": oob_score,
                "artifact_path": str(artifact_path),
                "manifest_path": str(manifest_path),
                "mlflow_run_id": run_id,
            })

            raw_probability = estimator.predict_proba(X_validation)[:, 1]
            predictions.append(pd.DataFrame({
                "model_name": name,
                "row_key": row_keys_validation.to_numpy(copy=True),
                "target_label": y_validation.to_numpy(),
                "validation_position": np.arange(len(X_validation), dtype=np.int64),
                "raw_probability": raw_probability,
                "dataset_sha256": dataset_sha256,
                "training_split_sha256": training_split_sha256,
                "validation_split_sha256": validation_split_sha256,
            }))

        comparison = pd.DataFrame(comparison_rows)
        validation_predictions = pd.concat(predictions, ignore_index=True)
        _validate_validation_export(
            validation_predictions,
            X_validation,
            y_validation,
            row_keys_validation,
        )

        comparison.to_csv(comparison_path, index=False)
        validation_predictions.to_parquet(predictions_path, index=False)
        mlflow.log_artifact(str(comparison_path))
        mlflow.log_artifact(str(predictions_path))

    return TrainingSummary(
        results=results,
        parent_run_id=parent_run_id,
        comparison_path=comparison_path,
        validation_predictions_path=predictions_path,
        tracking_uri=tracking_uri,
        experiment_name=EXPERIMENT_NAME,
        mlflow_run_ids=run_ids,
    )


def _validate_validation_export(
    predictions: pd.DataFrame,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
    row_keys_validation: pd.Series,
) -> None:
    required = {
        "model_name",
        "row_key",
        "target_label",
        "validation_position",
        "raw_probability",
        "dataset_sha256",
        "training_split_sha256",
        "validation_split_sha256",
    }
    if not required.issubset(predictions.columns):
        raise RuntimeError("Validation prediction output is missing required columns.")
    expected_models = set(MODEL_ORDER)
    if set(predictions["model_name"]) != expected_models:
        raise RuntimeError("Validation predictions must contain all three candidate models.")
    expected_keys = row_keys_validation.tolist()
    expected_labels = y_validation.tolist()
    for name, frame in predictions.groupby("model_name", sort=False):
        if frame["row_key"].tolist() != expected_keys:
            raise RuntimeError(f"{name} validation row order does not match the shared split.")
        if frame["target_label"].tolist() != expected_labels:
            raise RuntimeError(f"{name} validation labels do not match the shared split.")
        if frame["validation_position"].tolist() != list(range(len(X_validation))):
            raise RuntimeError(f"{name} validation positions are not consecutive.")
        probabilities = frame["raw_probability"]
        if probabilities.isna().any() or not probabilities.between(0.0, 1.0).all():
            raise RuntimeError(f"{name} returned invalid validation probabilities.")


def run_training_from_splits(
    splits: Any,
    params: Mapping[str, Any],
    project_root: Path,
    *,
    mlflow_tracking_uri: str | None = None,
    mlflow_module: Any | None = None,
) -> TrainingSummary:
    """Train from the prepared split interface without reading test observations."""
    groups = getattr(splits, "duplicate_group_ids_train", None)
    if groups is None:
        raise TrainingConfigurationError(
            "DataSplits must expose duplicate_group_ids_train aligned with X_train."
        )
    row_keys_validation = getattr(splits, "row_keys_validation", None)
    if row_keys_validation is None:
        raise TrainingConfigurationError(
            "DataSplits must expose row_keys_validation aligned with X_validation."
        )

    manifest_path = getattr(splits, "split_manifest_path", None)
    if manifest_path is None or not Path(manifest_path).is_file():
        raise TrainingConfigurationError("The data split manifest is required for training.")
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    dataset_hash = manifest.get("source_dataframe_sha256")
    hashes = getattr(splits, "hashes", {})
    train_hash = hashes.get("train")
    validation_hash = hashes.get("validation")
    if not dataset_hash or not train_hash or not validation_hash:
        raise TrainingConfigurationError(
            "The split interface must provide source, training and validation SHA256 hashes."
        )

    try:
        from development.features import build_preprocessor
    except ImportError as error:
        raise RuntimeError("The prepared feature-pipeline module is required.") from error

    preprocessors = {
        name: build_preprocessor(name)
        for name in MODEL_ORDER
    }
    root = Path(project_root)
    return train_models(
        X_train=splits.X_train,
        y_train=splits.y_train,
        groups_train=groups,
        X_validation=splits.X_validation,
        y_validation=splits.y_validation,
        row_keys_validation=row_keys_validation,
        preprocessors=preprocessors,
        params=params,
        artifact_dir=root / "models",
        comparison_path=root / "reports" / "tables" / "model_cv_comparison.csv",
        predictions_path=root / "data" / "processed" / "validation_predictions.parquet",
        dataset_sha256=str(dataset_hash),
        training_split_sha256=str(train_hash),
        validation_split_sha256=str(validation_hash),
        mlflow_tracking_uri=mlflow_tracking_uri,
        mlflow_module=mlflow_module,
    )


def load_params(path: Path) -> dict[str, Any]:
    """Load the repository YAML configuration."""
    try:
        import yaml
    except ImportError as error:
        raise RuntimeError("PyYAML is required to read params.yaml.") from error
    with Path(path).open("r", encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping in {path}.")
    return value
