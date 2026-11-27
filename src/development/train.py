"""Leakage-aware candidate-model training and experiment tracking.

Account 3 deliberately accepts prepared feature frames and preprocessor objects from
Account 2. It does not load, clean, split, or otherwise duplicate Account 2's work.
"""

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
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

LOGGER = logging.getLogger(__name__)
EXPERIMENT_NAME = "creditguard-phase1-model-development"
DEFAULT_MLFLOW_TRACKING_URI = "file:./mlruns"
MODEL_ORDER = ("logistic_regression", "random_forest", "xgboost")
EXCLUDED_FEATURES = frozenset({"ID", "SEX", "MARRIAGE"})
SCORING = {"neg_log_loss": "neg_log_loss", "roc_auc": "roc_auc"}


class TrainingConfigurationError(ValueError):
    """Raised when project configuration is insufficient for a safe model search."""


@dataclass(frozen=True)
class CandidateTrainingResult:
    """Measured output for one successfully fitted candidate pipeline."""

    model_name: str
    best_estimator: Pipeline = field(repr=False)
    best_params: Mapping[str, Any]
    cv_metrics: Mapping[str, float]
    training_time_seconds: float
    artifact_path: Path
    manifest_path: Path
    mlflow_run_id: str
    oob_score: float | None = None
    convergence_warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class TrainingSummary:
    """Summary of successful candidates and deliberately blocked candidates."""

    results: Mapping[str, CandidateTrainingResult]
    blocked: Mapping[str, str]
    parent_run_id: str
    comparison_path: Path | None
    validation_predictions_path: Path | None


def create_estimator(
    model_name: str,
    model_config: Mapping[str, Any],
    random_seed: int,
) -> BaseEstimator:
    """Create an un-fitted classifier using only approved fixed settings."""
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
            n_jobs=model_config.get("n_jobs"),
        )

    if model_name == "xgboost":
        try:
            from xgboost import XGBClassifier
        except ImportError as error:
            raise TrainingConfigurationError(
                "XGBoost is listed as a project dependency but is not installed."
            ) from error
        scale_pos_weight = float(model_config.get("scale_pos_weight", 1.0))
        if scale_pos_weight != 1.0:
            raise TrainingConfigurationError(
                "CreditGuard fixes XGBoost scale_pos_weight at 1.0; do not rebalance classes."
            )
        return XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            scale_pos_weight=scale_pos_weight,
            random_state=random_seed,
            n_jobs=int(model_config.get("n_jobs", 1)),
            verbosity=0,
        )

    raise ValueError(f"Unknown model_name: {model_name}")


def build_pipeline(
    model_name: str,
    preprocessor: BaseEstimator,
    model_config: Mapping[str, Any],
    random_seed: int,
) -> Pipeline:
    """Attach a fresh clone of Account 2's preprocessor to a candidate estimator.

    Because the transformer is inside the pipeline passed to CV, each fold fits its
    own preprocessing state using only that fold's training partition.
    """
    if preprocessor is None:
        raise ValueError(f"A fitted-pipeline preprocessor is required for {model_name}.")
    return Pipeline(
        steps=[
            ("preprocessor", clone(preprocessor)),
            ("classifier", create_estimator(model_name, model_config, random_seed)),
        ]
    )


def build_search(
    model_name: str,
    preprocessor: BaseEstimator | None,
    params: Mapping[str, Any],
) -> GridSearchCV | RandomizedSearchCV:
    """Build the configured training-only cross-validation search.

    XGBoost search is intentionally gated until the owner specifies the missing
    hyperparameter distributions and a fold-local early-stopping policy. The PDF's
    shared validation-split instruction cannot be copied into every CV fold without
    contaminating the training-only search requested for this assignment.
    """
    models = params.get("models", {})
    if model_name not in models:
        raise TrainingConfigurationError(f"Missing models.{model_name} in params.yaml.")

    model_config = models[model_name]
    scoring_name = model_config.get("scoring", "neg_log_loss")
    if scoring_name != "neg_log_loss":
        raise TrainingConfigurationError(
            f"{model_name} must use neg_log_loss as its primary search metric."
        )

    if model_name == "xgboost":
        missing = [
            key
            for key in (
                "learning_rate",
                "max_depth",
                "n_estimators",
                "subsample",
                "colsample_bytree",
                "min_child_weight",
                "reg_lambda",
            )
            if not model_config.get(key)
        ]
        raise TrainingConfigurationError(
            "XGBoost search is blocked pending a project-owner decision. "
            "The PDF (page 9) names seven search dimensions but does not provide their "
            "candidate values. params.yaml does not provide those distributions, "
            "early_stopping_rounds, or a fold-local early-stopping holdout policy. "
            "Missing search dimensions: "
            f"{', '.join(missing) if missing else 'none'}; "
            "a shared validation set must not be passed to each CV fold."
        )

    if preprocessor is None:
        raise TrainingConfigurationError(f"Account 2 preprocessor is missing for {model_name}.")

    random_seed = int(params.get("reproducibility", {}).get("random_seed", 42))
    n_splits = int(model_config.get("cv_folds", 5))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_seed)
    pipeline = build_pipeline(model_name, preprocessor, model_config, random_seed)
    common = {
        "estimator": pipeline,
        "scoring": SCORING,
        "refit": "neg_log_loss",
        "cv": cv,
        "return_train_score": True,
        "error_score": "raise",
        "n_jobs": model_config.get("n_jobs"),
    }

    if model_name == "logistic_regression":
        values = model_config.get("C")
        if not values:
            raise TrainingConfigurationError("models.logistic_regression.C is required.")
        return GridSearchCV(param_grid={"classifier__C": list(values)}, **common)

    if model_name == "random_forest":
        required = ("n_estimators", "max_depth", "min_samples_leaf", "max_features")
        missing = [key for key in required if not model_config.get(key)]
        if missing:
            raise TrainingConfigurationError(
                f"Missing Random Forest search configuration: {', '.join(missing)}."
            )
        distributions = {
            f"classifier__{key}": list(model_config[key]) for key in required
        }
        iterations = int(model_config.get("iterations", 40))
        return RandomizedSearchCV(
            param_distributions=distributions,
            n_iter=iterations,
            random_state=random_seed,
            **common,
        )

    raise ValueError(f"Unknown model_name: {model_name}")


def _validate_inputs(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
) -> None:
    """Validate feature/label alignment and the protected-feature boundary."""
    for name, frame, target in (
        ("train", X_train, y_train),
        ("validation", X_validation, y_validation),
    ):
        if not isinstance(frame, pd.DataFrame) or not isinstance(target, pd.Series):
            raise TypeError(f"{name} features must be a DataFrame and labels a Series.")
        if not frame.columns.is_unique:
            raise ValueError(f"{name} feature column names must be unique.")
        if not frame.index.is_unique:
            raise ValueError(f"{name} row indices must be unique.")
        if not frame.index.equals(target.index):
            raise ValueError(f"{name} feature and target indices must be identical and ordered.")
        if frame.empty:
            raise ValueError(f"{name} features must not be empty.")
        forbidden = sorted(EXCLUDED_FEATURES.intersection(map(str, frame.columns)))
        if forbidden:
            raise ValueError(f"Excluded model features found in {name} input: {forbidden}.")
        if target.isna().any() or set(pd.unique(target)) != {0, 1}:
            raise ValueError(f"{name} target must contain both non-null binary labels 0 and 1.")

    overlap = X_train.index.intersection(X_validation.index)
    if not overlap.empty:
        raise ValueError("Training and validation row indices must not overlap.")
    if X_train.columns.tolist() != X_validation.columns.tolist():
        raise ValueError("Training and validation feature names/order must match exactly.")


def _hash_training_input(X: pd.DataFrame, y: pd.Series) -> str:
    """Hash the actual supplied training frame and labels without serialising PII."""
    digest = hashlib.sha256()
    digest.update(json.dumps([str(c) for c in X.columns]).encode("utf-8"))
    digest.update(pd.util.hash_pandas_object(X, index=True).to_numpy().tobytes())
    digest.update(pd.util.hash_pandas_object(y, index=True).to_numpy().tobytes())
    return digest.hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_safe(value: Any) -> Any:
    """Convert estimator/configuration values to JSON-compatible representations."""
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


def _estimator_configuration(estimator: BaseEstimator) -> dict[str, Any]:
    """Return JSON-safe shallow estimator parameters for the artifact manifest."""
    try:
        return _json_safe(estimator.get_params(deep=True))
    except (AttributeError, TypeError):
        return {"class": estimator.__class__.__name__}


def _dependency_versions() -> dict[str, str | None]:
    packages = ("numpy", "pandas", "scikit-learn", "xgboost", "mlflow", "joblib")
    versions: dict[str, str | None] = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def _cv_metrics(search: GridSearchCV | RandomizedSearchCV) -> dict[str, float]:
    """Extract best-row means, standard deviations and training diagnostics."""
    result = search.cv_results_
    index = int(search.best_index_)
    names = (
        "mean_test_neg_log_loss",
        "std_test_neg_log_loss",
        "mean_test_roc_auc",
        "std_test_roc_auc",
        "mean_train_neg_log_loss",
        "std_train_neg_log_loss",
        "mean_train_roc_auc",
        "std_train_roc_auc",
    )
    return {name: float(result[name][index]) for name in names if name in result}


def _log_tracking_metadata(mlflow: Any, metadata: Mapping[str, Any]) -> None:
    """Log scalar metadata as parameters and descriptive strings as tags."""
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


def _load_mlflow(mlflow_module: Any | None) -> Any:
    if mlflow_module is not None:
        return mlflow_module
    try:
        import mlflow
    except ImportError as error:
        raise RuntimeError(
            "MLflow is required for model training. Install requirements-dev.txt first."
        ) from error
    return mlflow


def _resolve_source_commit(provided_commit: str | None) -> str | None:
    """Use an explicit commit or resolve the checked-out Git revision."""
    if provided_commit:
        return provided_commit
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout.strip() or None


def train_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
    preprocessors: Mapping[str, BaseEstimator],
    params: Mapping[str, Any],
    artifact_dir: Path,
    comparison_path: Path,
    predictions_path: Path,
    *,
    dataset_sha256: str | None = None,
    training_split_sha256: str | None = None,
    validation_split_sha256: str | None = None,
    test_split_sha256: str | None = None,
    source_commit: str | None = None,
    model_version: str | None = None,
    mlflow_tracking_uri: str | None = None,
    mlflow_module: Any | None = None,
) -> TrainingSummary:
    """Train candidates using training rows only and export raw validation scores.

    No test data is accepted by this function. Validation features/labels are only
    used after search completion to create Account 4's uncalibrated probabilities.
    """
    _validate_inputs(X_train, y_train, X_validation, y_validation)
    minimum_class_count = int(y_train.value_counts().min())
    for model_name, model_config in params.get("models", {}).items():
        required_folds = int(model_config.get("cv_folds", 5))
        if minimum_class_count < required_folds:
            raise ValueError(
                f"Training class counts must each be at least {required_folds} for "
                f"{model_name} stratified CV; smallest class has {minimum_class_count}."
            )
    required_preprocessors = ("logistic_regression", "random_forest")
    missing_preprocessors = [
        name for name in required_preprocessors if name not in preprocessors
    ]
    if missing_preprocessors:
        raise ValueError(
            "Account 2 must supply one preprocessor per candidate; missing: "
            f"{', '.join(missing_preprocessors)}."
        )

    mlflow = _load_mlflow(mlflow_module)
    mlflow.set_tracking_uri(mlflow_tracking_uri or DEFAULT_MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    artifact_dir = Path(artifact_dir)
    comparison_path = Path(comparison_path)
    predictions_path = Path(predictions_path)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    comparison_path.parent.mkdir(parents=True, exist_ok=True)
    predictions_path.parent.mkdir(parents=True, exist_ok=True)

    random_seed = int(params.get("reproducibility", {}).get("random_seed", 42))
    train_input_hash = _hash_training_input(X_train, y_train)
    resolved_version = model_version or str(params.get("project", {}).get("version", "0.1.0"))
    resolved_commit = _resolve_source_commit(source_commit)
    manifest_common = {
        "model_version": resolved_version,
        "training_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source_dataset": params.get("data", {}).get("source_name"),
        "dataset_sha256": dataset_sha256,
        "training_input_sha256": train_input_hash,
        "training_split_sha256": training_split_sha256,
        "validation_split_sha256": validation_split_sha256,
        "test_split_sha256": test_split_sha256,
        "feature_names_and_order": [str(column) for column in X_train.columns],
        "excluded_columns": sorted(EXCLUDED_FEATURES),
        "sensitive_attributes_excluded": ["SEX", "MARRIAGE"],
        "random_seed": random_seed,
        "python_version": platform.python_version(),
        "dependency_versions": _dependency_versions(),
        "source_git_commit": resolved_commit,
        "test_split_accessed": False,
    }

    results: dict[str, CandidateTrainingResult] = {}
    blocked: dict[str, str] = {}
    prediction_frames: list[pd.DataFrame] = []
    comparison_rows: list[dict[str, Any]] = []

    with mlflow.start_run(run_name="candidate-model-searches") as parent_run:
        parent_run_id = _active_run_id(parent_run)
        for model_name in MODEL_ORDER:
            try:
                search = build_search(model_name, preprocessors.get(model_name), params)
            except TrainingConfigurationError as error:
                blocked[model_name] = str(error)
                mlflow.log_param(f"{model_name}_status", "blocked")
                mlflow.set_tag(f"{model_name}_blocker", str(error)[:500])
                comparison_rows.append(
                    {
                        "model": model_name,
                        "status": "blocked",
                        "cv_neg_log_loss_mean": None,
                        "cv_neg_log_loss_std": None,
                        "cv_roc_auc_mean": None,
                        "cv_roc_auc_std": None,
                        "training_time_seconds": None,
                        "best_params": None,
                        "best_estimator_artifact": None,
                        "oob_score": None,
                        "convergence_warning_count": None,
                        "mlflow_run_id": None,
                        "block_reason": str(error),
                    }
                )
                LOGGER.warning("Candidate %s blocked: %s", model_name, error)
                continue

            with mlflow.start_run(run_name=f"{model_name}-search", nested=True) as child_run:
                started = time.perf_counter()
                with warnings.catch_warnings(record=True) as captured_warnings:
                    warnings.simplefilter("always", ConvergenceWarning)
                    search.fit(X_train, y_train)
                convergence_warnings = tuple(
                    str(item.message)
                    for item in captured_warnings
                    if issubclass(item.category, ConvergenceWarning)
                )
                for warning_message in convergence_warnings:
                    LOGGER.warning("%s convergence warning: %s", model_name, warning_message)
                training_time = time.perf_counter() - started
                metrics = _cv_metrics(search)
                child_run_id = _active_run_id(child_run)

                classifier = search.best_estimator_.named_steps["classifier"]
                oob_score = (
                    float(classifier.oob_score_)
                    if model_name == "random_forest" and hasattr(classifier, "oob_score_")
                    else None
                )
                artifact_path = artifact_dir / f"{model_name}.joblib"
                manifest_path = artifact_dir / f"{model_name}.manifest.json"
                joblib.dump(search.best_estimator_, artifact_path)
                artifact_sha256 = _sha256_file(artifact_path)
                manifest = {
                    **manifest_common,
                    "model_name": model_name,
                    "algorithm": (
                        search.best_estimator_.named_steps["classifier"].__class__.__name__
                    ),
                    "preprocessing_configuration": _estimator_configuration(
                        search.best_estimator_.named_steps["preprocessor"]
                    ),
                    "search_configuration": _json_safe(params["models"][model_name]),
                    "best_hyperparameters": _json_safe(search.best_params_),
                    "cross_validation_metrics": metrics,
                    "oob_score": oob_score,
                    "convergence_warnings": list(convergence_warnings),
                    "training_time_seconds": training_time,
                    "artifact_filename": artifact_path.name,
                    "artifact_sha256": artifact_sha256,
                    "mlflow_experiment": EXPERIMENT_NAME,
                    "mlflow_run_id": child_run_id,
                }
                manifest_path.write_text(
                    json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
                )

                tracking_metadata = {
                    "model_name": model_name,
                    "cv_folds": int(search.cv.n_splits),
                    "random_seed": random_seed,
                    "training_time_seconds": round(training_time, 6),
                    "training_input_sha256": train_input_hash,
                    "training_split_sha256": training_split_sha256,
                    "validation_split_sha256": validation_split_sha256,
                    "test_split_sha256": test_split_sha256,
                    "dataset_sha256": dataset_sha256,
                    "source_commit": resolved_commit,
                    "python_version": platform.python_version(),
                    "dependency_versions": json.dumps(_dependency_versions(), sort_keys=True),
                }
                _log_tracking_metadata(mlflow, tracking_metadata)
                mlflow.log_params(
                    {f"best_{key}": str(value) for key, value in search.best_params_.items()}
                )
                mlflow.log_metrics({key: float(value) for key, value in metrics.items()})
                mlflow.log_metric("training_time_seconds", training_time)
                mlflow.log_metric("convergence_warning_count", float(len(convergence_warnings)))
                mlflow.log_metric("best_cv_neg_log_loss", -float(search.best_score_))
                if oob_score is not None:
                    mlflow.log_metric("oob_score", oob_score)
                mlflow.log_dict(
                    _json_safe(params["models"][model_name]),
                    f"{model_name}_search_configuration.json",
                )
                if convergence_warnings:
                    mlflow.log_dict(
                        {"warnings": list(convergence_warnings)},
                        f"{model_name}_convergence_warnings.json",
                    )
                for fold in range(int(search.cv.n_splits)):
                    for partition in ("test", "train"):
                        for metric_name in ("neg_log_loss", "roc_auc"):
                            key = f"split{fold}_{partition}_{metric_name}"
                            if key in search.cv_results_:
                                mlflow.log_metric(
                                    f"fold_{fold + 1}_{partition}_{metric_name}",
                                    float(search.cv_results_[key][search.best_index_]),
                                )
                mlflow.log_artifact(str(artifact_path))
                mlflow.log_artifact(str(manifest_path))

                results[model_name] = CandidateTrainingResult(
                    model_name=model_name,
                    best_estimator=search.best_estimator_,
                    best_params=_json_safe(search.best_params_),
                    cv_metrics=metrics,
                    training_time_seconds=training_time,
                    artifact_path=artifact_path,
                    manifest_path=manifest_path,
                    mlflow_run_id=child_run_id,
                    oob_score=oob_score,
                    convergence_warnings=convergence_warnings,
                )

                comparison_rows.append(
                    {
                        "model": model_name,
                        "status": "trained",
                        "block_reason": None,
                        "cv_neg_log_loss_mean": -metrics["mean_test_neg_log_loss"],
                        "cv_neg_log_loss_std": metrics["std_test_neg_log_loss"],
                        "cv_roc_auc_mean": metrics["mean_test_roc_auc"],
                        "cv_roc_auc_std": metrics["std_test_roc_auc"],
                        "training_time_seconds": training_time,
                        "best_params": json.dumps(_json_safe(search.best_params_), sort_keys=True),
                        "best_estimator_artifact": str(artifact_path),
                        "oob_score": oob_score,
                        "convergence_warning_count": len(convergence_warnings),
                        "mlflow_run_id": child_run_id,
                    }
                )

                probabilities = search.best_estimator_.predict_proba(X_validation)[:, 1]
                prediction_frames.append(
                    pd.DataFrame(
                        {
                            "validation_position": np.arange(len(X_validation), dtype=np.int64),
                            "row_index": X_validation.index.to_numpy(),
                            "y_true": y_validation.to_numpy(),
                            "model_name": model_name,
                            "probability_raw": probabilities,
                        }
                    )
                )

        comparison_file: Path | None = None
        predictions_file: Path | None = None
        if comparison_rows:
            pd.DataFrame(comparison_rows).to_csv(comparison_path, index=False)
            comparison_file = comparison_path
        if prediction_frames:
            all_predictions = pd.concat(prediction_frames, ignore_index=True)
            all_predictions.to_parquet(predictions_path, index=False)
            predictions_file = predictions_path

        if blocked:
            mlflow.log_dict(blocked, "blocked_candidates.json")
        if comparison_file:
            mlflow.log_artifact(str(comparison_file))
        if predictions_file:
            mlflow.log_artifact(str(predictions_file))

    return TrainingSummary(
        results=results,
        blocked=blocked,
        parent_run_id=parent_run_id,
        comparison_path=comparison_file,
        validation_predictions_path=predictions_file,
    )


def _active_run_id(run: Any) -> str:
    """Support MLflow's ActiveRun shape and small test doubles."""
    info = getattr(run, "info", None)
    run_id = getattr(info, "run_id", None) or getattr(run, "run_id", None)
    if not run_id:
        raise RuntimeError("MLflow did not return an active run identifier.")
    return str(run_id)


def load_params(path: Path) -> dict[str, Any]:
    """Load the repository YAML configuration without duplicating its defaults."""
    try:
        import yaml
    except ImportError as error:
        raise RuntimeError("PyYAML is required to read params.yaml.") from error
    with Path(path).open("r", encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping in {path}.")
    return value
