"""Integrity-checked loading for fitted CreditGuard pipelines and calibrators.

The serving package intentionally does not import src/development. Calibration
must be exported using the portable JSON contract described in
docs/SERVING_HANDOFF.md before a real model bundle can become ready.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import hmac
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import numpy as np

from serving.calibration import (
    CALIBRATION_SCHEMA,
    PortableCalibrationError,
    apply_portable_calibrator,
)
from serving.schemas import FEATURE_COLUMNS

SUPPORTED_MODELS = ("logistic_regression", "random_forest", "xgboost")
REQUIRED_MODEL_FIELDS = {
    "model_name",
    "model_version",
    "artifact_sha256",
    "artifact_filename",
    "feature_names_and_order",
    "excluded_columns",
    "sensitive_attributes_excluded",
    "test_data_accessed",
    "algorithm",
    "artifact_format",
    "dependency_versions",
    "python_version",
}
REQUIRED_CALIBRATION_FIELDS = {
    "model_name",
    "model_version",
    "original_model_sha256",
    "model_manifest_sha256",
    "feature_names_and_order",
    "calibration_method",
    "calibrator_artifact",
    "calibrator_sha256",
    "selected_threshold",
    "serving_approved",
}


class ArtifactIntegrityError(RuntimeError):
    """Raised when a required model or calibration artifact is unsafe to serve."""


@dataclass(frozen=True)
class CalibrationMapping:
    """Validated portable calibration artifact delegated to the shared mapping."""

    method: str
    clip: float
    intercept: float | None = None
    slope: float | None = None
    x_thresholds: tuple[float, ...] = ()
    y_thresholds: tuple[float, ...] = ()

    def transform(self, raw_probability: Sequence[float] | np.ndarray) -> np.ndarray:
        """Apply the single serving-side portable calibration implementation."""
        parameters: dict[str, Any] = {}
        if self.method == "platt":
            if self.intercept is None or self.slope is None:
                raise ArtifactIntegrityError("Platt mapping parameters are incomplete.")
            parameters = {"intercept": self.intercept, "slope": self.slope}
        elif self.method == "isotonic":
            parameters = {
                "x_thresholds": list(self.x_thresholds),
                "y_thresholds": list(self.y_thresholds),
            }
        artifact = {
            "schema_version": CALIBRATION_SCHEMA,
            "method": self.method,
            "clip": self.clip,
            "parameters": parameters,
        }
        try:
            return apply_portable_calibrator(raw_probability, artifact)
        except PortableCalibrationError as error:
            raise ValueError(f"Portable calibration failed: {error}") from error


@dataclass(frozen=True)
class ModelBundle:
    """Verified in-memory model bundle loaded once during application startup."""

    pipeline: Any
    model_name: str
    model_version: str
    threshold: float
    calibration_method: str
    calibration: CalibrationMapping
    risk_band_low_max: float
    risk_band_medium_max: float
    risk_band_configuration: str
    model_manifest: Mapping[str, Any]

    def predict_batch(
        self,
        feature_rows: Sequence[Mapping[str, int | float]],
    ) -> np.ndarray:
        """Score one batch using the saved fitted preprocessing/model pipeline."""
        import pandas as pd

        if not feature_rows:
            raise ValueError("At least one feature row is required.")
        required = set(FEATURE_COLUMNS)
        ordered_rows = []
        integer_features = {"EDUCATION", "AGE", *{f"PAY_{month}" for month in range(1, 7)}}
        for row_number, row in enumerate(feature_rows):
            if not isinstance(row, Mapping):
                raise ValueError(f"Feature row {row_number} must be a mapping.")
            actual = set(row)
            if actual != required:
                raise ValueError(
                    f"Feature row {row_number} must contain exactly the canonical 21 features; "
                    f"missing={sorted(required - actual)}, unexpected={sorted(actual - required)}."
                )
            ordered = []
            for name in FEATURE_COLUMNS:
                value = row[name]
                if isinstance(value, bool) or not isinstance(
                    value, (int, float, np.integer, np.floating)
                ) or not np.isfinite(float(value)):
                    raise ValueError(
                        f"Feature {name} in row {row_number} must be a finite numeric value."
                    )
                if name in integer_features and not float(value).is_integer():
                    raise ValueError(
                        f"Feature {name} in row {row_number} must be an integer."
                    )
                numeric = float(value)
                if name == "LIMIT_BAL" and numeric <= 0:
                    raise ValueError("Feature LIMIT_BAL must be positive.")
                if name == "EDUCATION" and numeric not in (1, 2, 3, 4):
                    raise ValueError("Feature EDUCATION must be in [1, 4].")
                if name == "AGE" and not 18 <= numeric <= 100:
                    raise ValueError("Feature AGE must be in [18, 100].")
                if name.startswith("PAY_") and name[4:].isdigit() and not -2 <= numeric <= 9:
                    raise ValueError(f"Feature {name} must be in [-2, 9].")
                ordered.append(numeric)
            ordered_rows.append(ordered)
        frame = pd.DataFrame(ordered_rows, columns=list(FEATURE_COLUMNS))
        raw = np.asarray(self.pipeline.predict_proba(frame), dtype=float)
        classes = np.asarray(getattr(self.pipeline, "classes_", ()))
        positive_class = np.flatnonzero(classes == 1)
        if positive_class.size != 1:
            raise ValueError("Fitted pipeline must expose a unique positive class labelled 1.")
        if raw.ndim != 2 or raw.shape != (len(frame), len(classes)):
            raise ValueError("Fitted pipeline returned an invalid predict_proba matrix.")

        calibrated = self.calibration.transform(raw[:, int(positive_class[0])])
        if calibrated.shape != (len(frame),):
            raise ValueError("Calibration returned an unexpected number of probabilities.")
        return calibrated

    def predict(self, features: Mapping[str, int | float]) -> float:
        """Score one observation and return its calibrated probability."""
        return float(self.predict_batch([features])[0])

    def risk_band(self, probability: float) -> str:
        """Assign Low/Medium/High using configured, ordered cut-offs."""
        if probability < self.risk_band_low_max:
            return "Low"
        if probability < self.risk_band_medium_max:
            return "Medium"
        return "High"


def sha256_file(path: Path) -> str:
    """Calculate a file SHA256 digest in bounded memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path, description: str) -> dict[str, Any]:
    if not path.is_file():
        raise ArtifactIntegrityError(f"{description} is missing: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ArtifactIntegrityError(f"{description} is invalid JSON.") from error
    if not isinstance(value, dict):
        raise ArtifactIntegrityError(f"{description} must contain a JSON object.")
    return value


def _required_fields(
    manifest: Mapping[str, Any],
    required: set[str],
    description: str,
) -> None:
    missing = sorted(required - set(manifest))
    if missing:
        raise ArtifactIntegrityError(
            f"{description} is missing required fields: {missing}."
        )


def _valid_sha256(value: object, description: str) -> str:
    digest = str(value).lower()
    if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
        raise ArtifactIntegrityError(f"{description} must be a 64-character SHA256 digest.")
    return digest


def _risk_cutoffs(
    low_max: float | None,
    medium_max: float | None,
) -> tuple[float, float]:
    if low_max is None or medium_max is None:
        raise ArtifactIntegrityError(
            "Risk-band cut-offs are not configured. Set both environment values "
            "after review; no project cut-offs have been approved."
        )
    if not (0.0 <= low_max < medium_max <= 1.0):
        raise ArtifactIntegrityError(
            "Risk-band cut-offs must satisfy 0 <= low < medium <= 1."
        )
    return float(low_max), float(medium_max)


def parse_calibration_mapping(
    artifact: Mapping[str, Any],
    manifest: Mapping[str, Any],
) -> CalibrationMapping:
    """Validate the portable schema via Account 2's shared serving implementation."""
    if artifact.get("schema_version") != CALIBRATION_SCHEMA:
        raise ArtifactIntegrityError(
            f"Calibration artifact must use schema_version {CALIBRATION_SCHEMA!r}."
        )
    method = str(artifact.get("method", ""))
    if method != str(manifest.get("calibration_method", "")):
        raise ArtifactIntegrityError(
            "Calibration method differs between artifact and manifest."
        )
    try:
        # Exercise all boundaries during load so malformed parameters fail before
        # model deserialization or readiness, not on the first prediction.
        apply_portable_calibrator(
            np.asarray([0.0, 0.25, 0.5, 0.75, 1.0], dtype=float),
            artifact,
        )
    except PortableCalibrationError as error:
        raise ArtifactIntegrityError(f"Invalid portable calibration artifact: {error}") from error

    parameters = artifact.get("parameters", {})
    clip = float(artifact.get("clip", 1e-6))
    if method == "none":
        return CalibrationMapping(method=method, clip=clip)
    if method == "platt":
        return CalibrationMapping(
            method=method,
            clip=clip,
            intercept=float(parameters["intercept"]),
            slope=float(parameters["slope"]),
        )
    if method == "isotonic":
        return CalibrationMapping(
            method=method,
            clip=clip,
            x_thresholds=tuple(float(value) for value in parameters["x_thresholds"]),
            y_thresholds=tuple(float(value) for value in parameters["y_thresholds"]),
        )
    raise ArtifactIntegrityError(f"Unsupported calibration method: {method!r}.")


ALGORITHM_BY_MODEL = {
    "logistic_regression": "LogisticRegression",
    "random_forest": "RandomForestClassifier",
    "xgboost": "XGBClassifier",
}
RUNTIME_DEPENDENCIES = ("joblib", "numpy", "pandas", "scikit-learn")


def _verify_runtime_compatibility(manifest: Mapping[str, Any], model_name: str) -> None:
    """Require the exact serialization runtime recorded by the training manifest."""
    dependency_versions = manifest.get("dependency_versions")
    if not isinstance(dependency_versions, Mapping):
        raise ArtifactIntegrityError("Model manifest dependency_versions must be an object.")
    packages = list(RUNTIME_DEPENDENCIES)
    if model_name == "xgboost":
        packages.append("xgboost")
    missing = [package for package in packages if not dependency_versions.get(package)]
    if missing:
        raise ArtifactIntegrityError(
            f"Model manifest is missing runtime dependency versions: {missing}."
        )
    mismatches = []
    for package in packages:
        try:
            actual = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError as error:
            raise ArtifactIntegrityError(
                f"Required model runtime dependency {package!r} is not installed."
            ) from error
        expected = str(dependency_versions[package])
        if actual != expected:
            mismatches.append(f"{package}: artifact={expected}, serving={actual}")
    saved_python = str(manifest.get("python_version", ""))
    running_python = f"{sys.version_info.major}.{sys.version_info.minor}"
    saved_python_minor = ".".join(saved_python.split(".")[:2])
    if saved_python_minor != running_python:
        mismatches.append(
            f"python: artifact={saved_python or 'missing'}, serving={running_python}"
        )
    if mismatches:
        raise ArtifactIntegrityError(
            "Serving runtime does not match the model serialization environment: "
            + "; ".join(mismatches)
            + ". Install the pinned requirements-serve.txt for this artifact."
        )


def load_model_bundle(
    *,
    model_path: Path,
    model_manifest_path: Path,
    calibration_path: Path,
    calibration_manifest_path: Path,
    risk_band_low_max: float | None,
    risk_band_medium_max: float | None,
    risk_band_configuration: str = "provisional",
) -> ModelBundle:
    """Verify all artifact files and manifests before deserializing the model."""
    model_path = Path(model_path)
    model_manifest_path = Path(model_manifest_path)
    calibration_path = Path(calibration_path)
    calibration_manifest_path = Path(calibration_manifest_path)

    model_manifest = _read_json(model_manifest_path, "Model manifest")
    calibration_manifest = _read_json(
        calibration_manifest_path,
        "Calibration manifest",
    )
    _required_fields(model_manifest, REQUIRED_MODEL_FIELDS, "Model manifest")
    _required_fields(
        calibration_manifest,
        REQUIRED_CALIBRATION_FIELDS,
        "Calibration manifest",
    )

    if not model_path.is_file():
        raise ArtifactIntegrityError(f"Model artifact is missing: {model_path}")
    if not calibration_path.is_file():
        raise ArtifactIntegrityError(
            f"Calibration artifact is missing: {calibration_path}"
        )

    model_name = str(model_manifest["model_name"])
    model_version = str(model_manifest["model_version"])
    if model_name not in SUPPORTED_MODELS or not model_version:
        raise ArtifactIntegrityError("Model identity/version is invalid.")
    expected_algorithm = ALGORITHM_BY_MODEL[model_name]
    if model_manifest["algorithm"] != expected_algorithm:
        raise ArtifactIntegrityError(
            f"Model manifest algorithm must be {expected_algorithm!r} for {model_name!r}."
        )
    if model_manifest["artifact_format"] != "sklearn.pipeline.Pipeline":
        raise ArtifactIntegrityError(
            "Only fitted sklearn.pipeline.Pipeline artifacts are supported."
        )
    _verify_runtime_compatibility(model_manifest, model_name)
    if model_manifest["artifact_filename"] != model_path.name:
        raise ArtifactIntegrityError("Model artifact filename differs from its manifest.")
    if model_manifest["feature_names_and_order"] != list(FEATURE_COLUMNS):
        raise ArtifactIntegrityError(
            "Model manifest feature names/order do not match the API schema."
        )
    if calibration_manifest["feature_names_and_order"] != list(FEATURE_COLUMNS):
        raise ArtifactIntegrityError(
            "Calibration manifest feature names/order do not match the API schema."
        )
    excluded = set(model_manifest["excluded_columns"])
    if not {"ID", "SEX", "MARRIAGE"}.issubset(excluded):
        raise ArtifactIntegrityError(
            "Model manifest does not confirm exclusion of ID, SEX and MARRIAGE."
        )
    if model_manifest["test_data_accessed"] is not False:
        raise ArtifactIntegrityError(
            "Model manifest must explicitly confirm that test data was not accessed."
        )
    sensitive_exclusions = set(model_manifest["sensitive_attributes_excluded"])
    if not {"SEX", "MARRIAGE"}.issubset(sensitive_exclusions):
        raise ArtifactIntegrityError(
            "Model manifest does not confirm exclusion of protected attributes."
        )
    if calibration_manifest["serving_approved"] is not True:
        raise ArtifactIntegrityError(
            "Calibration manifest is not marked serving_approved=true."
        )
    if calibration_manifest["model_name"] != model_name:
        raise ArtifactIntegrityError(
            "Model and calibration manifest names do not match."
        )
    if str(calibration_manifest["model_version"]) != model_version:
        raise ArtifactIntegrityError(
            "Model and calibration manifest versions do not match."
        )

    expected_model_hash = _valid_sha256(
        model_manifest["artifact_sha256"],
        "Model manifest artifact_sha256",
    )
    expected_model_manifest_hash = _valid_sha256(
        calibration_manifest["model_manifest_sha256"],
        "Calibration manifest model_manifest_sha256",
    )
    expected_calibration_hash = _valid_sha256(
        calibration_manifest["calibrator_sha256"],
        "Calibration manifest calibrator_sha256",
    )
    expected_original_hash = _valid_sha256(
        calibration_manifest["original_model_sha256"],
        "Calibration manifest original_model_sha256",
    )
    actual_model_hash = sha256_file(model_path)
    actual_model_manifest_hash = sha256_file(model_manifest_path)
    actual_calibration_hash = sha256_file(calibration_path)
    if not hmac.compare_digest(actual_model_hash, expected_model_hash):
        raise ArtifactIntegrityError(
            "Model artifact SHA256 does not match its manifest."
        )
    if not hmac.compare_digest(
        actual_model_manifest_hash,
        expected_model_manifest_hash,
    ):
        raise ArtifactIntegrityError(
            "Model manifest SHA256 does not match the calibration manifest."
        )
    if not hmac.compare_digest(actual_calibration_hash, expected_calibration_hash):
        raise ArtifactIntegrityError(
            "Calibration artifact SHA256 does not match its manifest."
        )
    if not hmac.compare_digest(actual_model_hash, expected_original_hash):
        raise ArtifactIntegrityError(
            "Calibration manifest references a different model artifact."
        )

    expected_calibration_name = Path(
        str(calibration_manifest["calibrator_artifact"])
    ).name
    if expected_calibration_name != calibration_path.name:
        raise ArtifactIntegrityError(
            "Calibration artifact filename differs from its manifest."
        )

    threshold_value = calibration_manifest["selected_threshold"]
    if isinstance(threshold_value, bool) or not isinstance(
        threshold_value,
        (int, float),
    ):
        raise ArtifactIntegrityError("Selected threshold must be numeric.")
    threshold = float(threshold_value)
    if not np.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ArtifactIntegrityError("Selected threshold must be within [0, 1].")

    if risk_band_configuration not in {"provisional", "approved"}:
        raise ArtifactIntegrityError(
            "Risk-band configuration must be provisional or approved."
        )
    low_max, medium_max = _risk_cutoffs(
        risk_band_low_max,
        risk_band_medium_max,
    )
    calibration_data = _read_json(
        calibration_path,
        "Portable calibration artifact",
    )
    calibration = parse_calibration_mapping(
        calibration_data,
        calibration_manifest,
    )

    try:
        pipeline = joblib.load(model_path)
    except Exception as error:
        raise ArtifactIntegrityError(
            "The fitted model could not be loaded. The serving image does not "
            "import src/development; export a portable sklearn inference pipeline."
        ) from error
    if type(pipeline).__module__ != "sklearn.pipeline" or type(pipeline).__name__ != "Pipeline":
        raise ArtifactIntegrityError(
            "Model artifact must be a standard sklearn.pipeline.Pipeline."
        )
    if type(pipeline).__module__.startswith("development"):
        raise ArtifactIntegrityError(
            "Development-only estimator classes are not supported in serving."
        )
    if not callable(getattr(pipeline, "predict_proba", None)):
        raise ArtifactIntegrityError(
            "Fitted pipeline must expose predict_proba."
        )
    if getattr(pipeline, "n_features_in_", None) != len(FEATURE_COLUMNS):
        raise ArtifactIntegrityError(
            "Fitted pipeline feature count does not match the 21-feature serving schema."
        )
    pipeline_features = getattr(pipeline, "feature_names_in_", None)
    if pipeline_features is not None and list(pipeline_features) != list(FEATURE_COLUMNS):
        raise ArtifactIntegrityError(
            "Fitted pipeline feature names/order do not match the serving schema."
        )
    if not getattr(pipeline, "steps", None):
        raise ArtifactIntegrityError("Fitted pipeline has no estimator step.")
    final_estimator = pipeline.steps[-1][1]
    if type(final_estimator).__name__ != expected_algorithm:
        raise ArtifactIntegrityError(
            f"Fitted pipeline estimator must be {expected_algorithm!r}; "
            f"observed {type(final_estimator).__name__!r}."
        )
    if type(final_estimator).__module__.startswith("development"):
        raise ArtifactIntegrityError(
            "Development-only estimator classes are not supported in serving."
        )
    classes = np.asarray(getattr(pipeline, "classes_", ()))
    if classes.ndim != 1 or not np.array_equal(np.sort(classes), np.asarray([0, 1])):
        raise ArtifactIntegrityError(
            "Fitted pipeline must expose binary classes labelled 0 and 1."
        )

    return ModelBundle(
        pipeline=pipeline,
        model_name=model_name,
        model_version=model_version,
        threshold=threshold,
        calibration_method=calibration.method,
        calibration=calibration,
        risk_band_low_max=low_max,
        risk_band_medium_max=medium_max,
        risk_band_configuration=risk_band_configuration,
        model_manifest=model_manifest,
    )


def load_model_bundle_from_environment(
    project_root: Path | None = None,
) -> ModelBundle:
    """Resolve the explicitly selected candidate and artifact paths from env."""
    root = Path(
        project_root or os.getenv("PROJECT_ROOT", ".")
    ).resolve()
    model_name = os.getenv("MODEL_NAME", "").strip()
    if model_name not in SUPPORTED_MODELS:
        raise ArtifactIntegrityError(
            "Set MODEL_NAME explicitly to a reviewed candidate; no champion is "
            "selected automatically."
        )

    model_path = Path(
        os.getenv("MODEL_PATH", "").strip()
        or f"models/{model_name}.joblib"
    )
    if not model_path.is_absolute():
        model_path = root / model_path
    model_manifest_path = Path(
        os.getenv("MODEL_MANIFEST_PATH", "").strip()
        or f"models/{model_name}.manifest.json"
    )
    if not model_manifest_path.is_absolute():
        model_manifest_path = root / model_manifest_path
    calibration_path = Path(
        os.getenv("CALIBRATION_ARTIFACT_PATH", "").strip()
        or f"models/calibrated/{model_name}_calibrator.json"
    )
    if not calibration_path.is_absolute():
        calibration_path = root / calibration_path
    calibration_manifest_path = Path(
        os.getenv("CALIBRATION_MANIFEST_PATH", "").strip()
        or f"models/calibrated/{model_name}_calibration_manifest.json"
    )
    if not calibration_manifest_path.is_absolute():
        calibration_manifest_path = root / calibration_manifest_path

    try:
        low_max = (
            float(os.environ["RISK_BAND_LOW_MAX"])
            if os.getenv("RISK_BAND_LOW_MAX", "").strip()
            else None
        )
        medium_max = (
            float(os.environ["RISK_BAND_MEDIUM_MAX"])
            if os.getenv("RISK_BAND_MEDIUM_MAX", "").strip()
            else None
        )
    except ValueError as error:
        raise ArtifactIntegrityError(
            "Risk-band cut-offs must be numeric environment values."
        ) from error

    risk_status = os.getenv(
        "RISK_BAND_CONFIGURATION",
        "provisional",
    ).strip().lower()
    return load_model_bundle(
        model_path=model_path,
        model_manifest_path=model_manifest_path,
        calibration_path=calibration_path,
        calibration_manifest_path=calibration_manifest_path,
        risk_band_low_max=low_max,
        risk_band_medium_max=medium_max,
        risk_band_configuration=risk_status,
    )
