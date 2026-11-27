"""Integrity-checked loading of fitted pipelines and portable calibration mappings.

Serving intentionally does not import src/development. The calibration workstream
must export the final mapping as JSON using the contract documented in
docs/SERVING_HANDOFF.md before a real bundle can become ready.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np

from serving.schemas import FEATURE_COLUMNS

LOGGER = logging.getLogger(__name__)
CALIBRATION_SCHEMA = "creditguard.calibration.v1"


class ArtifactIntegrityError(RuntimeError):
    """Raised when a model or calibrator is absent, corrupt or inconsistent."""


@dataclass(frozen=True)
class CalibrationMapping:
    """Portable identity, Platt or isotonic mapping with no custom class import."""

    method: str
    clip: float
    intercept: float | None = None
    slope: float | None = None
    x_thresholds: tuple[float, ...] = ()
    y_thresholds: tuple[float, ...] = ()

    def transform(self, raw_probability: np.ndarray) -> np.ndarray:
        """Apply the verified calibration mapping to a one-dimensional score array."""
        values = np.asarray(raw_probability, dtype=float)
        if values.ndim != 1 or not np.isfinite(values).all():
            raise ValueError("Model returned non-finite or non-vector probabilities.")
        if ((values < 0) | (values > 1)).any():
            raise ValueError("Model returned probabilities outside [0, 1].")
        clipped = np.clip(values, self.clip, 1.0 - self.clip)
        if self.method == "none":
            result = clipped
        elif self.method == "platt":
            assert self.intercept is not None and self.slope is not None
            logits = np.log(clipped / (1.0 - clipped))
            linear = self.intercept + self.slope * logits
            result = 1.0 / (1.0 + np.exp(-np.clip(linear, -700, 700)))
        elif self.method == "isotonic":
            result = np.interp(
                clipped,
                np.asarray(self.x_thresholds),
                np.asarray(self.y_thresholds),
                left=self.y_thresholds[0],
                right=self.y_thresholds[-1],
            )
        else:
            raise ArtifactIntegrityError("Unsupported calibration method.")
        return np.clip(np.asarray(result, dtype=float), 0.0, 1.0)


@dataclass(frozen=True)
class ModelBundle:
    """Verified in-memory prediction bundle loaded once during application startup."""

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

    def predict(self, features: Mapping[str, int | float]) -> float:
        """Score one canonical feature mapping and return its calibrated probability."""
        import pandas as pd

        row = pd.DataFrame(
            [[features[name] for name in FEATURE_COLUMNS]],
            columns=list(FEATURE_COLUMNS),
        )
        raw = np.asarray(self.pipeline.predict_proba(row), dtype=float)
        if raw.ndim != 2 or raw.shape != (1, 2):
            raise ValueError("Fitted pipeline must return two-class predict_proba output.")
        probability = float(self.calibration.transform(raw[:, 1])[0])
        if not np.isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise ValueError("Calibrated probability is outside [0, 1].")
        return probability

    def risk_band(self, probability: float) -> str:
        """Assign a risk band using explicitly configured, ordered cut-offs."""
        if probability < self.risk_band_low_max:
            return "Low"
        if probability < self.risk_band_medium_max:
            return "Medium"
        return "High"


def sha256_file(path: Path) -> str:
    """Calculate a file checksum in bounded memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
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


def _risk_cutoffs(
    low_max: float | None,
    medium_max: float | None,
) -> tuple[float, float]:
    if low_max is None or medium_max is None:
        raise ArtifactIntegrityError(
            "Risk-band cut-offs are not configured. Obtain approved or explicitly "
            "provisional values before enabling readiness."
        )
    if not (0.0 <= low_max < medium_max <= 1.0):
        raise ArtifactIntegrityError("Risk-band cut-offs must satisfy 0 <= low < medium <= 1.")
    return float(low_max), float(medium_max)


def parse_calibration_mapping(
    artifact: Mapping[str, Any],
    manifest: Mapping[str, Any],
) -> CalibrationMapping:
    """Validate and materialize the portable JSON calibration contract."""
    if artifact.get("schema_version") != CALIBRATION_SCHEMA:
        raise ArtifactIntegrityError(
            f"Calibration artifact must use schema_version {CALIBRATION_SCHEMA!r}."
        )
    method = str(artifact.get("method", ""))
    if method != str(manifest.get("calibration_method", "")):
        raise ArtifactIntegrityError("Calibration method differs between artifact and manifest.")
    clip = float(artifact.get("clip", 1e-6))
    if not 0.0 < clip < 0.5:
        raise ArtifactIntegrityError("Calibration clip must be between 0 and 0.5.")
    parameters = artifact.get("parameters", {})
    if not isinstance(parameters, dict):
        raise ArtifactIntegrityError("Calibration parameters must be a JSON object.")
    if method == "none":
        return CalibrationMapping(method=method, clip=clip)
    if method == "platt":
        intercept = float(parameters["intercept"])
        slope = float(parameters["slope"])
        if not np.isfinite([intercept, slope]).all():
            raise ArtifactIntegrityError("Platt parameters must be finite.")
        return CalibrationMapping(
            method=method,
            clip=clip,
            intercept=intercept,
            slope=slope,
        )
    if method == "isotonic":
        x_values = tuple(float(value) for value in parameters["x_thresholds"])
        y_values = tuple(float(value) for value in parameters["y_thresholds"])
        if (
            len(x_values) < 2
            or len(x_values) != len(y_values)
            or not np.isfinite(x_values + y_values).all()
            or any(right <= left for left, right in zip(x_values, x_values[1:]))
            or any(value < 0.0 or value > 1.0 for value in x_values + y_values)
            or any(right < left for left, right in zip(y_values, y_values[1:]))
        ):
            raise ArtifactIntegrityError("Isotonic thresholds are malformed.")
        return CalibrationMapping(
            method=method,
            clip=clip,
            x_thresholds=x_values,
            y_thresholds=y_values,
        )
    raise ArtifactIntegrityError(f"Unsupported calibration method: {method!r}.")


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
    """Load and cross-verify the model, portable calibrator and both manifests."""
    model_path = Path(model_path)
    model_manifest_path = Path(model_manifest_path)
    calibration_path = Path(calibration_path)
    calibration_manifest_path = Path(calibration_manifest_path)
    model_manifest = _read_json(model_manifest_path, "Model manifest")
    calibration_manifest = _read_json(calibration_manifest_path, "Calibration manifest")

    if not model_path.is_file() or not calibration_path.is_file():
        raise ArtifactIntegrityError("Model or calibration artifact is missing.")
    model_hash = sha256_file(model_path)
    calibration_hash = sha256_file(calibration_path)
    if not hmac.compare_digest(model_hash, str(model_manifest.get("artifact_sha256", ""))):
        raise ArtifactIntegrityError("Model artifact SHA256 does not match its manifest.")
    if not hmac.compare_digest(
        calibration_hash,
        str(calibration_manifest.get("calibrator_sha256", "")),
    ):
        raise ArtifactIntegrityError("Calibration artifact SHA256 does not match its manifest.")

    model_name = str(model_manifest.get("model_name", ""))
    model_version = str(model_manifest.get("model_version", ""))
    if not model_name or not model_version:
        raise ArtifactIntegrityError("Model name and version are required in the manifest.")
    if calibration_manifest.get("serving_approved") is not True:
        raise ArtifactIntegrityError(
            "Calibration manifest is not marked serving_approved=true after independent approval."
        )
    if calibration_manifest.get("model_name") != model_name:
        raise ArtifactIntegrityError("Model and calibration manifest names do not match.")
    if str(calibration_manifest.get("model_version", "")) != model_version:
        raise ArtifactIntegrityError("Model and calibration versions do not match.")
    if not hmac.compare_digest(
        model_hash,
        str(calibration_manifest.get("original_model_sha256", "")),
    ):
        raise ArtifactIntegrityError("Calibration manifest references a different model artifact.")
    if model_manifest.get("feature_names_and_order") != list(FEATURE_COLUMNS):
        raise ArtifactIntegrityError(
            "Model manifest feature names/order do not match the API schema."
        )

    threshold = calibration_manifest.get("selected_threshold")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ArtifactIntegrityError(
            "Selected decision threshold is missing from calibration metadata."
        )
    threshold = float(threshold)
    if not np.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ArtifactIntegrityError("Selected decision threshold must be within [0, 1].")
    low_max, medium_max = _risk_cutoffs(risk_band_low_max, risk_band_medium_max)

    artifact_data = _read_json(calibration_path, "Portable calibration artifact")
    calibration = parse_calibration_mapping(artifact_data, calibration_manifest)
    try:
        pipeline = joblib.load(model_path)
    except Exception as error:
        raise ArtifactIntegrityError(
            "The fitted model could not be loaded without development-code dependencies."
        ) from error
    if not callable(getattr(pipeline, "predict_proba", None)):
        raise ArtifactIntegrityError("Fitted model pipeline must expose predict_proba.")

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


def load_model_bundle_from_environment(project_root: Path | None = None) -> ModelBundle:
    """Resolve artifact paths and risk-band settings from runtime environment."""
    root = Path(project_root or os.getenv("PROJECT_ROOT", ".")).resolve()
    model_name = os.getenv("MODEL_NAME", "").strip()
    if not model_name or model_name.upper().startswith("REPLACE"):
        raise ArtifactIntegrityError("Set MODEL_NAME to the reviewed candidate model name.")
    model_path_value = os.getenv("MODEL_PATH", "").strip() or f"models/{model_name}.joblib"
    model_path = Path(model_path_value)
    if not model_path.is_absolute():
        model_path = root / model_path
    model_manifest_value = (
        os.getenv("MODEL_MANIFEST_PATH", "").strip()
        or str(model_path.with_name(f"{model_name}.manifest.json"))
    )
    model_manifest_path = Path(model_manifest_value)
    if not model_manifest_path.is_absolute():
        model_manifest_path = root / model_manifest_path
    calibration_value = (
        os.getenv("CALIBRATION_ARTIFACT_PATH", "").strip()
        or f"models/calibrated/{model_name}_calibrator.json"
    )
    calibration_path = Path(calibration_value)
    if not calibration_path.is_absolute():
        calibration_path = root / calibration_path
    calibration_manifest_value = (
        os.getenv("CALIBRATION_MANIFEST_PATH", "").strip()
        or f"models/calibrated/{model_name}_calibration_manifest.json"
    )
    calibration_manifest_path = Path(calibration_manifest_value)
    if not calibration_manifest_path.is_absolute():
        calibration_manifest_path = root / calibration_manifest_path
    low_value = os.getenv("RISK_BAND_LOW_MAX")
    medium_value = os.getenv("RISK_BAND_MEDIUM_MAX")
    low_max = float(low_value) if low_value else None
    medium_max = float(medium_value) if medium_value else None
    risk_status = os.getenv("RISK_BAND_CONFIGURATION", "provisional").lower()
    if risk_status not in {"provisional", "approved"}:
        raise ArtifactIntegrityError("RISK_BAND_CONFIGURATION must be provisional or approved.")
    return load_model_bundle(
        model_path=model_path,
        model_manifest_path=model_manifest_path,
        calibration_path=calibration_path,
        calibration_manifest_path=calibration_manifest_path,
        risk_band_low_max=low_max,
        risk_band_medium_max=medium_max,
        risk_band_configuration=risk_status,
    )
