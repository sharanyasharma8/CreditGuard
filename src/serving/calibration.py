"""Serving-compatible portable calibration mapping."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

CALIBRATION_SCHEMA = "creditguard.calibration.v1"


class PortableCalibrationError(ValueError):
    """Raised when a portable calibration artifact or its input is invalid."""


def apply_portable_calibrator(
    raw_probability: Sequence[float],
    artifact: Mapping[str, Any],
) -> np.ndarray:
    """Apply the strict four-field portable identity/Platt/isotonic JSON contract."""
    expected_artifact_fields = {"schema_version", "method", "clip", "parameters"}
    missing_artifact_fields = expected_artifact_fields - set(artifact)
    unexpected_artifact_fields = set(artifact) - expected_artifact_fields
    if missing_artifact_fields or unexpected_artifact_fields:
        raise PortableCalibrationError(
            "Calibration artifact fields are invalid; "
            f"missing={sorted(missing_artifact_fields)}, "
            f"unexpected={sorted(unexpected_artifact_fields)}."
        )
    if artifact.get("schema_version") != CALIBRATION_SCHEMA:
        raise PortableCalibrationError(
            f"Unsupported calibration schema_version; expected {CALIBRATION_SCHEMA!r}."
        )

    values = np.asarray(raw_probability, dtype=float)
    if (
        values.ndim != 1
        or not np.isfinite(values).all()
        or ((values < 0.0) | (values > 1.0)).any()
    ):
        raise PortableCalibrationError("Raw probabilities must be finite values in [0, 1].")

    clip_value = artifact["clip"]
    if isinstance(clip_value, bool) or not isinstance(clip_value, (int, float)):
        raise PortableCalibrationError("Calibration clip must be numeric.")
    clip = float(clip_value)
    if not np.isfinite(clip) or not 0.0 < clip < 0.5:
        raise PortableCalibrationError("Calibration clip must be between zero and 0.5.")

    probabilities = np.clip(values, clip, 1.0 - clip)
    method = artifact.get("method")
    parameters = artifact.get("parameters")
    if not isinstance(method, str) or not isinstance(parameters, Mapping):
        raise PortableCalibrationError(
            "Calibration method must be a string and parameters must be a JSON object."
        )

    if method == "none":
        if parameters:
            raise PortableCalibrationError(
                "Identity calibration must have an empty parameters object."
            )
        calibrated = probabilities
    elif method == "platt":
        required_parameters = {"intercept", "slope"}
        if set(parameters) != required_parameters:
            raise PortableCalibrationError(
                "Platt parameters must contain exactly intercept and slope."
            )
        raw_intercept = parameters["intercept"]
        raw_slope = parameters["slope"]
        if any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            for value in (raw_intercept, raw_slope)
        ):
            raise PortableCalibrationError("Platt parameters must be numeric.")
        intercept = float(raw_intercept)
        slope = float(raw_slope)
        if not np.isfinite([intercept, slope]).all():
            raise PortableCalibrationError("Platt parameters must be finite.")
        logits = np.log(probabilities / (1.0 - probabilities))
        linear = np.clip(intercept + slope * logits, -700.0, 700.0)
        calibrated = 1.0 / (1.0 + np.exp(-linear))
    elif method == "isotonic":
        required_parameters = {"x_thresholds", "y_thresholds"}
        if set(parameters) != required_parameters:
            raise PortableCalibrationError(
                "Isotonic parameters must contain exactly x_thresholds and y_thresholds."
            )
        x_raw = parameters["x_thresholds"]
        y_raw = parameters["y_thresholds"]
        if not isinstance(x_raw, list) or not isinstance(y_raw, list):
            raise PortableCalibrationError("Isotonic thresholds must be JSON arrays.")
        if any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            for value in (*x_raw, *y_raw)
        ):
            raise PortableCalibrationError("Isotonic thresholds must be numeric.")
        x = tuple(float(value) for value in x_raw)
        y = tuple(float(value) for value in y_raw)
        valid = (
            len(x) >= 2
            and len(x) == len(y)
            and np.isfinite(x + y).all()
            and all(0.0 <= value <= 1.0 for value in x + y)
            and all(right > left for left, right in zip(x, x[1:]))
            and all(right >= left for left, right in zip(y, y[1:]))
        )
        if not valid:
            raise PortableCalibrationError("Isotonic thresholds are malformed.")
        calibrated = np.interp(
            probabilities,
            np.asarray(x, dtype=float),
            np.asarray(y, dtype=float),
            left=y[0],
            right=y[-1],
        )
    else:
        raise PortableCalibrationError(f"Unsupported calibration method: {method!r}.")

    result = np.asarray(calibrated, dtype=float)
    if not np.isfinite(result).all():
        raise PortableCalibrationError("Calibration returned non-finite probabilities.")
    return np.clip(result, 0.0, 1.0)
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

CALIBRATION_SCHEMA = "creditguard.calibration.v1"


class PortableCalibrationError(ValueError):
    """Raised when a portable calibration artifact or its input is invalid."""


def apply_portable_calibrator(
    raw_probability: Sequence[float],
    artifact: Mapping[str, Any],
) -> np.ndarray:
    """Apply the same JSON mapping contract used by the serving model loader."""
    if artifact.get("schema_version") != CALIBRATION_SCHEMA:
        raise PortableCalibrationError(
            f"Unsupported calibration schema_version; expected {CALIBRATION_SCHEMA!r}."
        )

    values = np.asarray(raw_probability, dtype=float)
    if (
        values.ndim != 1
        or not np.isfinite(values).all()
        or ((values < 0.0) | (values > 1.0)).any()
    ):
        raise PortableCalibrationError("Raw probabilities must be finite values in [0, 1].")

    clip_value = artifact.get("clip", 1e-6)
    if isinstance(clip_value, bool) or not isinstance(clip_value, (int, float)):
        raise PortableCalibrationError("Calibration clip must be numeric.")
    clip = float(clip_value)
    if not np.isfinite(clip) or not 0.0 < clip < 0.5:
        raise PortableCalibrationError("Calibration clip must be between zero and 0.5.")

    probabilities = np.clip(values, clip, 1.0 - clip)
    method = artifact.get("method")
    parameters = artifact.get("parameters", {})
    if not isinstance(parameters, Mapping):
        raise PortableCalibrationError("Calibration parameters must be a JSON object.")

    if method == "none":
        if parameters:
            raise PortableCalibrationError(
                "Identity calibration must have an empty parameters object."
            )
        calibrated = probabilities
    elif method == "platt":
        try:
            intercept = float(parameters["intercept"])
            slope = float(parameters["slope"])
        except (KeyError, TypeError, ValueError) as error:
            raise PortableCalibrationError(
                "Platt parameters are incomplete (intercept and slope are required)."
            ) from error
        if not np.isfinite([intercept, slope]).all():
            raise PortableCalibrationError("Platt parameters must be finite.")
        logits = np.log(probabilities / (1.0 - probabilities))
        linear = np.clip(intercept + slope * logits, -700.0, 700.0)
        calibrated = 1.0 / (1.0 + np.exp(-linear))
    elif method == "isotonic":
        try:
            x = tuple(float(value) for value in parameters["x_thresholds"])
            y = tuple(float(value) for value in parameters["y_thresholds"])
        except (KeyError, TypeError, ValueError) as error:
            raise PortableCalibrationError("Isotonic thresholds are incomplete.") from error
        valid = (
            len(x) >= 2
            and len(x) == len(y)
            and np.isfinite(x + y).all()
            and all(0.0 <= value <= 1.0 for value in x + y)
            and all(right > left for left, right in zip(x, x[1:]))
            and all(right >= left for left, right in zip(y, y[1:]))
        )
        if not valid:
            raise PortableCalibrationError("Isotonic thresholds are malformed.")
        calibrated = np.interp(
            probabilities,
            np.asarray(x, dtype=float),
            np.asarray(y, dtype=float),
            left=y[0],
            right=y[-1],
        )
    else:
        raise PortableCalibrationError(f"Unsupported calibration method: {method!r}.")

    result = np.asarray(calibrated, dtype=float)
    if not np.isfinite(result).all():
        raise PortableCalibrationError("Calibration returned non-finite probabilities.")
    return np.clip(result, 0.0, 1.0)
