"""Portable calibration consumer for serving-time probability mapping."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

PORTABLE_FORMAT = "creditguard.portable-calibrator"
PORTABLE_SCHEMA_VERSION = 1


class PortableCalibrationError(ValueError):
    """Raised when a portable calibration artifact or its input is invalid."""


def apply_portable_calibrator(
    raw_probability: Sequence[float],
    artifact: Mapping[str, Any],
) -> np.ndarray:
    """Apply an exported calibration mapping without development-only classes."""
    if artifact.get("format") != PORTABLE_FORMAT:
        raise PortableCalibrationError("Unsupported calibration artifact format.")
    if artifact.get("schema_version") != PORTABLE_SCHEMA_VERSION:
        raise PortableCalibrationError("Unsupported calibration artifact version.")

    values = np.asarray(raw_probability, dtype=float)
    if (
        values.ndim != 1
        or not np.isfinite(values).all()
        or ((values < 0) | (values > 1)).any()
    ):
        raise PortableCalibrationError("Raw probabilities must be finite values in [0, 1].")

    clip = float(artifact.get("probability_clip", 1e-6))
    if not 0 < clip < 0.5:
        raise PortableCalibrationError("Probability clip must be between zero and 0.5.")
    probabilities = np.clip(values, clip, 1 - clip)
    method = artifact.get("calibration_method")
    parameters = artifact.get("parameters", {})

    if not isinstance(parameters, Mapping):
        raise PortableCalibrationError("Calibration parameters must be a JSON object.")

    if method == "platt":
        if not {"intercept", "slope"}.issubset(parameters):
            raise PortableCalibrationError("Platt intercept and slope are required.")
        try:
            intercept = float(parameters["intercept"])
            slope = float(parameters["slope"])
        except (TypeError, ValueError) as error:
            raise PortableCalibrationError("Platt parameters must be numeric.") from error
        if not np.isfinite([intercept, slope]).all():
            raise PortableCalibrationError("Platt parameters must be finite.")
        logits = np.log(probabilities / (1 - probabilities))
        linear = np.clip(intercept + slope * logits, -709, 709)
        calibrated = 1 / (1 + np.exp(-linear))
    elif method == "isotonic":
        try:
            x = np.asarray(parameters.get("x_thresholds", []), dtype=float)
            y = np.asarray(parameters.get("y_thresholds", []), dtype=float)
        except (TypeError, ValueError) as error:
            raise PortableCalibrationError("Isotonic thresholds must be numeric.") from error
        if (
            x.ndim != 1
            or y.ndim != 1
            or len(x) < 1
            or len(x) != len(y)
            or not np.isfinite(x).all()
            or not np.isfinite(y).all()
            or np.any((x < 0) | (x > 1))
            or np.any(np.diff(x) <= 0)
            or np.any(np.diff(y) < 0)
            or np.any((y < 0) | (y > 1))
        ):
            raise PortableCalibrationError("Isotonic thresholds are invalid.")
        calibrated = np.interp(probabilities, x, y, left=y[0], right=y[-1])
    else:
        raise PortableCalibrationError(f"Unsupported calibration method: {method}")

    return np.clip(calibrated, clip, 1 - clip)
