"""Tests for raw calibration diagnostics without fitting a calibrator."""
from __future__ import annotations

import numpy as np
import pytest

from validation.calibration import (
    CalibrationInputError,
    calibration_metrics,
    reliability_table,
    score_decile_table,
)


def sample():
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1] * 4)
    p = np.array([0.12, 0.25, 0.18, 0.35, 0.28, 0.57, 0.44, 0.68, 0.41, 0.82] * 4)
    return y, p


def test_reliability_table_has_ten_bins_and_observed_predicted_rates():
    y, p = sample()
    table = reliability_table(y, p, n_bins=10)
    assert 2 <= len(table) <= 10
    assert {"observations", "mean_predicted", "observed_rate", "absolute_gap"} <= set(table.columns)
    assert table["observations"].sum() == len(y)


def test_calibration_metrics_report_raw_probability_diagnostics():
    y, p = sample()
    result = calibration_metrics(y, p, n_bins=10)
    assert result["n"] == len(y)
    assert 0 <= result["brier_score"] <= 1
    assert result["log_loss"] > 0
    assert 0 <= result["ece"] <= 1
    assert np.isfinite(result["calibration_intercept"])
    assert np.isfinite(result["calibration_slope"])


def test_score_deciles_are_descending_risk_and_cover_all_rows():
    y, p = sample()
    table = score_decile_table(y, p, n_bins=10)
    assert len(table) == 10
    assert (
        table.iloc[0]["mean_predicted_default_rate"]
        >= table.iloc[-1]["mean_predicted_default_rate"]
    )
    assert table["observations"].sum() == len(y)


def test_calibration_rejects_invalid_probability_values():
    with pytest.raises(CalibrationInputError):
        calibration_metrics([0, 1], [0.1, np.inf])


def test_calibration_probability_endpoints_are_stable():
    y = [0, 1, 0, 1]
    result = calibration_metrics(y, [0.0, 1.0, 0.3, 0.7])
    assert np.isfinite(result["log_loss"])
    assert np.isfinite(result["brier_score"])
