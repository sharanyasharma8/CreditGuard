"""Tests for validation performance metrics and bootstrap intervals."""
from __future__ import annotations

import numpy as np
import pytest

from validation.performance import (
    PerformanceInputError,
    bootstrap_confidence_intervals,
    bootstrap_group_confidence_intervals,
    calculate_performance,
    delayed_payment_benchmark,
    gains_lift_table,
    majority_class_benchmark,
)


def sample():
    y = np.array([0, 1] * 20)
    p = np.array([0.15, 0.85] * 20, dtype=float)
    groups = np.repeat([f"g{i}" for i in range(20)], 2)
    pay_1 = np.where(y == 1, 1, 0)
    return y, p, groups, pay_1


def test_performance_metrics_include_all_required_outputs():
    y, p, _, _ = sample()
    metrics = calculate_performance(y, p)
    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["gini"] == pytest.approx(1.0)
    assert metrics["ks"] == pytest.approx(1.0)
    assert metrics["pr_auc"] == pytest.approx(1.0)
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["accuracy"] == 1.0
    assert metrics["tp"] == 20 and metrics["tn"] == 20
    assert metrics["fp"] == 0 and metrics["fn"] == 0


def test_invalid_probabilities_are_rejected():
    with pytest.raises(PerformanceInputError):
        calculate_performance([0, 1], [0.2, 1.2])


def test_row_bootstrap_is_deterministic_and_complete():
    y, p, _, _ = sample()
    a = bootstrap_confidence_intervals(y, p, n_resamples=40, random_seed=17)
    b = bootstrap_confidence_intervals(y, p, n_resamples=40, random_seed=17)
    assert a["metric"].tolist() == ["roc_auc", "pr_auc", "ks", "brier_score"]
    assert a[["lower", "upper"]].equals(b[["lower", "upper"]])
    assert (a["resamples"] == 40).all()
    assert (a["lower"] <= a["estimate"]).all()
    assert (a["estimate"] <= a["upper"]).all()


def test_duplicate_group_bootstrap_resamples_groups():
    y, p, groups, _ = sample()
    result = bootstrap_group_confidence_intervals(
        y, p, groups, n_resamples=40, random_seed=11
    )
    assert (result["sampling_unit"] == "duplicate_group_id").all()
    assert (result["group_count"] == 20).all()
    assert (result["resamples"] == 40).all()


def test_duplicate_group_bootstrap_rejects_missing_ids():
    y, p, groups, _ = sample()
    groups = groups.astype(object)
    groups[0] = None
    with pytest.raises(PerformanceInputError, match="missing"):
        bootstrap_group_confidence_intervals(y, p, groups, n_resamples=10)


def test_gains_lift_capture_reaches_all_defaults():
    y, p, _, _ = sample()
    table = gains_lift_table(y, p)
    assert table.iloc[-1]["cumulative_capture_rate"] == pytest.approx(1.0)
    assert table.iloc[0]["observed_default_rate"] > table.iloc[-1]["observed_default_rate"]


def test_baseline_comparisons_are_defined():
    y, _, _, pay = sample()
    majority = majority_class_benchmark(y)
    delayed = delayed_payment_benchmark(y, pay)
    assert majority["benchmark"] == "majority_class"
    assert majority["accuracy"] == pytest.approx(0.5)
    assert delayed["benchmark"] == "PAY_1_positive_code"
    assert delayed["recall"] == pytest.approx(1.0)


def test_majority_baseline_accepts_single_class_target():
    result = majority_class_benchmark([0, 0, 0])
    assert result["predicted_class"] == 0
    assert result["accuracy"] == 1.0
