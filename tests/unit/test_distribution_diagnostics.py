"""Statistical diagnostics: reference anchoring, support and deterministic edge cases."""

import numpy as np
import pandas as pd
import pytest

from monitoring.distribution import build_distribution_diagnostics, jensen_shannon_divergence


def _compare(
    reference_continuous,
    current_continuous,
    reference_ordinal,
    current_ordinal,
    *,
    minimum=100,
):
    reference = pd.DataFrame(
        {
            "continuous": reference_continuous,
            "ordinal": reference_ordinal,
            "score": np.linspace(0.05, 0.95, len(reference_continuous)),
        }
    )
    current = pd.DataFrame(
        {
            "continuous": current_continuous,
            "ordinal": current_ordinal,
            "score": np.linspace(0.05, 0.95, len(current_continuous)),
        }
    )
    return build_distribution_diagnostics(
        reference,
        current,
        feature_columns=("continuous", "ordinal"),
        categorical_features=("ordinal",),
        score_column="score",
        minimum_reference_samples=minimum,
        minimum_current_samples=minimum,
        psi_bins=10,
        epsilon=1e-6,
        ks_method="auto",
        psi_thresholds={"amber": 0.10, "red": 0.25},
    )


def _item(records, feature, metric):
    return next(
        record for record in records
        if record["feature"] == feature and record["metric"] == metric
    )


def test_stable_distributions_have_zero_effect_size_diagnostics():
    continuous = np.linspace(-3.0, 3.0, 500)
    ordinal = np.tile([1, 2, 3, 4], 125)
    records = _compare(continuous, continuous.copy(), ordinal, ordinal.copy())

    assert _item(records, "continuous", "psi")["value"] == pytest.approx(0.0, abs=1e-12)
    ks = _item(records, "continuous", "ks_statistic")
    assert ks["value"] == pytest.approx(0.0)
    assert ks["p_value"] == pytest.approx(1.0)
    assert _item(records, "ordinal", "jensen_shannon_divergence")["value"] == pytest.approx(
        0.0, abs=1e-12
    )


def test_simulated_continuous_shift_is_visible_in_psi_and_ks():
    reference = np.random.default_rng(17).normal(0.0, 1.0, 2000)
    current = np.random.default_rng(18).normal(1.5, 1.0, 2000)
    ordinal = np.tile([1, 2, 3, 4], 500)
    records = _compare(reference, current, ordinal, ordinal.copy())

    assert _item(records, "continuous", "psi")["value"] > 0.25
    ks = _item(records, "continuous", "ks_statistic")
    assert ks["value"] > 0.3
    assert 0.0 <= ks["p_value"] <= 1.0
    assert ks["configuration"]["p_value_interpretation"] == (
        "descriptive_only_no_decision_threshold"
    )


def test_simulated_ordinal_composition_shift_is_visible_in_js_divergence():
    rng = np.random.default_rng(29)
    categories = np.asarray([1, 2, 3, 4])
    reference = rng.choice(categories, size=3000, p=[0.35, 0.48, 0.12, 0.05])
    current = rng.choice(categories, size=3000, p=[0.08, 0.72, 0.15, 0.05])
    continuous = np.linspace(0.0, 1.0, 3000)
    records = _compare(continuous, continuous.copy(), reference, current)

    js = _item(records, "ordinal", "jensen_shannon_divergence")
    assert js["value"] > 0.05
    assert js["configuration"]["category_domain"] == (
        "unique_reference_values_plus_unseen_bucket"
    )


def test_zero_frequency_reference_categories_and_unseen_values_are_safe():
    reference = np.asarray([1.0] * 100 + [2.0] * 100)
    current = np.asarray([1.0] * 100 + [3.0] * 100)
    divergence, unseen, unseen_count = jensen_shannon_divergence(
        reference,
        current,
        epsilon=1e-6,
    )

    assert np.isfinite(divergence)
    assert 0.0 < divergence <= 1.0
    assert unseen == [3.0]
    assert unseen_count == 100


def test_insufficient_sample_support_withholds_metrics():
    reference = np.arange(200, dtype=float)
    current = np.arange(50, dtype=float)
    ordinal = np.tile([1, 2], 100)
    current_ordinal = np.tile([1, 2], 25)
    records = _compare(reference, current, ordinal, current_ordinal, minimum=100)

    assert records
    assert all(
        item["status"] == "inconclusive_insufficient_sample_support"
        and item["value"] is None
        for item in records
    )
    assert all(item["reference_sample_size"] == 200 for item in records)
    assert all(item["current_sample_size"] == 50 for item in records)


def test_nonfinite_values_are_counted_and_excluded_from_effect_sizes():
    reference = np.linspace(0.0, 1.0, 300)
    current = np.concatenate(
        [reference, np.asarray([np.nan, np.inf, -np.inf])]
    )
    ordinal = np.tile([1, 2, 3], 100)
    current_ordinal = np.tile([1, 2, 3], 101)
    records = _compare(reference, current, ordinal, current_ordinal)

    metric = _item(records, "continuous", "ks_statistic")
    assert metric["status"] == "calculated_with_nonfinite_exclusions"
    assert metric["reference_sample_size"] == 300
    assert metric["current_sample_size"] == 300
    assert metric["current_missing_count"] == 1
    assert metric["current_infinite_count"] == 2
    assert np.isfinite(metric["value"])


def test_no_finite_current_values_are_inconclusive_not_a_numeric_psi():
    reference = np.arange(200, dtype=float)
    current = np.full(200, np.nan)
    ordinal = np.tile([1, 2], 100)
    records = _compare(reference, current, ordinal, ordinal.copy())

    expected = (
        ("continuous", "psi"),
        ("continuous", "ks_statistic"),
    )
    for feature, metric in expected:
        item = _item(records, feature, metric)
        assert item["value"] is None
        assert item["status"] == "inconclusive_no_finite_current_support"


def test_malformed_non_numeric_values_are_rejected():
    reference = np.arange(200, dtype=float)
    current = np.asarray([*range(199), "not-numeric"], dtype=object)
    ordinal = np.tile([1, 2], 100)

    with pytest.raises(ValueError, match="non-numeric observations"):
        _compare(reference, current, ordinal, ordinal.copy())


def test_repeated_runs_are_exactly_reproducible():
    rng = np.random.default_rng(39)
    reference_continuous = rng.normal(size=600)
    current_continuous = rng.normal(loc=0.4, size=600)
    reference_ordinal = rng.choice([1, 2, 3, 4], size=600)
    current_ordinal = rng.choice([1, 2, 3, 4, 5], size=600)

    first = _compare(
        reference_continuous,
        current_continuous,
        reference_ordinal,
        current_ordinal,
    )
    second = _compare(
        reference_continuous,
        current_continuous,
        reference_ordinal,
        current_ordinal,
    )
    assert first == second
