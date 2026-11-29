"""Tests for the independent operational PSI implementation."""

import numpy as np
import pytest

from monitoring.psi import population_stability_index


def test_psi_is_zero_for_identical_distributions() -> None:
    values = np.linspace(0.0, 1.0, 1000)
    assert population_stability_index(values, values) == pytest.approx(0.0, abs=1e-12)


def test_psi_detects_a_known_distribution_shift() -> None:
    reference = np.random.default_rng(4).normal(0.0, 1.0, 5000)
    current = np.random.default_rng(5).normal(2.0, 1.0, 5000)
    assert population_stability_index(reference, current) > 0.25


def test_psi_is_never_negative() -> None:
    rng = np.random.default_rng(42)
    for _ in range(50):
        reference = rng.normal(size=500)
        current = rng.normal(loc=rng.normal(), scale=rng.uniform(0.2, 2.0), size=500)
        assert population_stability_index(reference, current) >= 0.0


def test_psi_handles_discrete_and_constant_reference_values() -> None:
    assert population_stability_index([0, 0, 0, 1, 1, 1], [0, 0, 1, 1, 1, 1]) >= 0.0
    assert population_stability_index([5] * 100, [5] * 100) == pytest.approx(0.0, abs=1e-12)
    assert population_stability_index([5] * 100, [7] * 100) > 0.25


def test_psi_rejects_invalid_configuration() -> None:
    for bins in (1, 2.5, True):
        with pytest.raises(ValueError):
            population_stability_index([1, 2], [1, 2], bins=bins)
    for epsilon in (0, True, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            population_stability_index([1, 2], [1, 2], epsilon=epsilon)


def test_psi_handles_zero_frequency_bins_and_unseen_current_values() -> None:
    reference = [1, 1, 2, 2, 3, 3]
    current = [1, 1, 2, 4, 4, 4]
    first = population_stability_index(reference, current, bins=4)
    second = population_stability_index(reference, current, bins=4)
    assert np.isfinite(first)
    assert first > 0
    assert first == second



def test_psi_excludes_missing_and_infinite_observations() -> None:
    reference = np.asarray([1.0, 2.0, 3.0, 4.0])
    current = np.asarray([1.0, 2.0, 3.0, 4.0, np.nan, np.inf, -np.inf])
    assert population_stability_index(reference, current) == pytest.approx(
        0.0, abs=1e-12
    )


@pytest.mark.parametrize(
    "values",
    [
        [np.nan, np.inf, -np.inf],
        [],
    ],
)
def test_psi_rejects_distributions_without_finite_values(values) -> None:
    with pytest.raises(ValueError, match="no finite observations"):
        population_stability_index(values, [1.0, 2.0, 3.0])


def test_psi_rejects_malformed_non_numeric_values() -> None:
    with pytest.raises(ValueError, match="could not convert string to float"):
        population_stability_index([1.0, 2.0, 3.0], [1.0, "broken", 3.0])
