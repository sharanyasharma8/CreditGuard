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
    with pytest.raises(ValueError):
        population_stability_index([1, 2], [1, 2], bins=1)
    with pytest.raises(ValueError):
        population_stability_index([1, 2], [1, 2], epsilon=0)
