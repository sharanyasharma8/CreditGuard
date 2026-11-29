"""Independent operational Population Stability Index implementation."""

from __future__ import annotations

import numpy as np


def _finite_values(values: object, label: str) -> np.ndarray:
    """Return a finite one-dimensional float array."""
    array = np.asarray(values, dtype=float).reshape(-1)
    array = array[np.isfinite(array)]
    if array.size == 0:
        raise ValueError(f"{label} distribution contains no finite observations.")
    return array


def _bin_edges(reference: np.ndarray, bins: int) -> np.ndarray:
    """Build reference quantile edges, handling discrete and constant features."""
    quantiles = np.unique(np.quantile(reference, np.linspace(0.0, 1.0, bins + 1)))
    if quantiles.size == 1:
        value = float(quantiles[0])
        delta = max(abs(value) * 1e-6, 1e-6)
        return np.asarray([-np.inf, value - delta, value + delta, np.inf])
    if quantiles.size == 2:
        midpoint = (float(quantiles[0]) + float(quantiles[1])) / 2.0
        return np.asarray([-np.inf, midpoint, np.inf])
    return np.concatenate(([-np.inf], quantiles[1:-1], [np.inf]))


def _proportions(values: np.ndarray, edges: np.ndarray, epsilon: float) -> np.ndarray:
    """Count values in shared bins and apply a small additive smoothing term."""
    bin_count = len(edges) - 1
    indices = np.digitize(values, edges[1:-1], right=False)
    counts = np.bincount(indices, minlength=bin_count).astype(float)
    return (counts + epsilon) / (values.size + epsilon * bin_count)


def population_stability_index(
    reference: object,
    current: object,
    *,
    bins: int = 10,
    epsilon: float = 1e-6,
) -> float:
    """Calculate non-negative PSI using up to ten reference quantile bins.

    Missing and non-finite observations are excluded from the distribution
    calculation and should be monitored separately as data-quality events.
    """
    if isinstance(bins, bool) or not isinstance(bins, (int, np.integer)) or bins < 2:
        raise ValueError("bins must be an integer of at least 2.")
    if isinstance(epsilon, bool) or not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be a finite positive number.")
    reference_values = _finite_values(reference, "Reference")
    current_values = _finite_values(current, "Current")
    edges = _bin_edges(reference_values, bins)
    expected = _proportions(reference_values, edges, epsilon)
    actual = _proportions(current_values, edges, epsilon)
    contributions = (actual - expected) * np.log(actual / expected)
    value = float(np.sum(contributions))
    return max(value, 0.0)
