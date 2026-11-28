"""Independent population-stability calculations for validation and monitoring analysis."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np


class DriftInputError(ValueError):
    """Raised when reference or comparison values cannot be evaluated."""


def population_stability_index(
    reference: Sequence[float],
    comparison: Sequence[float],
    *,
    n_bins: int = 10,
    epsilon: float = 1e-6,
) -> float:
    """Calculate PSI using quantile cut-points derived only from reference observations."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(comparison, dtype=float)
    if ref.ndim != 1 or cur.ndim != 1 or len(ref) == 0 or len(cur) == 0:
        raise DriftInputError("Reference and comparison must be non-empty one-dimensional arrays.")
    if not np.isfinite(ref).all() or not np.isfinite(cur).all():
        raise DriftInputError("PSI inputs must contain only finite values.")
    if n_bins < 2 or not 0 < epsilon < 0.1:
        raise ValueError("n_bins must be at least 2 and epsilon must be in (0, 0.1).")
    quantiles = np.linspace(0, 1, n_bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 2:
        return 0.0 if np.array_equal(ref, cur) else float("nan")
    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    ref_share = np.maximum(ref_counts / len(ref), epsilon)
    cur_share = np.maximum(cur_counts / len(cur), epsilon)
    ref_share = ref_share / ref_share.sum()
    cur_share = cur_share / cur_share.sum()
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def psi_interpretation(value: float) -> str:
    """Apply the conventional CreditGuard interpretation bands (not legal thresholds)."""
    if not np.isfinite(value) or value < 0:
        return "not_interpretable"
    if value < 0.1:
        return "stable"
    if value <= 0.25:
        return "investigate"
    return "significant_shift"
