"""Regression tests for duplicate-group bootstrap uncertainty."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from validation.performance import (
    PerformanceInputError,
    bootstrap_confidence_intervals,
    bootstrap_group_confidence_intervals,
)


def fixture():
    y = np.asarray([0, 0, 1, 1, 0, 1, 0, 1, 0, 1])
    probability = np.asarray([0.1, 0.2, 0.8, 0.9, 0.3, 0.7, 0.4, 0.6, 0.2, 0.8])
    groups = np.asarray(["a", "a", "b", "b", "c", "d", "d", "e", "e", "e"])
    return y, probability, groups


def test_group_bootstrap_is_reproducible_and_records_cluster_sampling():
    y, probability, groups = fixture()
    first = bootstrap_group_confidence_intervals(
        y, probability, groups, n_resamples=80, random_seed=11
    )
    second = bootstrap_group_confidence_intervals(
        y, probability, groups, n_resamples=80, random_seed=11
    )
    pd.testing.assert_frame_equal(first, second)
    assert set(first["metric"]) == {"roc_auc", "pr_auc", "ks", "brier_score"}
    assert first["sampling_unit"].eq("duplicate_group_id").all()
    assert first["group_count"].eq(5).all()
    assert first["validation_rows"].eq(10).all()
    assert first["resamples"].eq(80).all()
    assert first["lower"].le(first["upper"]).all()
    assert first["minimum_resample_rows"].min() >= 5
    assert first["maximum_resample_rows"].max() > first["minimum_resample_rows"].min()


def test_group_and_row_bootstrap_share_the_same_point_estimates():
    y, probability, groups = fixture()
    row = bootstrap_confidence_intervals(
        y, probability, n_resamples=80, random_seed=13
    )
    grouped = bootstrap_group_confidence_intervals(
        y, probability, groups, n_resamples=80, random_seed=13
    )
    pd.testing.assert_series_equal(
        row.set_index("metric")["estimate"].sort_index(),
        grouped.set_index("metric")["estimate"].sort_index(),
        check_names=False,
    )
    assert set(grouped["sampling_unit"]) == {"duplicate_group_id"}


def test_group_bootstrap_rejects_missing_misaligned_or_single_group_ids():
    y, probability, groups = fixture()
    with pytest.raises(PerformanceInputError, match="aligned"):
        bootstrap_group_confidence_intervals(y, probability, groups[:-1])
    missing = groups.astype(object)
    missing[0] = None
    with pytest.raises(PerformanceInputError, match="missing"):
        bootstrap_group_confidence_intervals(y, probability, missing)
    with pytest.raises(PerformanceInputError, match="at least two"):
        bootstrap_group_confidence_intervals(y, probability, ["one"] * len(y))


def test_group_bootstrap_rejects_blank_group_ids_and_bad_configuration():
    y, probability, groups = fixture()
    blank = groups.astype(object)
    blank[0] = " "
    with pytest.raises(PerformanceInputError, match="blank"):
        bootstrap_group_confidence_intervals(y, probability, blank)
    with pytest.raises(ValueError, match="n_resamples"):
        bootstrap_group_confidence_intervals(
            y, probability, groups, n_resamples=0
        )
