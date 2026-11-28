import numpy as np
import pandas as pd

from scripts.run_validation_group_type_challenge import (
    classify_group_sizes,
    compute_metrics,
    group_bootstrap_difference,
)


def test_classify_group_sizes_keeps_singletons_and_pairs_distinct():
    values = pd.Series([1, 2, 2, 3], index=["a", "b", "c", "d"])
    result = classify_group_sizes(values)
    assert result.to_dict() == {
        "a": "singleton",
        "b": "repeated_pair",
        "c": "repeated_pair",
        "d": "other_repeated",
    }


def test_metrics_are_threshold_free_and_return_null_auc_for_single_class():
    result = compute_metrics(np.array([0, 1]), np.array([0.2, 0.8]))
    assert result["roc_auc"] == 1.0
    assert result["average_precision"] == 1.0
    assert result["log_loss"] is not None
    assert result["brier_score"] is not None

    one_class = compute_metrics(np.array([0, 0]), np.array([0.1, 0.3]))
    assert one_class["roc_auc"] is None
    assert one_class["average_precision"] is None
    assert one_class["log_loss"] is not None


def test_group_bootstrap_resamples_whole_pairs_and_is_reproducible():
    group_ids = np.array(["s1", "s2", "s3", "s4", "p1", "p1", "p2", "p2"])
    group_types = pd.Series(
        ["singleton", "singleton", "singleton", "singleton", "repeated_pair", "repeated_pair"],
        index=["s1", "s2", "s3", "s4", "p1", "p2"],
    )
    y = np.array([0, 0, 1, 1, 0, 1, 0, 1])
    p = np.array([0.1, 0.3, 0.7, 0.9, 0.2, 0.2, 0.8, 0.8])

    first = group_bootstrap_difference(y, p, group_ids, group_types, n_resamples=100, seed=42)
    second = group_bootstrap_difference(y, p, group_ids, group_types, n_resamples=100, seed=42)
    assert first == second
    assert first["brier_score"]["valid_resamples"] == 100
    assert first["brier_score"]["lower_95"] is not None
    assert first["brier_score"]["upper_95"] is not None
