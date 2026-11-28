"""Synthetic tests for threshold-cost and candidate-ranking rules."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.development.calibrate import (
    UnregisteredCriteriaError,
    select_champion,
    select_cost_minimizing_threshold,
    threshold_cost_table,
)


def synthetic_authorization(monkeypatch):
    import development.calibration_security as security

    verified = {
        "hashes": {"dataset_sha256": "c" * 64},
        "model_metadata": {
            "logistic_regression": {
                "artifact_sha256": "d" * 64,
                "model_manifest_sha256": "e" * 64,
            }
        },
    }
    monkeypatch.setattr(
        security,
        "_validate_github_oidc_token",
        lambda _token: {"test_only": True},
    )
    monkeypatch.setattr(
        security,
        "_verify_fixed_handoff",
        lambda: (verified, "a" * 64, "b" * 64),
    )
    return security._authorize_calibration_runtime(
        "synthetic-unit-test-token"
    )["authorization"]
def test_expected_cost_uses_configured_fn_fp_ratio(monkeypatch):
    labels = np.array([1, 1, 0, 0])
    probs = np.array([0.2, 0.8, 0.7, 0.1])
    authorization = synthetic_authorization(monkeypatch)
    table = threshold_cost_table(
        labels,
        probs,
        thresholds=[0.5],
        false_negative_cost=5,
        false_positive_cost=1,
        authorization=authorization,
    )
    row = table.iloc[0]
    assert (row.fn, row.fp) == (1, 1)
    assert row.total_expected_cost == 6
    assert row.average_expected_cost == 1.5


def test_default_threshold_is_present_in_sweep(monkeypatch):
    labels = np.array([0, 0, 1, 1, 1, 0])
    probs = np.array([0.1, 0.4, 0.45, 0.6, 0.8, 0.9])
    authorization = synthetic_authorization(monkeypatch)
    table = threshold_cost_table(labels, probs, authorization=authorization)
    assert 0.5 in table.threshold.values
    assert set(np.round(table.threshold, 2)) == set(np.round(np.arange(0.1, 0.91, 0.1), 2))


def test_equal_cost_tie_prefers_nearest_half_then_higher(monkeypatch):
    table = pd.DataFrame(
        {
            "threshold": [0.2, 0.4, 0.6, 0.8],
            "average_expected_cost": [2, 1, 1, 2],
        }
    )
    authorization = synthetic_authorization(monkeypatch)
    assert select_cost_minimizing_threshold(table, authorization=authorization) == 0.6


def candidate_rows(slope=1.0):
    return pd.DataFrame(
        [
            {
                "model_name": "logistic_regression",
                "cv_log_loss": 0.4,
                "cv_roc_auc": 0.79,
                "validation_roc_auc": 0.797,
                "calibration_method": "platt",
                "calibration_log_loss": 0.4,
                "calibration_brier_score": 0.2,
                "calibration_slope": slope,
                "calibration_intercept": 0.0,
            },
            {
                "model_name": "random_forest",
                "cv_log_loss": 0.3,
                "cv_roc_auc": 0.81,
                "validation_roc_auc": 0.802,
                "calibration_method": "isotonic",
                "calibration_log_loss": 0.3,
                "calibration_brier_score": 0.19,
                "calibration_slope": slope,
                "calibration_intercept": 0.0,
            },
            {
                "model_name": "xgboost",
                "cv_log_loss": 0.25,
                "cv_roc_auc": 0.82,
                "validation_roc_auc": 0.805,
                "calibration_method": "platt",
                "calibration_log_loss": 0.25,
                "calibration_brier_score": 0.18,
                "calibration_slope": slope,
                "calibration_intercept": 0.0,
            },
        ]
    )


def registered_criteria():
    return {
        "status": "registered",
        "selection": {
            "roc_auc_tolerance": 0.005,
            "simplicity_order": [
                "logistic_regression",
                "random_forest",
                "xgboost",
            ],
            "calibration_slope": {"minimum": 0.9, "maximum": 1.1},
        },
    }


def test_draft_criteria_block_candidate_ranking(monkeypatch):
    authorization = synthetic_authorization(monkeypatch)
    with pytest.raises(UnregisteredCriteriaError):
        select_champion(candidate_rows(), {"status": "draft"}, authorization=authorization)


def test_simplest_eligible_development_candidate_is_preferred(monkeypatch):
    authorization = synthetic_authorization(monkeypatch)
    winner, ranking = select_champion(
        candidate_rows(), registered_criteria(), authorization=authorization
    )
    assert winner == "random_forest"
    outcome = ranking.loc[
        ranking.model_name == "random_forest", "selection_outcome"
    ].iloc[0]
    assert outcome == "Preferred development candidate; independent review required"


def test_no_candidate_is_preferred_when_calibration_slope_is_outside_range(monkeypatch):
    authorization = synthetic_authorization(monkeypatch)
    winner, ranking = select_champion(
        candidate_rows(slope=1.2),
        registered_criteria(),
        authorization=authorization,
    )
    assert winner is None
    assert not ranking.eligible.any()
    assert ranking.selection_outcome.eq("No eligible development candidate").all()


def test_checked_in_criteria_match_registered_data_engineering_policy(monkeypatch):
    project_root = Path(__file__).resolve().parents[2]
    criteria_path = project_root / "config" / "validation_criteria.yaml"
    criteria = yaml.safe_load(criteria_path.read_text(encoding="utf-8"))

    assert criteria["status"] == "registered"
    assert criteria["selection"]["primary_cv_metric"] == "neg_log_loss"
    assert criteria["selection"]["secondary_metric"] == "roc_auc"
    assert criteria["selection"]["roc_auc_tolerance"] == 0.005
    assert criteria["selection"]["simplicity_order"] == [
        "logistic_regression",
        "random_forest",
        "xgboost",
    ]
    assert criteria["selection"]["calibration_slope"] == {
        "data_split": "validation",
        "minimum": 0.9,
        "maximum": 1.1,
    }
    assert criteria["acceptance"]["minimum_test_roc_auc"] is None
    assert criteria["acceptance"]["maximum_train_test_auc_gap"] is None
    assert criteria["acceptance"]["maximum_subgroup_tpr_gap"] is None
    assert "choose the simplest model in simplicity_order" in criteria["selection"][
        "champion_rule"
    ]
    authorization = synthetic_authorization(monkeypatch)
    winner, ranking = select_champion(candidate_rows(), criteria, authorization=authorization)
    assert winner == "random_forest"
    assert ranking.loc[ranking["model_name"] == winner, "eligible"].item()


def test_default_threshold_cost_sweep_keeps_registered_fn_fp_costs(monkeypatch):
    labels = np.array([1, 1, 0, 0, 1, 0])
    probabilities = np.array([0.15, 0.45, 0.55, 0.85, 0.75, 0.25])
    authorization = synthetic_authorization(monkeypatch)
    table = threshold_cost_table(labels, probabilities, authorization=authorization)

    assert table["threshold"].tolist() == pytest.approx(
        np.round(np.arange(0.1, 1.0, 0.1), 2).tolist()
    )
    for row in table.itertuples(index=False):
        assert row.total_expected_cost == pytest.approx(5 * row.fn + row.fp)
        assert row.average_expected_cost == pytest.approx(row.total_expected_cost / len(labels))
