"""Synthetic tests for CreditGuard threshold and champion rules."""
import numpy as np
import pandas as pd
import pytest

from src.development.calibrate import (
    UnregisteredCriteriaError,
    select_champion,
    select_cost_minimizing_threshold,
    threshold_cost_table,
)


def test_expected_cost_uses_five_to_one_fn_fp_ratio():
    y=np.array([1,1,0,0])
    p=np.array([.2,.8,.7,.1])
    table=threshold_cost_table(y,p,thresholds=[.5],false_negative_cost=5,false_positive_cost=1)
    row=table.iloc[0]
    assert (row.fn,row.fp)==(1,1)
    assert row.total_expected_cost==6
    assert row.average_expected_cost==1.5

def test_default_half_threshold_can_be_compared_with_selected():
    y=np.array([0,0,1,1,1,0])
    p=np.array([.1,.4,.45,.6,.8,.9])
    table=threshold_cost_table(y,p)
    assert .5 in table.threshold.values
    assert set(np.round(table.threshold,1))==set(np.round(np.arange(.1,1,.1),1))

def test_equal_cost_tie_prefers_nearest_half_then_higher():
    table=pd.DataFrame({"threshold":[.2,.4,.6,.8],"average_expected_cost":[2,1,1,2]})
    assert select_cost_minimizing_threshold(table)==.6

def candidates(auc_lr=.797, auc_rf=.802, auc_xgb=.805, slope=1.0):
    return pd.DataFrame([
        {"model_name":"logistic_regression","cv_neg_log_loss":.4,"cv_roc_auc":.79,
         "validation_roc_auc":auc_lr,"calibration_method":"platt","calibration_log_loss":.4,
         "calibration_brier_score":.2,"calibration_slope":slope,"calibration_intercept":0},
        {"model_name":"random_forest","cv_neg_log_loss":.3,"cv_roc_auc":.81,
         "validation_roc_auc":auc_rf,"calibration_method":"isotonic","calibration_log_loss":.3,
         "calibration_brier_score":.19,"calibration_slope":slope,"calibration_intercept":0},
        {"model_name":"xgboost","cv_neg_log_loss":.25,"cv_roc_auc":.82,
         "validation_roc_auc":auc_xgb,"calibration_method":"platt","calibration_log_loss":.25,
         "calibration_brier_score":.18,"calibration_slope":slope,"calibration_intercept":0},
    ])

def criteria(status="registered"):
    return {"status":status,"selection":{"roc_auc_tolerance":.005,
            "calibration_slope":{"minimum":.9,"maximum":1.1}}}

def test_draft_criteria_blocks_champion_selection():
    with pytest.raises(UnregisteredCriteriaError):
        select_champion(candidates(),criteria("draft"))

def test_simplest_eligible_model_selected_within_auc_margin():
    winner,scored=select_champion(candidates(),criteria())
    assert winner=="random_forest"
    outcome = scored.loc[
        scored.model_name == "random_forest", "selection_outcome"
    ].iloc[0]
    assert outcome == "Selected champion"

def test_no_candidate_eligible_is_reported_without_weakening_criteria():
    winner,scored=select_champion(candidates(slope=1.2),criteria())
    assert winner is None
    assert not scored.eligible.any()
    assert scored.selection_outcome.eq("No eligible champion").all()
