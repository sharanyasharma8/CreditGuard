"""Regression tests for the isolated feature-engineering challenger."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

pytest.importorskip("sklearn")

from challenges.feature_engineering import (  # noqa: E402
    BASE_FEATURE_COLUMNS,
    DELAY_COUNT,
    FINAL_CHALLENGER_FEATURES,
    MAX_DELAY,
    MEAN_UTILISATION,
    PAYMENT_SD,
    RECENCY_CONTRAST,
    FeatureEngineeringError,
    FeatureEngineeringTransformer,
    build_engineered_features,
    build_logistic_pipeline,
)
from scripts.run_feature_engineering_challenge import (  # noqa: E402
    _rank_tie_groups,
    _weighted_average_precision,
    _weighted_roc_auc,
    paired_group_bootstrap,
)


def source_frame(rows: int = 12) -> pd.DataFrame:
    """Return a source-shaped fixture containing documented and unusual codes."""
    records: list[dict[str, float]] = []
    for row in range(rows):
        item: dict[str, float] = {
            "LIMIT_BAL": 10_000.0 + row * 1_000,
            "EDUCATION": float(1 + row % 4),
            "AGE": float(22 + row),
            "PAY_1": float([0, -2, -1, 1, 2, 3][row % 6]),
            "PAY_2": float([0, -2, -1, 2, 1, 0][row % 6]),
            "PAY_3": 0.0,
            "PAY_4": -1.0,
            "PAY_5": -2.0,
            "PAY_6": 0.0,
        }
        for month in range(1, 7):
            item[f"BILL_AMT{month}"] = -500.0 if row == 0 and month == 1 else 100.0 * row
            item[f"PAY_AMT{month}"] = -10.0 if row == 0 and month == 1 else 100.0 * row
        records.append(item)
    return pd.DataFrame(records, columns=BASE_FEATURE_COLUMNS)


def test_transformer_preserves_21_feature_prefix_and_adds_only_requested_features() -> None:
    frame = source_frame()
    original = frame.copy(deep=True)
    transformer = FeatureEngineeringTransformer(FINAL_CHALLENGER_FEATURES)
    transformed = transformer.fit_transform(frame)
    assert tuple(transformed.columns[:21]) == BASE_FEATURE_COLUMNS
    assert tuple(transformed.columns[21:]) == FINAL_CHALLENGER_FEATURES
    pd.testing.assert_frame_equal(frame, original)
    assert len(transformed.columns) == 23


def test_documented_delay_summaries_do_not_recode_minus_two_or_zero() -> None:
    frame = source_frame()
    engineered = build_engineered_features(frame)
    assert engineered.loc[0, DELAY_COUNT] == 0
    assert engineered.loc[0, MAX_DELAY] == 0
    assert frame.loc[
        0, ["PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
    ].tolist() == [0, 0, 0, -1, -2, 0]
    assert engineered.loc[3, DELAY_COUNT] == 2
    assert engineered.loc[3, MAX_DELAY] == 2
    assert engineered.loc[3, RECENCY_CONTRAST] == 2


def test_negative_bill_values_produce_negative_utilisation_without_clipping() -> None:
    frame = source_frame()
    engineered = build_engineered_features(frame)
    expected = frame.loc[0, "BILL_AMT1"] / frame.loc[0, "LIMIT_BAL"]
    assert expected < 0
    assert engineered.loc[0, MEAN_UTILISATION] < 0


def test_zero_limit_missing_values_and_unknown_repayment_codes_fail_closed() -> None:
    frame = source_frame()
    zero_limit = frame.copy()
    zero_limit.loc[0, "LIMIT_BAL"] = 0
    with pytest.raises(FeatureEngineeringError, match="strictly positive"):
        build_engineered_features(zero_limit)

    missing = frame.copy()
    missing.loc[0, "BILL_AMT1"] = np.nan
    with pytest.raises(FeatureEngineeringError, match="non-finite"):
        build_engineered_features(missing)

    unknown_code = frame.copy()
    unknown_code.loc[0, "PAY_1"] = 10
    with pytest.raises(FeatureEngineeringError, match="Unexpected repayment codes"):
        build_engineered_features(unknown_code)

    invalid_education = frame.copy()
    invalid_education.loc[0, "EDUCATION"] = 99
    with pytest.raises(FeatureEngineeringError, match="Unexpected prepared EDUCATION"):
        build_engineered_features(invalid_education)


def test_signed_payment_log_preserves_negative_and_zero_edge_values() -> None:
    frame = source_frame()
    frame.loc[1, [f"PAY_AMT{month}" for month in range(1, 7)]] = 0
    engineered = build_engineered_features(frame)
    assert np.isfinite(engineered[PAYMENT_SD]).all()
    assert engineered.loc[0, "mean_signed_log_previous_payment"] < 0
    assert engineered.loc[1, "mean_signed_log_previous_payment"] == 0


def test_pipeline_is_cloneable_and_preprocessing_is_fit_on_training_fold_only() -> None:
    frame = source_frame(40)
    labels = pd.Series(np.tile([0, 1], 20), index=frame.index)
    train = frame.iloc[:30].copy()
    y_train = labels.iloc[:30]
    validation = frame.iloc[30:].copy()
    validation.loc[30:, "BILL_AMT1"] = 10_000_000
    pipeline = clone(build_logistic_pipeline(FINAL_CHALLENGER_FEATURES))
    pipeline.fit(train, y_train)
    numeric_columns = [
        column for column in pipeline.named_steps["preprocessor"].transformers_[0][2]
    ]
    fitted_mean = pipeline.named_steps["preprocessor"].named_transformers_["numeric"].mean_
    expected = (
        pipeline.named_steps["feature_engineering"]
        .transform(train)[numeric_columns]
        .mean()
        .to_numpy()
    )
    np.testing.assert_allclose(fitted_mean, expected)
    before = fitted_mean.copy()
    pipeline.predict_proba(validation)
    np.testing.assert_allclose(
        pipeline.named_steps["preprocessor"].named_transformers_["numeric"].mean_, before
    )
    assert np.isfinite(pipeline.predict_proba(validation)).all()


def test_sensitive_columns_and_identifier_are_not_accepted_as_model_features() -> None:
    frame = source_frame()
    with pytest.raises(FeatureEngineeringError, match="exact original 21 columns"):
        build_engineered_features(frame.assign(SEX=1))
    with pytest.raises(FeatureEngineeringError, match="exact original 21 columns"):
        build_engineered_features(frame.assign(ID=np.arange(len(frame))))


def test_paired_group_bootstrap_is_reproducible_and_cluster_aware() -> None:
    rng = np.random.default_rng(24)
    n = 300
    y = pd.Series(np.tile([0, 1], n // 2), index=pd.Index([f"row-{i}" for i in range(n)]))
    baseline = np.clip(0.45 + rng.normal(0, 0.25, n), 0.01, 0.99)
    challenger = np.clip(baseline + 0.12 * (2 * y.to_numpy() - 1), 0.01, 0.99)
    groups = pd.Series([f"g-{i // 2}" for i in range(n)], index=y.index)
    first = paired_group_bootstrap(y, baseline, challenger, groups, n_resamples=100, random_seed=42)
    second = paired_group_bootstrap(
        y, baseline, challenger, groups, n_resamples=100, random_seed=42
    )
    assert first == second
    assert first["sampling_unit"] == "duplicate_group_id"
    assert first["valid_resamples"] == 100
    assert first["differences"]["roc_auc"]["ci_2_5"] > 0


def test_weighted_rank_metrics_match_sklearn_for_tied_scores() -> None:
    from sklearn.metrics import average_precision_score, roc_auc_score

    y = np.asarray([0, 1, 0, 1, 1, 0, 1, 0], dtype=int)
    probability = np.asarray([0.2, 0.8, 0.2, 0.8, 0.5, 0.5, 0.8, 0.2])
    weights = np.asarray([1, 2, 0, 3, 2, 1, 1, 2], dtype=float)
    roc_order, roc_ties, roc_groups = _rank_tie_groups(
        probability, descending=False
    )
    pr_order, pr_ties, pr_groups = _rank_tie_groups(
        probability, descending=True
    )
    actual_auc = _weighted_roc_auc(
        y, weights, roc_order, roc_ties, roc_groups
    )
    actual_ap = _weighted_average_precision(
        y, weights, pr_order, pr_ties, pr_groups
    )
    assert actual_auc == pytest.approx(
        roc_auc_score(y, probability, sample_weight=weights), abs=1e-12
    )
    assert actual_ap == pytest.approx(
        average_precision_score(y, probability, sample_weight=weights), abs=1e-12
    )
