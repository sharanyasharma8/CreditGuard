"""Synthetic tests for model-specific CreditGuard feature preprocessing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
from sklearn.linear_model import LogisticRegression  # noqa: E402

from common.data_schemas import MODEL_FEATURE_COLUMNS  # noqa: E402
from development.data import create_data_splits, prepare_dataset  # noqa: E402
from development.features import (  # noqa: E402
    NUMERIC_FEATURE_COLUMNS,
    build_feature_pipeline,
    build_model_pipeline,
    build_preprocessor,
    transformed_feature_names,
)


def make_raw_frame(rows: int = 240) -> pd.DataFrame:
    """Return a source-shaped fixture with balanced classes and negative bills."""
    records: list[dict[str, int]] = []
    for i in range(rows):
        record = {
            "ID": i + 1,
            "LIMIT_BAL": 10_000 + (i % 100) * 1_000,
            "SEX": 1 + i % 2,
            "EDUCATION": 1 + (i % 3),
            "MARRIAGE": 1 + i % 3,
            "AGE": 21 + i % 45,
            "PAY_0": (i % 6) - 2,
            "PAY_2": ((i + 1) % 6) - 2,
            "PAY_3": ((i + 2) % 6) - 2,
            "PAY_4": ((i + 3) % 6) - 2,
            "PAY_5": ((i + 4) % 6) - 2,
            "PAY_6": ((i + 5) % 6) - 2,
            "default payment next month": int(i % 4 == 0),
        }
        for month in range(1, 7):
            record[f"BILL_AMT{month}"] = (
                -500 if i % 13 == 0 else 2_000 + i * month
            )
            record[f"PAY_AMT{month}"] = (
                -25 if i % 19 == 0 and month == 1 else 100 + i * month
            )
        records.append(record)
    return pd.DataFrame(records)


def get_splits(tmp_path: Path):
    """Create deterministic model-development splits from a synthetic fixture."""
    prepared = prepare_dataset(make_raw_frame())
    params = {
        "reproducibility": {"random_seed": 42},
        "split": {
            "train_size": 0.60,
            "validation_size": 0.20,
            "test_size": 0.20,
            "stratify": True,
            "save_indices": True,
        },
    }
    return create_data_splits(prepared, params=params, output_dir=tmp_path)


def test_logistic_regression_pipeline_scales_numeric_and_one_hot_encodes_education(
    tmp_path: Path,
) -> None:
    splits = get_splits(tmp_path)
    pipeline = build_model_pipeline(
        "logistic_regression",
        LogisticRegression(max_iter=200, random_state=42),
    )
    pipeline.fit(splits.X_train, splits.y_train)

    preprocessor = pipeline.named_steps["preprocessor"]
    assert tuple(preprocessor.transformers_[0][2]) == NUMERIC_FEATURE_COLUMNS
    encoder = preprocessor.named_transformers_["education"]
    assert encoder.handle_unknown == "ignore"
    names = transformed_feature_names(pipeline)
    assert any("EDUCATION" in name for name in names)
    assert len(names) > len(MODEL_FEATURE_COLUMNS) - 1


def test_logistic_preprocessor_is_fit_on_train_only_and_reused_for_validation(
    tmp_path: Path,
) -> None:
    splits = get_splits(tmp_path)
    pipeline = build_model_pipeline(
        "logistic_regression",
        LogisticRegression(max_iter=200, random_state=42),
    )
    pipeline.fit(splits.X_train, splits.y_train)
    preprocessor = pipeline.named_steps["preprocessor"]
    scaler_mean_before = preprocessor.named_transformers_["numeric"].mean_.copy()
    expected_mean = splits.X_train.loc[
        :, list(NUMERIC_FEATURE_COLUMNS)
    ].mean().to_numpy()
    np.testing.assert_allclose(scaler_mean_before, expected_mean)

    transformed_validation = preprocessor.transform(splits.X_validation)
    transformed_test = preprocessor.transform(splits.X_test)
    assert transformed_validation.shape[0] == len(splits.X_validation)
    assert transformed_test.shape[0] == len(splits.X_test)
    np.testing.assert_allclose(
        preprocessor.named_transformers_["numeric"].mean_, scaler_mean_before
    )


def test_unseen_education_category_is_ignored_after_fitting(tmp_path: Path) -> None:
    splits = get_splits(tmp_path)
    train = splits.X_train.loc[
        splits.X_train["EDUCATION"].isin([1, 2, 3])
    ].copy()
    validation = splits.X_validation.copy()
    validation.loc[validation.index[0], "EDUCATION"] = 4
    pipeline = build_model_pipeline(
        "logistic_regression",
        LogisticRegression(max_iter=200, random_state=42),
    )
    pipeline.fit(train, splits.y_train.loc[train.index])

    transformed = pipeline.named_steps["preprocessor"].transform(validation)
    assert transformed.shape[0] == len(validation)
    assert transformed.shape[1] == len(transformed_feature_names(pipeline))


def test_random_forest_and_xgboost_pipelines_pass_values_through_without_scaling(
    tmp_path: Path,
) -> None:
    splits = get_splits(tmp_path)
    for model_name in ("random_forest", "xgboost"):
        pipeline = build_feature_pipeline(model_name)
        transformed = pipeline.fit_transform(splits.X_train)
        assert transformed.shape == (
            len(splits.X_train),
            len(MODEL_FEATURE_COLUMNS),
        )
        expected = splits.X_train.loc[
            :, list(MODEL_FEATURE_COLUMNS)
        ].to_numpy()
        np.testing.assert_allclose(np.asarray(transformed), expected)


def test_feature_builder_rejects_unknown_models_and_missing_estimators() -> None:
    with pytest.raises(ValueError, match="Unknown model_name"):
        build_preprocessor("svm")
    with pytest.raises(ValueError, match="estimator"):
        build_model_pipeline("random_forest", None)


def test_feature_builder_uses_canonical_order_and_never_selects_sensitive_fields(
    tmp_path: Path,
) -> None:
    splits = get_splits(tmp_path)
    assert tuple(splits.X_train.columns) == MODEL_FEATURE_COLUMNS
    assert "ID" not in splits.X_train.columns
    assert "SEX" not in splits.X_train.columns
    assert "MARRIAGE" not in splits.X_train.columns

    pipeline = build_feature_pipeline("random_forest")
    transformed = pipeline.fit_transform(splits.X_train)
    assert transformed.shape[1] == len(MODEL_FEATURE_COLUMNS)
    assert tuple(
        pipeline.named_steps["preprocessor"].transformers_[0][2]
    ) == MODEL_FEATURE_COLUMNS


def test_negative_bill_and_payment_amounts_are_not_clipped_before_fit(
    tmp_path: Path,
) -> None:
    splits = get_splits(tmp_path)
    assert (splits.X_train["BILL_AMT1"] < 0).any()
    assert (splits.X_train["PAY_AMT1"] < 0).any()
    pipeline = build_feature_pipeline("random_forest")
    transformed = pipeline.fit_transform(splits.X_train)
    bill_position = MODEL_FEATURE_COLUMNS.index("BILL_AMT1")
    payment_position = MODEL_FEATURE_COLUMNS.index("PAY_AMT1")
    assert (np.asarray(transformed)[:, bill_position] < 0).any()
    assert (np.asarray(transformed)[:, payment_position] < 0).any()
