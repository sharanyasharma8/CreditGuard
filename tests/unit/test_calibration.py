"""Synthetic tests for validation calibration and threshold selection."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest

from development.calibrate import (
    CalibrationTradeoffError,
    IsotonicCalibrator,
    PlattCalibrator,
    calibration_metrics,
    choose_calibration_method,
    cross_fit_calibration,
    run_calibration_workflow,
    select_cost_minimizing_threshold,
    sha256_file,
    threshold_cost_table,
)
from development.calibration_contract import (
    CalibrationInputError,
    validate_prediction_artifact,
)


def make_data(seed=4, groups=120):
    rng = np.random.default_rng(seed)
    group_labels = np.tile([0, 1], groups // 2)
    labels = np.repeat(group_labels, 2)
    probabilities = np.clip(rng.beta(2, 5, len(labels)), 0.01, 0.99)
    group_ids = np.repeat(np.arange(groups), 2)
    row_keys = np.asarray([f"uci-{value:06d}" for value in range(1000, 1000 + len(labels))])
    label_evidence = pd.DataFrame(
        {
            "row_key": row_keys,
            "target": labels,
        }
    )
    return labels, probabilities, group_ids, row_keys, label_evidence


def expected_hashes():
    return {
        "dataset_sha256": "1" * 64,
        "training_split_sha256": "2" * 64,
        "validation_split_sha256": "3" * 64,
        "validation_labels_sha256": "4" * 64,
        "split_manifest_sha256": "5" * 64,
        "validation_predictions_sha256": "6" * 64,
    }


def prediction_fixture():
    labels, probabilities, groups, row_keys, label_evidence = make_data(groups=100)
    hashes = expected_hashes()
    model_metadata = {}
    frames = []
    for model_name, offset, manifest_hash in (
        ("logistic_regression", 0.0, "a" * 64),
        ("random_forest", 0.01, "b" * 64),
    ):
        model_path = f"/synthetic/{model_name}.joblib"
        model_metadata[model_name] = {
            "artifact_path": model_path,
            "artifact_sha256": "c" * 64,
            "model_manifest_sha256": manifest_hash,
            "model_version": "synthetic-fixture",
            "training_model_identifier": f"fixture-{model_name}",
            "feature_names_and_order": ["feature_a", "feature_b"],
            "source_git_commit": "d" * 40,
        }
        frame = pd.DataFrame(
            {
                "model_name": model_name,
                "row_key": row_keys,
                "target_label": labels,
                "raw_probability": np.clip(probabilities + offset, 0.001, 0.999),
                "validation_position": np.arange(len(labels)),
                **{
                    name: hashes[name]
                    for name in (
                        "dataset_sha256",
                        "training_split_sha256",
                        "validation_split_sha256",
                    )
                },
            }
        )
        frames.append(frame)
    return (
        pd.concat(frames, ignore_index=True),
        label_evidence,
        groups,
        row_keys,
        model_metadata,
        hashes,
    )


def test_validation_prediction_rows_align_by_key_not_file_order():
    frame, labels, groups, row_keys, metadata, hashes = prediction_fixture()
    shuffled_predictions = frame.sample(frac=1, random_state=17).reset_index(drop=True)
    shuffled_labels = labels.sample(frac=1, random_state=91).reset_index(drop=True)

    result = validate_prediction_artifact(
        shuffled_predictions,
        shuffled_labels,
        row_keys,
        groups,
        hashes,
        metadata,
    )

    assert result.groupby("model_name").size().eq(len(row_keys)).all()
    for _, candidate in result.groupby("model_name"):
        assert candidate["row_key"].tolist() == row_keys.tolist()
        assert candidate["validation_position"].tolist() == list(range(len(row_keys)))
        canonical_labels = dict(zip(labels["row_key"], labels["target"], strict=True))
        expected = np.asarray([canonical_labels[key] for key in row_keys])
        np.testing.assert_array_equal(candidate["target_label"], expected)


def test_prediction_schema_rejects_legacy_probability_field():
    frame, labels, groups, row_keys, metadata, hashes = prediction_fixture()
    frame = frame.rename(columns={"raw_probability": "probability_raw"})
    with pytest.raises(CalibrationInputError, match="raw_probability"):
        validate_prediction_artifact(frame, labels, row_keys, groups, hashes, metadata)


def test_missing_prediction_row_is_rejected():
    frame, labels, groups, row_keys, metadata, hashes = prediction_fixture()
    frame = frame.loc[
        ~(
            (frame["model_name"] == "logistic_regression")
            & (frame["validation_position"] == 0)
        )
    ]
    with pytest.raises(CalibrationInputError, match="missing or unexpected"):
        validate_prediction_artifact(frame, labels, row_keys, groups, hashes, metadata)


def test_duplicate_prediction_row_key_is_rejected():
    frame, labels, groups, row_keys, metadata, hashes = prediction_fixture()
    frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    with pytest.raises(CalibrationInputError, match="duplicate validation row keys"):
        validate_prediction_artifact(frame, labels, row_keys, groups, hashes, metadata)


def test_unexpected_prediction_row_key_is_rejected():
    frame, labels, groups, row_keys, metadata, hashes = prediction_fixture()
    frame.loc[0, "row_key"] = -100
    with pytest.raises(CalibrationInputError, match="missing or unexpected"):
        validate_prediction_artifact(frame, labels, row_keys, groups, hashes, metadata)


def test_prediction_position_must_match_row_key():
    frame, labels, groups, row_keys, metadata, hashes = prediction_fixture()
    mask = (
        (frame["model_name"] == "logistic_regression")
        & (frame["validation_position"] == 2)
    )
    frame.loc[mask, "validation_position"] = 3
    with pytest.raises(CalibrationInputError, match="duplicate validation positions"):
        validate_prediction_artifact(frame, labels, row_keys, groups, hashes, metadata)


def test_candidate_label_must_match_canonical_row_label():
    frame, labels, groups, row_keys, metadata, hashes = prediction_fixture()
    mask = (
        (frame["model_name"] == "random_forest")
        & (frame["row_key"] == row_keys[4])
    )
    frame.loc[mask, "target_label"] = 1 - frame.loc[mask, "target_label"]
    with pytest.raises(CalibrationInputError, match="canonical validation_labels.csv"):
        validate_prediction_artifact(frame, labels, row_keys, groups, hashes, metadata)


def test_canonical_label_file_is_checked_for_each_row_key():
    frame, labels, groups, row_keys, metadata, hashes = prediction_fixture()
    labels.loc[labels["row_key"] == row_keys[5], "target"] = (
        1 - labels.loc[labels["row_key"] == row_keys[5], "target"]
    )
    with pytest.raises(CalibrationInputError, match="canonical validation_labels.csv"):
        validate_prediction_artifact(frame, labels, row_keys, groups, hashes, metadata)


def test_training_source_index_in_row_key_column_maps_to_canonical_row_key():
    frame, labels, groups, row_keys, metadata, hashes = prediction_fixture()
    source_indices = np.arange(4000, 4000 + len(row_keys))
    source_to_canonical = dict(zip(source_indices, row_keys, strict=True))
    frame["row_key"] = frame["row_key"].map(
        {row_key: source_index for source_index, row_key in source_to_canonical.items()}
    )
    shuffled = frame.sample(frac=1, random_state=12).reset_index(drop=True)
    result = validate_prediction_artifact(
        shuffled,
        labels.sample(frac=1, random_state=13).reset_index(drop=True),
        row_keys,
        groups,
        hashes,
        metadata,
        source_row_key_map=source_to_canonical,
    )
    assert set(result["row_key"]) == set(row_keys)
    for _, candidate in result.groupby("model_name"):
        assert candidate["row_key"].tolist() == row_keys.tolist()


def test_mixed_source_and_canonical_row_keys_are_rejected():
    frame, labels, groups, row_keys, metadata, hashes = prediction_fixture()
    source_indices = np.arange(4000, 4000 + len(row_keys))
    source_to_canonical = dict(zip(source_indices, row_keys, strict=True))
    reverse = {row_key: source_index for source_index, row_key in source_to_canonical.items()}
    frame.loc[frame.index[0], "row_key"] = reverse[row_keys[0]]
    with pytest.raises(CalibrationInputError, match="missing, unexpected or mixed"):
        validate_prediction_artifact(
            frame,
            labels,
            row_keys,
            groups,
            hashes,
            metadata,
            source_row_key_map=source_to_canonical,
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("raw_probability", np.nan),
        ("raw_probability", 1.01),
        ("raw_probability", -0.01),
        ("dataset_sha256", "wrong"),
        ("training_split_sha256", "wrong"),
        ("validation_split_sha256", "wrong"),
    ],
)
def test_invalid_probability_or_provenance_hash_is_rejected(field, value):
    frame, labels, groups, row_keys, metadata, hashes = prediction_fixture()
    frame.loc[0, field] = value
    with pytest.raises(CalibrationInputError):
        validate_prediction_artifact(frame, labels, row_keys, groups, hashes, metadata)


def test_non_validation_predictions_are_rejected():
    frame, labels, groups, row_keys, metadata, hashes = prediction_fixture()
    frame["split"] = "test"
    with pytest.raises(CalibrationInputError, match="non-validation"):
        validate_prediction_artifact(frame, labels, row_keys, groups, hashes, metadata)


def test_platt_and_isotonic_emit_valid_probabilities():
    labels, probabilities, _, _, _ = make_data()
    for method in ("platt", "isotonic"):
        model = (
            PlattCalibrator().fit(probabilities, labels)
            if method == "platt"
            else IsotonicCalibrator().fit(probabilities, labels)
        )
        output = model.predict(np.array([0.0, 0.2, 0.7, 1.0]))
        assert np.all((output >= 0) & (output <= 1))
        assert len(output) == 4


def test_calibration_metrics_include_required_diagnostics():
    labels = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.4, 0.6, 0.9])
    result = calibration_metrics(labels, probabilities)
    assert result["log_loss"] == pytest.approx(
        -np.mean(np.log([0.9, 0.6, 0.6, 0.9]))
    )
    assert result["brier_score"] == pytest.approx(np.mean((labels - probabilities) ** 2))
    assert "roc_auc" in result
    assert "calibration_intercept" in result
    assert "calibration_slope" in result
    assert "expected_calibration_error" in result


def test_group_crossfit_keeps_each_duplicate_group_in_one_fold():
    labels, probabilities, groups, row_keys, _ = make_data()
    oof, metrics, final_models, diagnostics = cross_fit_calibration(
        labels,
        probabilities,
        groups,
        row_keys=row_keys,
        n_splits=5,
        random_state=42,
    )
    assert oof["fold"].between(1, 5).all()
    assert oof.groupby("duplicate_group_id")["fold"].nunique().eq(1).all()
    assert oof["row_key"].tolist() == row_keys.tolist()
    assert set(metrics["method"]) == {"raw", "platt", "isotonic"}
    assert metrics.loc[metrics["method"] == "raw", "metric_scope"].eq(
        "held_out_validation"
    ).all()
    assert metrics.loc[metrics["method"] != "raw", "metric_scope"].eq(
        "group_out_of_fold_validation"
    ).all()
    assert diagnostics["final_fit_rows"] == len(labels)
    assert set(final_models) == {"platt", "isotonic"}


def test_group_crossfit_is_reproducible():
    labels, probabilities, groups, row_keys, _ = make_data()
    first = cross_fit_calibration(labels, probabilities, groups, row_keys=row_keys)
    second = cross_fit_calibration(labels, probabilities, groups, row_keys=row_keys)
    pd.testing.assert_frame_equal(first[0], second[0])
    pd.testing.assert_frame_equal(first[1], second[1])


def test_group_with_inconsistent_labels_is_rejected():
    labels, probabilities, groups, row_keys, _ = make_data()
    labels[1] = 1 - labels[1]
    with pytest.raises(CalibrationInputError, match="inconsistent target labels"):
        cross_fit_calibration(labels, probabilities, groups, row_keys=row_keys)


def test_group_folds_require_enough_independent_groups_per_class():
    labels = np.array([0, 0, 1, 1, 0, 0, 1, 1])
    probabilities = np.array([0.1, 0.2, 0.8, 0.9, 0.1, 0.2, 0.8, 0.9])
    groups = np.array(["a", "a", "b", "b", "c", "c", "d", "d"])
    with pytest.raises(CalibrationInputError, match="at least n_splits"):
        cross_fit_calibration(labels, probabilities, groups, n_splits=3)


def test_calibration_method_disagreement_requires_review():
    metrics = pd.DataFrame(
        {
            "method": ["raw", "platt", "isotonic"],
            "log_loss": [0.4, 0.3, 0.35],
            "brier_score": [0.2, 0.25, 0.1],
        }
    )
    with pytest.raises(CalibrationTradeoffError):
        choose_calibration_method(metrics)


def test_threshold_sweep_uses_registered_range_and_costs():
    labels = np.array([1, 1, 0, 0])
    probabilities = np.array([0.2, 0.8, 0.7, 0.1])
    table = threshold_cost_table(labels, probabilities)
    assert set(np.round(table["threshold"], 2)) == set(np.round(np.arange(0.1, 1.0, 0.1), 2))
    at_half = table.loc[np.isclose(table["threshold"], 0.5)].iloc[0]
    assert (at_half.fn, at_half.fp) == (1, 1)
    assert at_half.total_expected_cost == 6
    assert at_half.average_expected_cost == 1.5
    assert select_cost_minimizing_threshold(table) in np.round(np.arange(0.1, 1.0, 0.1), 2)


def test_threshold_ties_prefer_nearest_half_then_higher():
    table = pd.DataFrame(
        {
            "threshold": [0.2, 0.4, 0.6, 0.8],
            "average_expected_cost": [2, 1, 1, 2],
        }
    )
    assert select_cost_minimizing_threshold(table) == 0.6


def test_run_workflow_writes_reports_and_blocks_draft_criteria(tmp_path):
    frame, labels, groups, row_keys, metadata, hashes = prediction_fixture()
    model_metadata = {}
    cv_rows = []
    for name in ("logistic_regression", "random_forest"):
        model_path = tmp_path / f"{name}.joblib"
        joblib.dump({"candidate": name}, model_path)
        model_metadata[name] = {
            **metadata[name],
            "artifact_path": model_path,
            "artifact_sha256": sha256_file(model_path),
        }
        cv_rows.append(
            {
                "model_name": name,
                "status": "trained",
                "cv_log_loss_mean": 0.4,
                "cv_roc_auc_mean": 0.7,
            }
        )

    written = run_calibration_workflow(
        frame,
        validation_labels=labels,
        row_keys=row_keys,
        duplicate_group_ids=groups,
        expected_hashes=hashes,
        model_metadata=model_metadata,
        cv_metrics=pd.DataFrame(cv_rows),
        criteria={"status": "draft"},
        output_dir=tmp_path / "reports",
        calibrated_artifact_dir=tmp_path / "models" / "calibrated",
        n_splits=5,
        random_state=42,
    )
    assert written["calibration_comparison"].is_file()
    assert written["calibration_reliability_bins"].is_file()
    assert written["calibration_oof_predictions"].is_file()
    assert written["selected_calibration_methods"].is_file()
    assert written["threshold_cost_comparison"].is_file()
    assert written["threshold_decision_comparison"].is_file()
    costs = pd.read_csv(written["threshold_cost_comparison"])
    assert set(costs["calibration_method"]) == {"raw", "platt", "isotonic"}
    assert set(np.round(costs["threshold"], 2)) == set(np.round(np.arange(0.1, 1.0, 0.1), 2))
    assert {"tn", "fp", "fn", "tp", "precision", "recall"}.issubset(costs.columns)
    selection = pd.read_csv(written["development_candidate_selection"])
    assert selection["selection_status"].eq("blocked").all()
