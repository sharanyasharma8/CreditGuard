"""Synthetic tests for validation calibration and threshold selection."""
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.development.calibrate import (
    CalibrationInputError,
    CalibrationTradeoffError,
    PlattCalibrator,
    _membership_hash,
    calibration_metrics,
    choose_calibration_method,
    cross_fit_calibration,
    fit_calibrator,
    persist_calibrator,
    reliability_bins,
    run_calibration_workflow,
    sha256_file,
    validate_label_distribution,
    validate_split_evidence,
    validate_validation_predictions,
)


def make_data(seed=4, groups=120):
    rng = np.random.default_rng(seed)
    group_labels = np.tile([0, 1], groups // 2)
    labels = np.repeat(group_labels, 2)
    probs = np.clip(rng.beta(2, 5, len(labels)), 0.01, 0.99)
    group_ids = np.repeat(np.arange(groups), 2)
    row_keys = np.arange(1000, 1000 + len(labels))
    return labels, probs, group_ids, row_keys


def prediction_frame():
    labels, probs, group_ids, row_keys = make_data(groups=100)
    rows = []
    for model_name, delta in (
        ("logistic_regression", 0.0),
        ("random_forest", 0.01),
    ):
        model_probs = np.clip(probs + delta, 0.001, 0.999)
        rows.append(
            pd.DataFrame(
                {
                    "model_name": model_name,
                    "validation_position": np.arange(len(labels)),
                    "row_index": row_keys,
                    "y_true": labels,
                    "probability_raw": model_probs,
                }
            )
        )
    return pd.concat(rows, ignore_index=True), labels, group_ids, row_keys


def test_platt_and_isotonic_emit_valid_probabilities():
    labels, probs, _, _ = make_data()
    for method in ("platt", "isotonic"):
        model = fit_calibrator(method, probs, labels)
        output = model.predict(np.array([0, 0.2, 0.7, 1]))
        assert np.all((output >= 0) & (output <= 1))
        assert len(output) == 4


def test_reliability_bins_cover_every_row():
    labels, probs, _, _ = make_data()
    bins = reliability_bins(labels, probs, n_bins=10)
    assert bins["count"].sum() == len(labels)
    assert len(bins) <= 10


def test_calibration_metrics_match_log_loss_and_brier():
    labels = np.array([0, 0, 1, 1])
    probs = np.array([0.1, 0.4, 0.6, 0.9])
    result = calibration_metrics(labels, probs)
    assert result["log_loss"] == pytest.approx(
        -np.mean(np.log([0.9, 0.6, 0.6, 0.9]))
    )
    assert result["brier_score"] == pytest.approx(np.mean((labels - probs) ** 2))


def test_group_crossfit_keeps_each_duplicate_group_in_one_fold():
    labels, probs, groups, row_keys = make_data()
    oof, metrics, final_models, details = cross_fit_calibration(
        labels,
        probs,
        groups,
        row_keys=row_keys,
        n_splits=5,
        random_state=42,
    )
    assert oof["fold"].between(1, 5).all()
    assert oof.groupby("duplicate_group_id")["fold"].nunique().eq(1).all()
    assert oof["row_index"].tolist() == row_keys.tolist()
    assert set(metrics["method"]) == {"raw", "platt", "isotonic"}
    assert metrics.loc[metrics["method"] == "raw", "metric_scope"].eq(
        "held_out_validation"
    ).all()
    assert metrics.loc[metrics["method"] != "raw", "metric_scope"].eq(
        "group_out_of_fold_validation"
    ).all()
    assert details["final_fit_rows"] == len(labels)
    assert set(final_models) == {"platt", "isotonic"}


def test_group_crossfit_is_reproducible():
    labels, probs, groups, row_keys = make_data()
    first = cross_fit_calibration(labels, probs, groups, row_keys=row_keys)
    second = cross_fit_calibration(labels, probs, groups, row_keys=row_keys)
    pd.testing.assert_frame_equal(first[0], second[0])
    pd.testing.assert_frame_equal(first[1], second[1])


def test_group_with_inconsistent_labels_is_rejected():
    labels, probs, groups, row_keys = make_data()
    labels[1] = 1 - labels[1]
    with pytest.raises(CalibrationInputError, match="inconsistent target labels"):
        cross_fit_calibration(labels, probs, groups, row_keys=row_keys)


def test_group_folds_require_enough_independent_groups_per_class():
    labels = np.array([0, 0, 1, 1, 0, 0, 1, 1])
    probs = np.array([0.1, 0.2, 0.8, 0.9, 0.1, 0.2, 0.8, 0.9])
    groups = np.array(["a", "a", "b", "b", "c", "c", "d", "d"])
    with pytest.raises(CalibrationInputError, match="at least n_splits"):
        cross_fit_calibration(labels, probs, groups, n_splits=3)


def test_probability_method_disagreement_requires_review():
    metrics = pd.DataFrame(
        {
            "method": ["raw", "platt", "isotonic"],
            "log_loss": [0.4, 0.3, 0.35],
            "brier_score": [0.2, 0.25, 0.1],
        }
    )
    with pytest.raises(CalibrationTradeoffError):
        choose_calibration_method(metrics)


def test_raw_probability_is_canonical_and_training_field_is_accepted():
    frame, labels, groups, row_keys = prediction_frame()
    result = validate_validation_predictions(
        frame,
        expected_row_keys=row_keys,
        expected_labels=labels,
        duplicate_group_ids=groups,
        expected_models=["logistic_regression", "random_forest"],
    )
    assert "raw_probability" in result
    assert "probability_raw" not in result
    assert result.groupby("model_name").size().eq(len(labels)).all()


def test_mismatched_validation_labels_are_rejected():
    frame, labels, groups, row_keys = prediction_frame()
    frame.loc[frame["model_name"] == "random_forest", "y_true"] = (
        1 - frame.loc[frame["model_name"] == "random_forest", "y_true"]
    )
    with pytest.raises(CalibrationInputError, match="labels do not match"):
        validate_validation_predictions(
            frame,
            expected_row_keys=row_keys,
            expected_labels=labels,
            duplicate_group_ids=groups,
        )


def test_missing_validation_rows_are_rejected():
    frame, labels, groups, row_keys = prediction_frame()
    frame = frame.loc[
        ~(
            (frame["model_name"] == "logistic_regression")
            & (frame["validation_position"] == 0)
        )
    ]
    with pytest.raises(CalibrationInputError, match="positions"):
        validate_validation_predictions(
            frame,
            expected_row_keys=row_keys,
            expected_labels=labels,
            duplicate_group_ids=groups,
        )


def test_duplicated_prediction_rows_are_rejected():
    frame, labels, groups, row_keys = prediction_frame()
    frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    with pytest.raises(CalibrationInputError, match="duplicate"):
        validate_validation_predictions(
            frame,
            expected_row_keys=row_keys,
            expected_labels=labels,
            duplicate_group_ids=groups,
        )


def test_misaligned_source_row_keys_are_rejected():
    frame, labels, groups, row_keys = prediction_frame()
    frame.loc[
        (frame["model_name"] == "logistic_regression")
        & (frame["validation_position"] == 2),
        "row_index",
    ] = -99
    with pytest.raises(CalibrationInputError, match="row keys"):
        validate_validation_predictions(
            frame,
            expected_row_keys=row_keys,
            expected_labels=labels,
            duplicate_group_ids=groups,
        )


def test_test_split_predictions_are_rejected():
    frame, labels, groups, row_keys = prediction_frame()
    with pytest.raises(CalibrationInputError, match="Only validation"):
        validate_validation_predictions(
            frame,
            expected_row_keys=row_keys,
            expected_labels=labels,
            duplicate_group_ids=groups,
            split_name="test",
        )


def split_evidence_fixture():
    labels, _, groups, row_keys = make_data(groups=30)
    split_names = np.array(
        [
            "train" if group_id % 3 == 0
            else "validation" if group_id % 3 == 1
            else "test"
            for group_id in groups
        ]
    )
    rows = pd.DataFrame(
        {
            "source_row_index": row_keys,
            "split": split_names,
            "duplicate_group_id": groups,
        }
    )
    splits = {}
    for name in ("train", "validation", "test"):
        keys = rows.loc[rows["split"] == name, "source_row_index"].tolist()
        splits[name] = {
            "source_row_indices": keys,
            "membership_sha256": _membership_hash(keys),
            "target_distribution": {},
        }
    validation_labels = labels[split_names == "validation"]
    counts = pd.Series(validation_labels).value_counts()
    splits["validation"]["target_distribution"] = {
        str(label): {
            "count": int(count),
            "proportion": float(count / len(validation_labels)),
        }
        for label, count in counts.items()
    }
    manifest = {
        "source_dataframe_sha256": "a" * 64,
        "split_overlap": False,
        "all_rows_assigned_once": True,
        "splits": splits,
    }
    return (
        manifest,
        rows,
        row_keys[split_names == "validation"],
        groups[split_names == "validation"],
    )


def test_split_evidence_checks_all_membership_hashes_and_duplicate_groups():
    manifest, rows, row_keys, group_ids = split_evidence_fixture()
    actual_keys, actual_groups, split_hash = validate_split_evidence(manifest, rows)
    assert actual_keys == row_keys.tolist()
    assert actual_groups.tolist() == group_ids.tolist()
    assert split_hash == manifest["splits"]["validation"]["membership_sha256"]


def test_split_evidence_rejects_duplicate_groups_crossing_splits():
    manifest, rows, _, _ = split_evidence_fixture()
    rows.loc[0, "split"] = "validation" if rows.loc[0, "split"] != "validation" else "train"
    with pytest.raises(CalibrationInputError, match="crosses saved"):
        validate_split_evidence(manifest, rows)


def test_split_evidence_rejects_membership_hash_mismatch():
    manifest, rows, _, _ = split_evidence_fixture()
    manifest["splits"]["validation"]["membership_sha256"] = "wrong-hash"
    with pytest.raises(CalibrationInputError, match="membership hash is invalid"):
        validate_split_evidence(manifest, rows)


def test_prediction_labels_must_match_manifest_target_distribution():
    manifest, _, _, _ = split_evidence_fixture()
    labels = np.array([0, 0, 1, 1])
    expected = manifest["splits"]["validation"]["target_distribution"]
    with pytest.raises(CalibrationInputError, match="target distribution"):
        validate_label_distribution(labels, expected)


def test_calibrator_manifest_contains_split_and_prediction_checksums(tmp_path):
    labels, probs, _, _ = make_data()
    model = PlattCalibrator().fit(probs, labels)
    original = tmp_path / "candidate.joblib"
    joblib.dump({"candidate": "fixture"}, original)
    artifact, manifest_path = persist_calibrator(
        model,
        output_dir=tmp_path / "calibrated",
        model_name="logistic_regression",
        model_version="0.1",
        original_model_path=original,
        original_model_sha256=sha256_file(original),
        training_model_identifier="run-123",
        validation_split_hash="validation-hash",
        split_manifest_sha256="split-manifest-hash",
        validation_predictions_sha256="prediction-hash",
        duplicate_group_count=120,
        oof_metrics={"log_loss": 0.4, "validation_rows": len(labels)},
        threshold=0.35,
        false_negative_cost=5.0,
        false_positive_cost=1.0,
        random_seed=42,
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["original_model_sha256"] == sha256_file(original)
    assert manifest["calibrator_sha256"] == sha256_file(artifact)
    assert manifest["validation_split_sha256"] == "validation-hash"
    assert manifest["split_manifest_sha256"] == "split-manifest-hash"
    assert manifest["validation_predictions_sha256"] == "prediction-hash"
    assert manifest["calibration_metrics_scope"] == "group_out_of_fold_validation"
    assert joblib.load(artifact).predict(probs).shape == probs.shape


def test_run_workflow_writes_tables_plots_and_calibrators(tmp_path):
    frame, labels, groups, row_keys = prediction_frame()
    model_metadata = {}
    cv_rows = []
    for name in ("logistic_regression", "random_forest"):
        model_path = tmp_path / f"{name}.joblib"
        joblib.dump({"model": name}, model_path)
        model_metadata[name] = {
            "artifact_path": model_path,
            "artifact_sha256": sha256_file(model_path),
            "model_version": "0.1",
            "training_model_identifier": f"run-{name}",
        }
        cv_rows.append(
            {
                "model": name,
                "status": "trained",
                "cv_neg_log_loss_mean": 0.4,
                "cv_roc_auc_mean": 0.7,
            }
        )

    written = run_calibration_workflow(
        frame,
        row_keys=row_keys,
        labels=labels,
        duplicate_group_ids=groups,
        validation_split_hash="validation-hash",
        split_manifest_sha256="split-manifest-hash",
        validation_predictions_sha256="prediction-hash",
        source_dataframe_sha256="source-hash",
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
    assert set(np.round(costs["threshold"], 2)) == set(
        np.round(np.arange(0.1, 0.91, 0.1), 2)
    )
    decisions = pd.read_csv(written["threshold_decision_comparison"])
    assert set(decisions["decision"]) == {"default_0.50", "cost_minimizing"}
    assert decisions.groupby(["model_name", "calibration_method"]).size().eq(2).all()
    assert written["development_candidate_selection"].is_file()
    metrics = pd.read_csv(written["calibration_comparison"])
    assert set(metrics["method"]) == {"raw", "platt", "isotonic"}
    assert metrics.loc[metrics["method"] == "raw", "metric_scope"].eq(
        "held_out_validation"
    ).all()
    assert metrics.loc[metrics["method"] != "raw", "metric_scope"].eq(
        "group_out_of_fold_validation"
    ).all()
    selection = pd.read_csv(written["development_candidate_selection"])
    assert selection["selection_status"].eq("blocked").all()
