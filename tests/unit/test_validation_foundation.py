"""Synthetic-only tests for independent validation foundations."""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from validation.data_checks import (
    DataValidationError,
    membership_sha256,
    validate_artifact_integrity,
    validate_model_inputs,
    validate_split_indices_file,
    validate_split_manifest,
    validate_split_memberships,
)
from validation.drift import population_stability_index
from validation.findings import build_findings_register
from validation.performance import (
    PerformanceInputError,
    bootstrap_confidence_intervals,
    calculate_performance,
    gains_lift_table,
)


def _inputs() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    index = pd.Index([10, 11, 12, 13], name="source_row_index")
    X = pd.DataFrame({"feature_a": [1.0, 2.0, 3.0, 4.0]}, index=index)
    y = pd.Series([0, 0, 1, 1], index=index, name="default payment next month")
    sensitive = pd.DataFrame(
        {"SEX": [1, 2, 1, 2], "MARRIAGE": [1, 1, 2, 2]}, index=index
    )
    return X, y, sensitive


def test_performance_metrics_match_hand_calculated_example() -> None:
    result = calculate_performance(
        [0, 0, 1, 1], [0.10, 0.40, 0.35, 0.80], threshold=0.50
    )
    assert result["roc_auc"] == pytest.approx(0.75)
    assert result["gini"] == pytest.approx(0.50)
    assert result["ks"] == pytest.approx(0.50)
    assert result["pr_auc"] == pytest.approx(5 / 6)
    assert result["precision"] == pytest.approx(1.0)
    assert result["recall"] == pytest.approx(0.5)
    assert result["f1"] == pytest.approx(2 / 3)
    assert result["accuracy"] == pytest.approx(0.75)
    assert result["brier_score"] == pytest.approx(0.158125)
    assert (result["tn"], result["fp"], result["fn"], result["tp"]) == (2, 0, 1, 1)


def test_performance_rejects_single_class_and_invalid_probabilities() -> None:
    with pytest.raises(PerformanceInputError):
        calculate_performance([0, 0], [0.1, 0.2])
    with pytest.raises(PerformanceInputError):
        calculate_performance([0, 1], [0.1, float("nan")])


def test_gains_table_reports_cumulative_capture() -> None:
    table = gains_lift_table(
        [0, 0, 1, 1], [0.10, 0.40, 0.35, 0.80], n_bins=2
    )
    assert table["observations"].tolist() == [2, 2]
    assert table["defaults"].tolist() == [1, 1]
    assert table["lift"].tolist() == pytest.approx([1.0, 1.0])
    assert table["cumulative_capture_rate"].tolist() == pytest.approx([0.5, 1.0])
    assert table["cumulative_population_share"].tolist() == pytest.approx([0.5, 1.0])


def test_bootstrap_is_reproducible_and_discards_single_class_resamples() -> None:
    y = [0] * 18 + [1] * 2
    probability = np.linspace(0.02, 0.98, len(y))
    first = bootstrap_confidence_intervals(
        y, probability, n_resamples=50, random_seed=19
    )
    second = bootstrap_confidence_intervals(
        y, probability, n_resamples=50, random_seed=19
    )
    pd.testing.assert_frame_equal(first, second)
    assert (first["resamples"] == 50).all()
    assert (first["attempts"] >= 50).all()
    assert int(first["attempts"].iloc[0]) > 50


def test_model_input_checks_pass_for_valid_aligned_synthetic_data() -> None:
    X, y, sensitive = _inputs()
    summary = validate_model_inputs(
        X, y, sensitive, required_features=["feature_a"]
    )
    assert summary["rows"] == 4
    assert summary["index_aligned"] is True


@pytest.mark.parametrize(
    "failure", ["missing", "infinite", "label", "alignment", "prohibited", "dtype"]
)
def test_model_input_checks_reject_invalid_inputs(failure: str) -> None:
    X, y, sensitive = _inputs()
    if failure == "missing":
        X.loc[10, "feature_a"] = np.nan
    elif failure == "infinite":
        X.loc[10, "feature_a"] = np.inf
    elif failure == "label":
        y.iloc[0] = 2
    elif failure == "alignment":
        sensitive = sensitive.iloc[1:]
    elif failure == "prohibited":
        X["SEX"] = [1, 2, 1, 2]
    elif failure == "dtype":
        X["feature_a"] = ["one", "two", "three", "four"]
    with pytest.raises(DataValidationError):
        validate_model_inputs(X, y, sensitive, required_features=["feature_a"])


def test_split_checks_detect_overlap_and_duplicate_group_leakage() -> None:
    splits = {"train": [1, 2], "validation": [3], "test": [4]}
    valid_groups = {"train": ["a", "b"], "validation": ["c"], "test": ["d"]}
    result = validate_split_memberships(splits, duplicate_group_ids=valid_groups)
    assert result["row_overlap"] is False
    with pytest.raises(DataValidationError, match="overlap"):
        validate_split_memberships(
            {"train": [1, 2], "validation": [2], "test": [4]}
        )
    with pytest.raises(DataValidationError, match="feature group crosses"):
        validate_split_memberships(
            splits,
            duplicate_group_ids={
                "train": ["a", "b"], "validation": ["a"], "test": ["d"]
            },
        )


def test_split_manifest_membership_hashes_are_verified(tmp_path: Path) -> None:
    index_sets = {"train": [1, 2], "validation": [3], "test": [4]}
    manifest = {
        "all_rows_assigned_once": True,
        "split_overlap": False,
        "feature_group_overlap": False,
        "source_dataframe_sha256": "a" * 64,
        "splits": {
            name: {
                "row_count": len(values),
                "source_row_indices": values,
                "membership_sha256": membership_sha256(values),
            }
            for name, values in index_sets.items()
        },
    }
    path = tmp_path / "split_manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    result = validate_split_manifest(path)
    assert result["split_rows"] == {"train": 2, "validation": 1, "test": 1}
    manifest["splits"]["train"]["membership_sha256"] = "0" * 64
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(DataValidationError, match="SHA256 mismatch"):
        validate_split_manifest(path)


def test_artifact_checksum_mismatch_is_rejected(tmp_path: Path) -> None:
    artifact = tmp_path / "model.joblib"
    artifact.write_bytes(b"synthetic-model-artifact")
    manifest = tmp_path / "model.manifest.json"
    manifest.write_text(json.dumps({"artifact_sha256": "0" * 64}), encoding="utf-8")
    with pytest.raises(DataValidationError, match="does not match"):
        validate_artifact_integrity(artifact, manifest)


def test_findings_validation_and_csv_generation(tmp_path: Path) -> None:
    records = [{
        "area": "Performance",
        "finding": "Synthetic AUC fixture is intentionally deterministic.",
        "evidence": "tests/unit/test_validation_foundation.py",
        "severity": "Low",
        "recommendation": "Retain the metric regression test.",
        "owner": "validation",
        "status": "Open",
    }]
    destination = tmp_path / "findings_register.csv"
    frame = build_findings_register(records, destination)
    assert destination.is_file()
    assert frame.loc[0, "finding_id"] == "F-001"
    assert frame.loc[0, "severity"] == "Low"
    with pytest.raises(ValueError, match="missing required fields"):
        build_findings_register([{"Area": "Performance"}], destination)
    records[0]["severity"] = "Critical"
    with pytest.raises(ValueError, match="Invalid finding severity"):
        build_findings_register(records, destination)


def test_validation_package_has_no_development_imports() -> None:
    package = Path(__file__).resolve().parents[2] / "src" / "validation"
    offenders = []
    for source in package.glob("*.py"):
        tree = ast.parse(source.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            if any(name == "development" or name.startswith("development.") for name in names):
                offenders.append(source.name)
    assert offenders == []



def test_psi_is_zero_for_identical_distributions_and_positive_for_shift() -> None:
    reference = np.linspace(0, 1, 500)
    identical = population_stability_index(reference, reference.copy())
    shifted = population_stability_index(reference, reference + 0.5)
    assert identical == pytest.approx(0.0, abs=1e-12)
    assert shifted > 0


def test_psi_is_non_negative_for_synthetic_inputs() -> None:
    rng = np.random.default_rng(42)
    for _ in range(20):
        reference = rng.normal(0, 1, size=250)
        comparison = rng.normal(0.2, 1.1, size=250)
        assert population_stability_index(reference, comparison) >= 0



def test_artifact_manifest_checksum_can_be_pinned(tmp_path: Path) -> None:
    artifact = tmp_path / "synthetic.joblib"
    artifact.write_bytes(b"synthetic fitted model")
    manifest = tmp_path / "synthetic.manifest.json"
    artifact_hash = hashlib.sha256(artifact.read_bytes()).hexdigest()
    manifest.write_text(
        json.dumps({"artifact_sha256": artifact_hash}), encoding="utf-8"
    )
    manifest_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()
    result = validate_artifact_integrity(
        artifact, manifest, expected_manifest_sha256=manifest_hash
    )
    assert result["artifact_sha256"] == artifact_hash
    assert result["manifest_sha256"] == manifest_hash
    with pytest.raises(DataValidationError, match="manifest SHA256"):
        validate_artifact_integrity(
            artifact, manifest, expected_manifest_sha256="0" * 64
        )



def test_persisted_split_indices_verify_membership_and_group_isolation(
    tmp_path: Path,
) -> None:
    split_rows = {
        "train": [1, 2],
        "validation": [3],
        "test": [4],
    }
    manifest = {
        "all_rows_assigned_once": True,
        "split_overlap": False,
        "feature_group_overlap": False,
        "source_dataframe_sha256": "b" * 64,
        "splits": {
            name: {
                "row_count": len(indices),
                "source_row_indices": indices,
                "membership_sha256": membership_sha256(indices),
            }
            for name, indices in split_rows.items()
        },
    }
    manifest_path = tmp_path / "split_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    indices_path = tmp_path / "split_indices.csv"
    pd.DataFrame({
        "source_row_index": [1, 2, 3, 4],
        "split": ["train", "train", "validation", "test"],
        "duplicate_group_id": ["g1", "g2", "g3", "g4"],
    }).to_csv(indices_path, index=False)
    result = validate_split_indices_file(manifest_path, indices_path)
    assert result["split_rows"] == {"train": 2, "validation": 1, "test": 1}
    assert result["duplicate_group_overlap"] is False
    assert result["source_dataframe_sha256"] == "b" * 64

    leaked = pd.read_csv(indices_path)
    leaked.loc[leaked["source_row_index"] == 4, "duplicate_group_id"] = "g1"
    leaked.to_csv(indices_path, index=False)
    with pytest.raises(DataValidationError, match="feature group crosses"):
        validate_split_indices_file(manifest_path, indices_path)



@pytest.mark.parametrize("severity", ["High", "Medium", "Low"])
def test_findings_register_preserves_explicit_severity_and_status(
    tmp_path: Path, severity: str
) -> None:
    record = {
        "area": "Synthetic test",
        "finding": "This record is a fixture for schema behavior only.",
        "evidence": "tests/unit/test_validation_foundation.py",
        "severity": severity,
        "recommendation": "Retain the schema check.",
        "owner": "validation",
        "status": "Accepted",
    }
    result = build_findings_register([record], tmp_path / "register.csv")
    assert result.loc[0, "severity"] == severity
    assert result.loc[0, "status"] == "Accepted"


def test_findings_register_rejects_duplicate_explicit_finding_ids(
    tmp_path: Path,
) -> None:
    record = {
        "finding_id": "MDA-001",
        "area": "Synthetic test",
        "finding": "Duplicate IDs are not allowed.",
        "evidence": "synthetic evidence",
        "severity": "Low",
        "recommendation": "Use a unique ID.",
        "owner": "validation",
        "status": "Open",
    }
    with pytest.raises(ValueError, match="Duplicate finding ID"):
        build_findings_register(
            [record, record.copy()], tmp_path / "register.csv"
        )


def test_bootstrap_default_uses_one_thousand_resamples() -> None:
    import inspect

    default = inspect.signature(bootstrap_confidence_intervals).parameters[
        "n_resamples"
    ].default
    assert default == 1000



def _independent_bootstrap_metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """Slow pairwise/rank-cutpoint calculation independent of validation.metrics."""
    positives = scores[labels == 1]
    negatives = scores[labels == 0]
    auc = float(np.mean(
        (positives[:, None] > negatives[None, :])
        + 0.5 * (positives[:, None] == negatives[None, :])
    ))
    brier = float(np.mean((scores - labels) ** 2))
    cutpoints = np.unique(scores)[::-1]
    tpr = np.asarray([
        np.mean(positives >= cutoff) for cutoff in cutpoints
    ])
    fpr = np.asarray([
        np.mean(negatives >= cutoff) for cutoff in cutpoints
    ])
    ks = float(np.max(np.abs(tpr - fpr)))
    precision_at_cut = []
    recall_at_cut = []
    for cutoff in cutpoints:
        selected = scores >= cutoff
        tp = int(np.sum((labels == 1) & selected))
        fp = int(np.sum((labels == 0) & selected))
        precision_at_cut.append(tp / (tp + fp))
        recall_at_cut.append(tp / len(positives))
    previous_recall = np.r_[0.0, np.asarray(recall_at_cut[:-1])]
    average_precision = float(np.sum(
        (np.asarray(recall_at_cut) - previous_recall)
        * np.asarray(precision_at_cut)
    ))
    return {
        "roc_auc": auc,
        "pr_auc": average_precision,
        "ks": ks,
        "brier_score": brier,
    }


def test_bootstrap_intervals_match_independent_seeded_resample_calculation() -> None:
    labels = np.asarray([0, 1, 0, 1, 0, 1, 0, 1], dtype=int)
    scores = np.asarray([0.08, 0.82, 0.24, 0.71, 0.42, 0.63, 0.31, 0.94])
    seed = 2026
    valid_draws = 120
    actual = bootstrap_confidence_intervals(
        labels,
        scores,
        n_resamples=valid_draws,
        random_seed=seed,
        confidence=0.90,
    )

    rng = np.random.default_rng(seed)
    expected_samples = {
        "roc_auc": [],
        "pr_auc": [],
        "ks": [],
        "brier_score": [],
    }
    attempts = 0
    while len(expected_samples["roc_auc"]) < valid_draws:
        attempts += 1
        positions = rng.integers(0, len(labels), size=len(labels))
        sampled_labels = labels[positions]
        if len(np.unique(sampled_labels)) != 2:
            continue
        metrics = _independent_bootstrap_metrics(
            sampled_labels, scores[positions]
        )
        for metric in expected_samples:
            expected_samples[metric].append(metrics[metric])

    alpha = 0.05
    for row in actual.itertuples(index=False):
        expected = np.quantile(
            expected_samples[row.metric], [alpha, 1 - alpha]
        )
        assert row.lower == pytest.approx(expected[0])
        assert row.upper == pytest.approx(expected[1])
        assert row.resamples == valid_draws
        assert row.attempts == attempts
