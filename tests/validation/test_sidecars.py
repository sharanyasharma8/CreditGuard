"""Synthetic tests for the independent row-keyed sidecar contract."""
from __future__ import annotations

import hashlib

import pandas as pd
import pytest

import validation.sidecars as sidecars


FEATURES = ("AGE", "LIMIT_BAL")
EXPECTED_KEYS = ("uci-000001", "uci-000002", "uci-000003")
HASHES = {
    "dataset_sha256": "1" * 64,
    "training_split_sha256": "2" * 64,
    "validation_split_sha256": "3" * 64,
}


def sidecar_frames():
    source_order = ["uci-000003", "uci-000001", "uci-000002"]
    features = pd.DataFrame({
        "row_key": source_order,
        "AGE": [45, 25, 35],
        "LIMIT_BAL": [30000.0, 10000.0, 20000.0],
    })
    labels = pd.DataFrame({
        "row_key": source_order,
        "target": [1, 0, 1],
    })
    sensitive = pd.DataFrame({
        "row_key": source_order,
        "SEX": [2, 1, 2],
        "MARRIAGE": [1, 2, 3],
    })
    groups = pd.DataFrame({
        "row_key": source_order,
        "duplicate_group_id": ["g3", "g1", "g2"],
    })
    return features, labels, sensitive, groups


def validate(frames=None, provenance=None):
    values = frames or sidecar_frames()
    return sidecars.validate_split_sidecars(
        *values,
        expected_row_keys=EXPECTED_KEYS,
        provenance=provenance or HASHES,
        expected_provenance=HASHES,
        feature_columns=FEATURES,
    )


def test_sidecars_align_by_canonical_row_key_not_file_order():
    result = validate()
    assert result["row_keys"] == list(EXPECTED_KEYS)
    assert result["X"].index.tolist() == list(EXPECTED_KEYS)
    assert result["X"]["AGE"].tolist() == [25, 35, 45]
    assert result["y"].tolist() == [0, 1, 1]
    assert result["sensitive"]["MARRIAGE"].tolist() == [2, 3, 1]
    assert result["duplicate_group_ids"].tolist() == ["g1", "g2", "g3"]
    assert result["row_count"] == 3
    assert result["row_key_alignment_verified"] is True


def test_sidecar_rejects_missing_or_unexpected_row_keys():
    frames = list(sidecar_frames())
    frames[1] = frames[1].iloc[:-1].copy()
    with pytest.raises(sidecars.SidecarValidationError, match="coverage mismatch"):
        validate(frames)


def test_sidecar_rejects_duplicate_row_keys():
    frames = list(sidecar_frames())
    frames[2].loc[1, "row_key"] = frames[2].loc[0, "row_key"]
    with pytest.raises(sidecars.SidecarValidationError, match="duplicate row_key"):
        validate(frames)


def test_sidecar_requires_exact_feature_column_order():
    frames = list(sidecar_frames())
    frames[0] = frames[0][["row_key", "LIMIT_BAL", "AGE"]]
    with pytest.raises(sidecars.SidecarValidationError, match="columns must be exactly"):
        validate(frames)


def test_sidecar_rejects_unapproved_sensitive_or_identifier_columns():
    frames = list(sidecar_frames())
    frames[0]["SEX"] = [1, 2, 1]
    with pytest.raises(sidecars.SidecarValidationError, match="columns must be exactly"):
        validate(frames)


def test_sidecar_rejects_missing_or_blank_duplicate_group_ids():
    frames = list(sidecar_frames())
    frames[3].loc[0, "duplicate_group_id"] = " "
    with pytest.raises(sidecars.SidecarValidationError, match="must not be blank"):
        validate(frames)


def test_sidecar_rejects_identical_features_with_different_group_ids():
    frames = list(sidecar_frames())
    frames[0].loc[1, ["AGE", "LIMIT_BAL"]] = frames[0].loc[
        0, ["AGE", "LIMIT_BAL"]
    ].to_numpy()
    frames[3].loc[1, "duplicate_group_id"] = "different-group"

    with pytest.raises(
        sidecars.SidecarValidationError,
        match="inconsistent duplicate-group IDs",
    ):
        validate(frames)


def test_sidecar_rejects_one_group_id_for_different_feature_rows():
    frames = list(sidecar_frames())
    frames[3].loc[1, "duplicate_group_id"] = frames[3].loc[0, "duplicate_group_id"]

    with pytest.raises(
        sidecars.SidecarValidationError,
        match="assigned to different feature rows",
    ):
        validate(frames)


def test_sidecar_rejects_invalid_labels_and_missing_sensitive_values():
    frames = list(sidecar_frames())
    frames[1].loc[0, "target"] = 2
    with pytest.raises(sidecars.SidecarValidationError, match="binary labels"):
        validate(frames)

    frames = list(sidecar_frames())
    frames[2].loc[0, "SEX"] = float("nan")
    with pytest.raises(sidecars.SidecarValidationError, match="missing values"):
        validate(frames)


def test_sidecar_provenance_must_match_all_frozen_hashes():
    bad = dict(HASHES)
    bad["validation_split_sha256"] = "f" * 64
    with pytest.raises(sidecars.SidecarValidationError, match="provenance mismatch"):
        validate(provenance=bad)


def test_sidecar_artifact_hashes_are_checked_before_parsing(tmp_path):
    records = {}
    for name in ("features", "labels", "sensitive", "duplicate_groups"):
        path = tmp_path / f"{name}.csv"
        path.write_text(f"row_key,{name}\nuci-00001,value\n", encoding="utf-8")
        records[name] = {
            "path": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }

    verified = sidecars.verify_sidecar_artifact_hashes(tmp_path, records)
    assert set(verified) == {"features", "labels", "sensitive", "duplicate_groups"}
    assert all(path.is_file() for path in verified.values())


def test_sidecar_artifact_hash_and_path_escape_are_rejected(tmp_path):
    records = {}
    for name in ("features", "labels", "sensitive", "duplicate_groups"):
        path = tmp_path / f"{name}.csv"
        path.write_text("fixture", encoding="utf-8")
        records[name] = {"path": path.name, "sha256": "0" * 64}
    with pytest.raises(sidecars.SidecarValidationError, match="SHA256 mismatch"):
        sidecars.verify_sidecar_artifact_hashes(tmp_path, records)

    records = {}
    for name in ("features", "labels", "sensitive", "duplicate_groups"):
        path = tmp_path / f"{name}.csv"
        records[name] = {
            "path": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    records["features"]["path"] = "../outside.csv"
    with pytest.raises(sidecars.SidecarValidationError, match="escapes"):
        sidecars.verify_sidecar_artifact_hashes(tmp_path, records)


def test_sidecar_artifact_manifest_requires_all_four_categories(tmp_path):
    with pytest.raises(sidecars.SidecarValidationError, match="exactly features"):
        sidecars.verify_sidecar_artifact_hashes(
            tmp_path,
            {"features": {"path": "x", "sha256": "0" * 64}},
        )


def test_sidecar_rejects_noncanonical_row_keys():
    frames = list(sidecar_frames())
    frames[0].loc[0, "row_key"] = "source-index-7"
    with pytest.raises(sidecars.SidecarValidationError, match="non-canonical"):
        validate(frames)
