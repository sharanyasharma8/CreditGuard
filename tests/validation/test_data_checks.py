"""Tests for controlled data, artifact and sidecar verification."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from validation.data_checks import (
    DataValidationError,
    membership_sha256,
    validate_model_inputs,
    validate_sidecar_directory,
    validate_split_memberships,
)

FEATURES = [
    "LIMIT_BAL", "EDUCATION", "AGE", "PAY_1", "PAY_2", "PAY_3",
    "PAY_4", "PAY_5", "PAY_6", "BILL_AMT1", "BILL_AMT2", "BILL_AMT3",
    "BILL_AMT4", "BILL_AMT5", "BILL_AMT6", "PAY_AMT1", "PAY_AMT2",
    "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
]


def _row_hash(keys: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(keys)).encode("utf-8")).hexdigest()


def _build_sidecars(root: Path) -> Path:
    root.mkdir(parents=True)
    files, partitions = {}, {}
    for split in ("train", "validation"):
        keys = [f"{split}-{i}" for i in range(4)]
        features = pd.DataFrame({"row_key": keys})
        for feature in FEATURES:
            if feature == "LIMIT_BAL":
                features[feature] = [10000, 20000, 30000, 40000]
            elif feature == "EDUCATION":
                features[feature] = [1, 2, 3, 4]
            elif feature == "AGE":
                features[feature] = [22, 23, 24, 25]
            elif feature.startswith("PAY_"):
                features[feature] = [0, 1, -1, 2]
            elif feature.startswith("BILL_AMT"):
                features[feature] = [-10, 0, 10, 20]
            else:
                features[feature] = [0, 10, 20, 30]
        labels = pd.DataFrame({"row_key": keys, "target": [0, 1, 0, 1]})
        sensitive = pd.DataFrame({
            "row_key": keys, "SEX": [1, 2, 1, 2], "MARRIAGE": [1, 2, 3, 1]
        })
        groups = pd.DataFrame({
            "row_key": keys, "duplicate_group_id": [f"{split}-g{i}" for i in range(4)]
        })
        expected = {
            "features": features, "labels": labels,
            "sensitive_attributes": sensitive, "duplicate_groups": groups,
        }
        for suffix, frame in expected.items():
            name = f"{split}_{suffix}.csv"
            path = root / name
            frame.to_csv(path, index=False)
            files[name] = {
                "path": name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "row_count": 4,
                "columns": frame.columns.tolist(),
                "key_column": "row_key",
                "unique_row_keys": True,
            }
        partitions[split] = {
            "row_count": 4,
            "unique_row_key_count": 4,
            "row_key_membership_sha256": _row_hash(keys),
            "source_index_membership_sha256": hashlib.sha256(
                f"{split}-membership".encode()
            ).hexdigest(),
            "feature_columns": FEATURES,
            "sensitive_columns": ["SEX", "MARRIAGE"],
            "duplicate_group_ids_aligned_by_row_key": True,
        }
    manifest = {
        "manifest_version": 1,
        "source_revision": "test",
        "source_dataset_sha256": "a" * 64,
        "feature_schema": {
            "column_count": 21,
            "columns_in_order": FEATURES,
            "sensitive_columns_excluded": ["SEX", "MARRIAGE"],
        },
        "partitions": partitions,
        "files": files,
        "alignment_checks": {
            "features_labels_sensitive_attributes_groups_aligned_by_row_key": True,
            "row_keys_unique_within_each_partition": True,
            "duplicate_group_ids_aligned_by_row_key": True,
        },
        "security_boundary": {
            "exported_splits": ["train", "validation"],
            "test_data_exported": False,
            "test_rows_written": False,
            "test_features_written": False,
            "test_labels_written": False,
            "test_sensitive_attributes_written": False,
            "test_duplicate_group_ids_written": False,
        },
    }
    (root / "validation_sidecar_manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    return root


def test_membership_hash_is_order_independent():
    assert membership_sha256([1, 2, 3]) == membership_sha256([3, 1, 2])


def test_model_inputs_accept_aligned_valid_features():
    index = pd.Index(["a", "b", "c", "d"])
    X = pd.DataFrame(np.ones((4, 21)), columns=FEATURES, index=index)
    X["LIMIT_BAL"] = 10000
    X["EDUCATION"] = [1, 2, 3, 4]
    X["AGE"] = [22, 23, 24, 25]
    y = pd.Series([0, 1, 0, 1], index=index, name="target")
    sensitive = pd.DataFrame({"SEX": [1, 2, 1, 2], "MARRIAGE": [1, 2, 3, 1]}, index=index)
    result = validate_model_inputs(X, y, sensitive, target_name="")
    assert result["index_aligned"] is True
    assert result["features"] == 21


def test_model_inputs_reject_row_key_misalignment():
    index = pd.Index(["a", "b", "c", "d"])
    X = pd.DataFrame(np.ones((4, 21)), columns=FEATURES, index=index)
    y = pd.Series([0, 1, 0, 1], index=["b", "a", "c", "d"])
    sensitive = pd.DataFrame({"SEX": [1, 2, 1, 2], "MARRIAGE": [1, 2, 3, 1]}, index=index)
    with pytest.raises(DataValidationError, match="not index-aligned"):
        validate_model_inputs(X, y, sensitive, target_name="")


def test_split_memberships_reject_cross_partition_row_overlap():
    with pytest.raises(DataValidationError, match="overlap"):
        validate_split_memberships({
            "train": [1, 2], "validation": [2, 3], "test": [4, 5]
        })


def test_split_memberships_detect_duplicate_group_leakage():
    with pytest.raises(DataValidationError, match="Duplicate feature group crosses"):
        validate_split_memberships(
            {"train": [1, 2], "validation": [3, 4], "test": [5, 6]},
            duplicate_group_ids={
                "train": ["a", "b"], "validation": ["b", "c"], "test": ["d", "e"]
            },
        )


def test_sidecar_manifest_hashes_and_alignment_pass(tmp_path):
    root = _build_sidecars(tmp_path / "sidecars")
    result = validate_sidecar_directory(root, expected_dataset_sha256="a" * 64)
    assert result["partitions"]["train"]["rows"] == 4
    assert result["partitions"]["validation"]["rows"] == 4
    assert result["train_validation_row_overlap"] is False
    assert result["train_validation_duplicate_group_overlap"] is False
    assert result["final_test_rows_loaded"] is False


def test_sidecar_file_tampering_is_detected(tmp_path):
    root = _build_sidecars(tmp_path / "sidecars")
    path = root / "validation_labels.csv"
    path.write_text(path.read_text() + "\n", encoding="utf-8")
    with pytest.raises(DataValidationError, match="SHA256 mismatch"):
        validate_sidecar_directory(root)


def test_sidecar_requires_false_final_test_boundary(tmp_path):
    root = _build_sidecars(tmp_path / "sidecars")
    manifest_path = root / "validation_sidecar_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["security_boundary"]["test_labels_written"] = True
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(DataValidationError, match="test_labels_written"):
        validate_sidecar_directory(root)


def test_sidecar_rejects_duplicate_group_cross_partition(tmp_path):
    root = _build_sidecars(tmp_path / "sidecars")
    path = root / "validation_duplicate_groups.csv"
    frame = pd.read_csv(path)
    frame.loc[0, "duplicate_group_id"] = "train-g0"
    frame.to_csv(path, index=False)
    manifest_path = root / "validation_sidecar_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["files"]["validation_duplicate_groups.csv"]["sha256"] = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(DataValidationError, match="crosses train and validation"):
        validate_sidecar_directory(root)



def test_sidecar_rejects_undocumented_education_code(tmp_path):
    root = _build_sidecars(tmp_path / "sidecars")
    features_path = root / "validation_features.csv"
    features = pd.read_csv(features_path)
    features.loc[0, "EDUCATION"] = 99
    features.to_csv(features_path, index=False)
    manifest_path = root / "validation_sidecar_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["files"]["validation_features.csv"]["sha256"] = hashlib.sha256(
        features_path.read_bytes()
    ).hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(DataValidationError, match="EDUCATION"):
        validate_sidecar_directory(root)
