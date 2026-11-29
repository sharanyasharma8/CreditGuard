"""Synthetic MR-11 tests for the corrected evidence exporter boundary."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from common.test_boundary import (
    TestBoundaryViolation,
    validate_generated_artifacts,
    write_preparation_boundary_manifest,
)


def _fixture(root: Path, *, prohibited: bool = False) -> None:
    processed = root / "data" / "processed"
    sidecars = processed / "validation_sidecars"
    sidecars.mkdir(parents=True)
    split = {
        "source_dataframe_sha256": "a" * 64,
        "splits": {
            "train": {
                "row_count": 3,
                "membership_sha256": "b" * 64,
                "row_keys": ["train-1", "train-2", "train-3"],
            },
            "validation": {
                "row_count": 2,
                "membership_sha256": "c" * 64,
                "row_keys": ["validation-1", "validation-2"],
            },
            "test": {
                "row_count": 2,
                "requested_share": 0.2,
                "actual_share": 0.2,
                "membership_sha256": "d" * 64,
                "reserved_for_final_evaluation": True,
            },
        },
    }
    if prohibited:
        split["splits"]["test"]["target_distribution"] = {
            "0": {"count": 1, "proportion": 0.5},
            "1": {"count": 1, "proportion": 0.5},
        }
        split["splits"]["test"]["row_keys"] = ["uci-999998", "uci-999999"]
    (processed / "split_manifest.json").write_text(
        json.dumps(split, indent=2) + "
",
        encoding="utf-8",
    )
    (processed / "split_indices.csv").write_text(
        "source_row_index,row_key,split,duplicate_group_id
"
        "1,train-1,train,g1
2,train-2,train,g1
"
        "3,validation-1,validation,g2
",
        encoding="utf-8",
    )
    (processed / "split_summary.csv").write_text(
        "split,row_count,default_count
train,3,1
validation,2,1
",
        encoding="utf-8",
    )
    (processed / "validation_labels.csv").write_text(
        "row_key,target
validation-1,1
validation-2,0
",
        encoding="utf-8",
    )
    (processed / "duplicate_group_audit.csv").write_text(
        "duplicate_group_id,split,group_size,default_count
g1,train,2,1
",
        encoding="utf-8",
    )
    (processed / "seed_split_diagnostics.csv").write_text(
        "seed,split,row_count
42,train,3
42,validation,2
",
        encoding="utf-8",
    )
    sidecar_manifest = {
        "partitions": {"train": {"row_count": 3}, "validation": {"row_count": 2}},
        "security_boundary": {
            "test_data_exported": False,
            "test_rows_written": False,
            "test_features_written": False,
            "test_labels_written": False,
        },
    }
    (sidecars / "validation_sidecar_manifest.json").write_text(
        json.dumps(sidecar_manifest, indent=2) + "
",
        encoding="utf-8",
    )
    for partition in ("train", "validation"):
        (sidecars / f"{partition}_features.csv").write_text(
            "row_key,feature
" + f"{partition}-1,1
",
            encoding="utf-8",
        )
        (sidecars / f"{partition}_labels.csv").write_text(
            "row_key,target
" + f"{partition}-1,1
",
            encoding="utf-8",
        )
        (sidecars / f"{partition}_sensitive_attributes.csv").write_text(
            "row_key,SEX,MARRIAGE
" + f"{partition}-1,1,1
",
            encoding="utf-8",
        )
        (sidecars / f"{partition}_duplicate_groups.csv").write_text(
            "row_key,duplicate_group_id
" + f"{partition}-1,g1
",
            encoding="utf-8",
        )
    (sidecars / "dq01_large_training_groups.csv").write_text(
        "duplicate_group_id,split,group_size
g1,train,2
",
        encoding="utf-8",
    )
    (sidecars / "dq01_training_group_summary.json").write_text(
        '{"analysis_scope":"training partition only","test_data_used":false}
',
        encoding="utf-8",
    )


def test_rejects_synthetic_prohibited_test_metadata_and_row_keys(tmp_path: Path) -> None:
    _fixture(tmp_path, prohibited=True)
    with pytest.raises(TestBoundaryViolation, match="prohibited test fields"):
        validate_generated_artifacts(tmp_path, scope="prepared")


def test_rejects_synthetic_test_partition_csv_rows(tmp_path: Path) -> None:
    _fixture(tmp_path)
    path = tmp_path / "data/processed/split_indices.csv"
    path.write_text(
        path.read_text(encoding="utf-8") + "9,uci-999999,test,g9
",
        encoding="utf-8",
    )
    with pytest.raises(TestBoundaryViolation, match="test partition identifier"):
        validate_generated_artifacts(tmp_path, scope="prepared")


def test_corrected_export_fixture_passes(tmp_path: Path) -> None:
    _fixture(tmp_path)
    manifest = write_preparation_boundary_manifest(tmp_path)
    assert manifest["status"] == "PASS"
    assert manifest["test_outcome_metadata_exported"] is False
    assert manifest["test_row_identifiers_exported"] is False
    assert manifest["reserved_test_partition"]["reserved_for_final_evaluation"] is True
    assert (tmp_path / "data/processed/test_boundary_validation.json").is_file()
