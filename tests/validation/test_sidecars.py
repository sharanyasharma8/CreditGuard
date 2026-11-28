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



def _sidecar_manifest_fixture(root):
    import json

    from validation.sidecars import MODEL_FEATURE_COLUMNS

    sidecar_dir = root / "validation_sidecars"
    sidecar_dir.mkdir(parents=True)
    dataset_hash = "d" * 64
    revision = "fixture-revision"
    split_keys = {
        "train": ["uci-00001", "uci-00002"],
        "validation": ["uci-00003", "uci-00004"],
    }
    source_indices = {"train": [1, 2], "validation": [3, 4]}
    groups = {
        "train": ["train-group-1", "train-group-2"],
        "validation": ["validation-group-1", "validation-group-2"],
    }

    def membership_hash(values):
        import json

        normalized = sorted(values, key=lambda value: json.dumps(value, sort_keys=True))
        return hashlib.sha256(
            json.dumps(normalized, separators=(",", ":")).encode()
        ).hexdigest()

    def row_key_hash(values):
        return hashlib.sha256("\n".join(sorted(values)).encode()).hexdigest()

    file_records = {}
    partition_records = {}
    for partition in ("train", "validation"):
        keys = split_keys[partition]
        feature_values = []
        partition_offset = 0 if partition == "train" else 1000
        for offset in range(2):
            row = {}
            for column_index, column in enumerate(MODEL_FEATURE_COLUMNS):
                row[column] = float(partition_offset + 10 * (offset + 1) + column_index)
            row["AGE"] = 25 + offset
            row["EDUCATION"] = 1 + offset
            feature_values.append(row)
        frames = {
            f"{partition}_features.csv": pd.DataFrame(
                [{"row_key": key, **values} for key, values in zip(keys, feature_values)]
            ),
            f"{partition}_labels.csv": pd.DataFrame(
                {"row_key": keys, "target": [0, 1]}
            ),
            f"{partition}_sensitive_attributes.csv": pd.DataFrame(
                {"row_key": keys, "SEX": [1, 2], "MARRIAGE": [1, 2]}
            ),
            f"{partition}_duplicate_groups.csv": pd.DataFrame(
                {"row_key": keys, "duplicate_group_id": groups[partition]}
            ),
        }
        for filename, frame in frames.items():
            path = sidecar_dir / filename
            frame.to_csv(path, index=False, lineterminator="\n")
            file_records[filename] = {
                "path": filename,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "row_count": len(frame),
                "columns": frame.columns.tolist(),
                "key_column": "row_key",
                "unique_row_keys": True,
            }
        partition_records[partition] = {
            "row_count": 2,
            "unique_row_key_count": 2,
            "row_key_membership_sha256": row_key_hash(keys),
            "source_index_membership_sha256": membership_hash(source_indices[partition]),
            "feature_columns": list(MODEL_FEATURE_COLUMNS),
            "sensitive_columns": ["SEX", "MARRIAGE"],
            "duplicate_group_ids_aligned_by_row_key": True,
        }

    security = {
        "exported_splits": ["train", "validation"],
        "test_data_exported": False,
        "test_rows_written": False,
        "test_features_written": False,
        "test_labels_written": False,
        "test_sensitive_attributes_written": False,
        "test_duplicate_group_ids_written": False,
    }
    manifest = {
        "manifest_version": 1,
        "source_revision": revision,
        "source_dataset_sha256": dataset_hash,
        "feature_schema": {
            "column_count": 21,
            "columns_in_order": list(MODEL_FEATURE_COLUMNS),
            "sensitive_columns_excluded": ["SEX", "MARRIAGE"],
        },
        "partitions": partition_records,
        "files": file_records,
        "alignment_checks": {
            "features_labels_sensitive_attributes_groups_aligned_by_row_key": True,
            "row_keys_unique_within_each_partition": True,
            "duplicate_group_ids_aligned_by_row_key": True,
        },
        "security_boundary": security,
    }
    (sidecar_dir / "validation_sidecar_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

    indices = pd.DataFrame([
        {
            "source_row_index": 1,
            "row_key": "uci-00001",
            "split": "train",
            "duplicate_group_id": groups["train"][0],
        },
        {
            "source_row_index": 2,
            "row_key": "uci-00002",
            "split": "train",
            "duplicate_group_id": groups["train"][1],
        },
        {
            "source_row_index": 3,
            "row_key": "uci-00003",
            "split": "validation",
            "duplicate_group_id": groups["validation"][0],
        },
        {
            "source_row_index": 4,
            "row_key": "uci-00004",
            "split": "validation",
            "duplicate_group_id": groups["validation"][1],
        },
        {
            "source_row_index": 5,
            "row_key": "uci-00005",
            "split": "test",
            "duplicate_group_id": "test-only-membership",
        },
    ])
    indices_path = root / "split_indices.csv"
    indices.to_csv(indices_path, index=False, lineterminator="\n")

    split_manifest = {
        "source_dataframe_sha256": dataset_hash,
        "all_rows_assigned_once": True,
        "split_overlap": False,
        "splits": {
            partition: {
                "row_count": 2,
                "membership_sha256": partition_records[partition]["source_index_membership_sha256"],
                "row_keys": split_keys[partition],
            }
            for partition in ("train", "validation")
        },
    }
    split_manifest_path = root / "split_manifest.json"
    split_manifest_path.write_text(
        json.dumps(split_manifest, indent=2) + "\n", encoding="utf-8"
    )
    expected = {
        "expected_source_revision": revision,
        "expected_dataset_sha256": dataset_hash,
        "expected_training_split_sha256": (
            partition_records["train"]["source_index_membership_sha256"]
        ),
        "expected_validation_split_sha256": (
            partition_records["validation"]["source_index_membership_sha256"]
        ),
        "expected_split_manifest_sha256": hashlib.sha256(
            split_manifest_path.read_bytes()
        ).hexdigest(),
        "expected_split_indices_sha256": hashlib.sha256(indices_path.read_bytes()).hexdigest(),
    }
    return sidecar_dir, split_manifest_path, indices_path, expected


def test_top_level_sidecar_manifest_reader_verifies_and_aligns_every_file(tmp_path):
    sidecar_dir, split_manifest, split_indices, expected = _sidecar_manifest_fixture(tmp_path)
    manifest, partitions = sidecars.read_validation_sidecar_manifest(
        sidecar_dir, split_manifest, split_indices, **expected
    )
    assert manifest["manifest_version"] == 1
    assert set(manifest["files"]) == {
        f"{partition}_{kind}.csv"
        for partition in ("train", "validation")
        for kind in ("features", "labels", "sensitive_attributes", "duplicate_groups")
    }
    assert partitions["train"]["row_count"] == 2
    assert partitions["validation"]["row_count"] == 2
    assert partitions["train"]["X"].columns.tolist() == list(sidecars.MODEL_FEATURE_COLUMNS)
    assert set(partitions["train"]["duplicate_group_ids"]).isdisjoint(
        set(partitions["validation"]["duplicate_group_ids"])
    )


def test_manifest_reader_rejects_wrong_manifest_version_and_source_revision(tmp_path):
    import json

    sidecar_dir, split_manifest, split_indices, expected = _sidecar_manifest_fixture(tmp_path)
    manifest_path = sidecar_dir / "validation_sidecar_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["manifest_version"] = 2
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(sidecars.SidecarValidationError, match="version"):
        sidecars.read_validation_sidecar_manifest(
            sidecar_dir, split_manifest, split_indices, **expected
        )

    manifest["manifest_version"] = 1
    manifest["source_revision"] = "wrong-revision"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(sidecars.SidecarValidationError, match="source revision"):
        sidecars.read_validation_sidecar_manifest(
            sidecar_dir, split_manifest, split_indices, **expected
        )


def test_manifest_reader_rejects_feature_order_and_extra_file_records(tmp_path):
    import json

    sidecar_dir, split_manifest, split_indices, expected = _sidecar_manifest_fixture(tmp_path)
    manifest_path = sidecar_dir / "validation_sidecar_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["feature_schema"]["columns_in_order"].reverse()
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(sidecars.SidecarValidationError, match="feature order"):
        sidecars.read_validation_sidecar_manifest(
            sidecar_dir, split_manifest, split_indices, **expected
        )

    manifest["feature_schema"]["columns_in_order"] = list(sidecars.MODEL_FEATURE_COLUMNS)
    manifest["files"]["test_features.csv"] = {}
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(sidecars.SidecarValidationError, match="exactly the eight"):
        sidecars.read_validation_sidecar_manifest(
            sidecar_dir, split_manifest, split_indices, **expected
        )


def test_manifest_reader_checks_file_sha_row_count_columns_and_key_assertion(tmp_path):
    import json

    sidecar_dir, split_manifest, split_indices, expected = _sidecar_manifest_fixture(tmp_path)
    manifest_path = sidecar_dir / "validation_sidecar_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["files"]["train_labels.csv"]["sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(sidecars.SidecarValidationError, match="SHA256 mismatch"):
        sidecars.read_validation_sidecar_manifest(
            sidecar_dir, split_manifest, split_indices, **expected
        )

    manifest["files"]["train_labels.csv"]["sha256"] = hashlib.sha256(
        (sidecar_dir / "train_labels.csv").read_bytes()
    ).hexdigest()
    manifest["files"]["train_labels.csv"]["row_count"] = 99
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(sidecars.SidecarValidationError, match="row-count assertion"):
        sidecars.read_validation_sidecar_manifest(
            sidecar_dir, split_manifest, split_indices, **expected
        )


def test_manifest_reader_checks_membership_hashes_and_group_disjointness(tmp_path):
    import json

    sidecar_dir, split_manifest, split_indices, expected = _sidecar_manifest_fixture(tmp_path)
    manifest_path = sidecar_dir / "validation_sidecar_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["partitions"]["validation"]["source_index_membership_sha256"] = "f" * 64
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(sidecars.SidecarValidationError, match="source-index hash"):
        sidecars.read_validation_sidecar_manifest(
            sidecar_dir, split_manifest, split_indices, **expected
        )

    sidecar_dir, split_manifest, split_indices, expected = _sidecar_manifest_fixture(
        tmp_path / "disjoint"
    )
    groups_path = sidecar_dir / "validation_duplicate_groups.csv"
    groups = pd.read_csv(groups_path)
    groups.loc[0, "duplicate_group_id"] = "train-group-1"
    groups.to_csv(groups_path, index=False)
    validation_features_path = sidecar_dir / "validation_features.csv"
    validation_features = pd.read_csv(validation_features_path)
    train_features = pd.read_csv(sidecar_dir / "train_features.csv")
    validation_features.loc[0, list(sidecars.MODEL_FEATURE_COLUMNS)] = (
        train_features.loc[0, list(sidecars.MODEL_FEATURE_COLUMNS)].to_numpy()
    )
    validation_features.to_csv(validation_features_path, index=False)
    manifest_path = sidecar_dir / "validation_sidecar_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["files"]["validation_duplicate_groups.csv"]["sha256"] = hashlib.sha256(
        groups_path.read_bytes()
    ).hexdigest()
    manifest["files"]["validation_features.csv"]["sha256"] = hashlib.sha256(
        validation_features_path.read_bytes()
    ).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    indices = pd.read_csv(split_indices)
    indices.loc[
        (indices["split"] == "validation")
        & (indices["row_key"] == "uci-00003"),
        "duplicate_group_id",
    ] = "train-group-1"
    indices.to_csv(split_indices, index=False)
    expected["expected_split_indices_sha256"] = hashlib.sha256(
        split_indices.read_bytes()
    ).hexdigest()
    with pytest.raises(sidecars.SidecarValidationError, match="overlap"):
        sidecars.read_validation_sidecar_manifest(
            sidecar_dir, split_manifest, split_indices, **expected
        )


def test_manifest_reader_rejects_test_boundary_and_test_files(tmp_path):
    import json

    sidecar_dir, split_manifest, split_indices, expected = _sidecar_manifest_fixture(tmp_path)
    manifest_path = sidecar_dir / "validation_sidecar_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["security_boundary"]["test_labels_written"] = True
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(sidecars.SidecarValidationError, match="train/validation-only"):
        sidecars.read_validation_sidecar_manifest(
            sidecar_dir, split_manifest, split_indices, **expected
        )

    manifest["security_boundary"]["test_labels_written"] = False
    manifest_path.write_text(json.dumps(manifest))
    (sidecar_dir / "test_labels.csv").write_text("row_key,target\nuci-00005,1\n")
    with pytest.raises(sidecars.SidecarValidationError, match="test sidecar"):
        sidecars.read_validation_sidecar_manifest(
            sidecar_dir, split_manifest, split_indices, **expected
        )
