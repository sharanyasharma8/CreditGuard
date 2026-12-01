"""Focused tests for the top-level sidecar evidence verifier."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from common.data_schemas import MODEL_FEATURE_COLUMNS
from scripts.build_evidence_manifest import (
    EvidenceManifestError,
    _verify_sidecar_contents,
)


def _membership_hash(keys: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(keys)).encode("utf-8")).hexdigest()


def _write_sidecar(
    root: Path,
    filename: str,
    frame: pd.DataFrame,
) -> dict[str, Any]:
    directory = root / "data" / "processed" / "validation_sidecars"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    payload = frame.to_csv(index=False, lineterminator="\n").encode("utf-8")
    path.write_bytes(payload)
    return {
        "path": filename,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "row_count": len(frame),
        "columns": frame.columns.tolist(),
        "key_column": "row_key",
        "unique_row_keys": bool(frame["row_key"].is_unique),
    }


def _sidecar_fixture(
    root: Path,
    *,
    validation_keys: list[str] | None = None,
    train_group_ids: list[str] | None = None,
    validation_group_ids: list[str] | None = None,
    train_feature_keys: list[str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Create only train/validation sidecars; no test-partition files exist."""
    validation_keys = validation_keys or ["row-validation-01", "row-validation-02"]
    train_keys = ["row-train-01", "row-train-02"]
    train_group_ids = train_group_ids or ["a" * 64, "b" * 64]
    validation_group_ids = validation_group_ids or ["c" * 64, "d" * 64]
    train_feature_keys = train_feature_keys or train_keys

    records: dict[str, Any] = {}
    partitions: dict[str, Any] = {}
    split_partitions: dict[str, Any] = {}

    for name, keys, group_ids, feature_keys in (
        ("train", train_keys, train_group_ids, train_feature_keys),
        (
            "validation",
            validation_keys,
            validation_group_ids,
            validation_keys,
        ),
    ):
        feature_values = {
            column: [index + (0 if key.endswith("01") else 2) for key in feature_keys]
            for index, column in enumerate(MODEL_FEATURE_COLUMNS)
        }
        frames = {
            f"{name}_features.csv": pd.DataFrame(
                {"row_key": feature_keys, **feature_values}
            ),
            f"{name}_labels.csv": pd.DataFrame(
                {"row_key": keys, "target": [0, 1]}
            ),
            f"{name}_sensitive_attributes.csv": pd.DataFrame(
                {"row_key": keys, "SEX": [1, 2], "MARRIAGE": [1, 2]}
            ),
            f"{name}_duplicate_groups.csv": pd.DataFrame(
                {"row_key": keys, "duplicate_group_id": group_ids}
            ),
        }
        for filename, frame in frames.items():
            records[filename] = _write_sidecar(root, filename, frame)

        source_membership = hashlib.sha256(f"{name}-source-membership".encode()).hexdigest()
        partitions[name] = {
            "row_count": len(keys),
            "row_key_membership_sha256": _membership_hash(keys),
            "source_index_membership_sha256": source_membership,
        }
        split_partitions[name] = {
            "row_count": len(keys),
            "membership_sha256": source_membership,
        }

    manifest = {
        "files": records,
        "partitions": partitions,
    }
    split = {"splits": split_partitions}
    return manifest, split


def test_evidence_sidecar_verifier_checks_row_keyed_schema_and_hashes(
    tmp_path: Path,
) -> None:
    manifest, split = _sidecar_fixture(tmp_path)

    hashes = _verify_sidecar_contents(tmp_path, manifest, split)

    assert len(hashes) == 8
    assert all(len(digest) == 64 for digest in hashes.values())


def test_evidence_sidecar_verifier_rejects_row_key_order_mismatch(
    tmp_path: Path,
) -> None:
    manifest, split = _sidecar_fixture(
        tmp_path,
        train_feature_keys=["row-train-02", "row-train-01"],
    )

    with pytest.raises(EvidenceManifestError, match="Row-key order differs"):
        _verify_sidecar_contents(tmp_path, manifest, split)


def test_evidence_sidecar_verifier_rejects_groups_crossing_train_validation(
    tmp_path: Path,
) -> None:
    shared_group = "a" * 64
    manifest, split = _sidecar_fixture(
        tmp_path,
        train_group_ids=[shared_group, "b" * 64],
        validation_group_ids=[shared_group, "d" * 64],
    )

    with pytest.raises(EvidenceManifestError, match="crosses the train/validation boundary"):
        _verify_sidecar_contents(tmp_path, manifest, split)
