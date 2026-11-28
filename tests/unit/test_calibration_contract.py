"""Synthetic tests for signed handoffs and canonical validation evidence."""
from __future__ import annotations

import base64
import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from development.calibration_contract import (
    CalibrationInputError,
    UnverifiedTrainingHandoffError,
    _canonical_handoff_payload,
    load_verified_training_handoff,
    membership_hash,
    sha256_file,
    validate_split_evidence,
    validate_validation_label_evidence,
    verify_supervisor_signature,
)


def write_file(root, relative_path, content):
    path = root / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def signed_handoff(root, *, test_data_accessed=False):
    private_key = Ed25519PrivateKey.generate()
    public_bytes = private_key.public_key().public_bytes(
        serialization.Encoding.Raw,
        serialization.PublicFormat.Raw,
    )
    key_id = digest(public_bytes)
    model_bytes = b"synthetic-model-payload"
    model_path = write_file(root, "models/candidate.joblib", model_bytes)
    model_manifest = {
        "model_name": "logistic_regression",
        "artifact_sha256": digest(model_bytes),
        "dataset_sha256": "1" * 64,
        "training_split_sha256": "2" * 64,
        "validation_split_sha256": "3" * 64,
        "source_git_commit": "a" * 40,
        "mlflow_run_id": "synthetic-run",
        "test_data_accessed": test_data_accessed,
        "model_version": "0.1",
        "feature_names_and_order": ["feature_a", "feature_b"],
    }
    model_manifest_bytes = json.dumps(
        model_manifest,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    model_manifest_path = write_file(
        root,
        "models/candidate.manifest.json",
        model_manifest_bytes,
    )

    artifact_bytes = {
        "predictions": b"prediction-fixture",
        "validation_labels": b"row_key,target\nuci-000001,0\nuci-000002,1\n",
        "split_manifest": b'{"split":"fixture"}',
        "split_indices": b"source_row_index,row_key,split,duplicate_group_id\n",
        "cv_metrics": b"model_name,status,cv_log_loss_mean,cv_roc_auc_mean\n",
    }
    artifact_paths = {}
    for name, content in artifact_bytes.items():
        suffix = {
            "predictions": "data/validation_predictions.parquet",
            "validation_labels": "data/validation_labels.csv",
            "split_manifest": "data/split_manifest.json",
            "split_indices": "data/split_indices.csv",
            "cv_metrics": "reports/cv_metrics.csv",
        }[name]
        write_file(root, suffix, content)
        artifact_paths[name] = {"path": suffix, "sha256": digest(content)}

    handoff = {
        "schema_version": 1,
        "status": "supervisor_verified",
        "supervisor_login": "project-supervisor",
        "supervisor_key_id": key_id,
        "approval_reference": (
            "https://github.com/example/CreditGuard/pull/20#pullrequestreview-100"
        ),
        "approved_at_utc": "2026-11-28T00:00:00Z",
        "training_commit_sha": "a" * 40,
        "hashes": {
            "dataset_sha256": "1" * 64,
            "training_split_sha256": "2" * 64,
            "validation_split_sha256": "3" * 64,
        },
        "artifacts": artifact_paths,
        "candidates": {
            "logistic_regression": {
                "training_model_identifier": "synthetic-run",
                "model_artifact": {
                    "path": "models/candidate.joblib",
                    "sha256": digest(model_bytes),
                },
                "model_manifest": {
                    "path": "models/candidate.manifest.json",
                    "sha256": digest(model_manifest_bytes),
                },
            }
        },
    }
    handoff["signature"] = base64.b64encode(
        private_key.sign(_canonical_handoff_payload(handoff))
    ).decode("ascii")
    handoff_path = write_file(
        root,
        "artifacts/handoff/training_handoff.json",
        json.dumps(handoff, indent=2).encode(),
    )
    trust_store = {
        "schema_version": 1,
        "trusted_supervisor_keys": [
            {
                "supervisor_login": "project-supervisor",
                "key_id": key_id,
                "public_key_base64": base64.b64encode(public_bytes).decode("ascii"),
            }
        ],
    }
    trust_path = write_file(
        root,
        "config/trusted_supervisor_keys.json",
        json.dumps(trust_store, indent=2).encode(),
    )
    return handoff, handoff_path, trust_path, artifact_paths, model_path, model_manifest_path


def test_signed_training_handoff_verifies_signer_and_artifact_checksums(tmp_path):
    _, _, trust_path, _, model_path, model_manifest_path = signed_handoff(tmp_path)
    verified = load_verified_training_handoff(
        tmp_path,
        tmp_path / "artifacts/handoff/training_handoff.json",
        trust_path,
        sha256_file(trust_path),
    )
    assert verified["model_metadata"]["logistic_regression"]["artifact_path"] == model_path
    assert verified["model_metadata"]["logistic_regression"]["manifest_path"] == model_manifest_path
    assert verified["model_metadata"]["logistic_regression"]["feature_names_and_order"] == [
        "feature_a",
        "feature_b",
    ]
    assert verified["model_metadata"]["logistic_regression"]["model_manifest"][
        "test_data_accessed"
    ] is False
    assert verified["artifacts"]["validation_labels"].is_file()
    assert verified["hashes"]["validation_split_sha256"] == "3" * 64


def test_candidate_manifest_rejects_test_data_accessed(tmp_path):
    _, handoff_path, trust_path, _, _, _ = signed_handoff(
        tmp_path,
        test_data_accessed=True,
    )
    with pytest.raises(UnverifiedTrainingHandoffError, match="test_data_accessed"):
        load_verified_training_handoff(
            tmp_path,
            handoff_path,
            trust_path,
            sha256_file(trust_path),
        )


def test_empty_trust_store_blocks_even_a_handoff_claiming_supervisor_verification(tmp_path):
    handoff, _, _, _, _, _ = signed_handoff(tmp_path)
    empty_store = write_file(
        tmp_path,
        "config/empty-trust-store.json",
        json.dumps({"schema_version": 1, "trusted_supervisor_keys": []}).encode(),
    )
    with pytest.raises(UnverifiedTrainingHandoffError, match="No supervisor signing keys"):
        verify_supervisor_signature(handoff, empty_store, sha256_file(empty_store))


def test_modified_trust_store_is_rejected_before_signature_verification(tmp_path):
    handoff, _, _, _, _, _ = signed_handoff(tmp_path)
    trust_path = tmp_path / "config/trusted_supervisor_keys.json"
    trust_path.write_text(
        json.dumps({"schema_version": 1, "trusted_supervisor_keys": []}),
        encoding="utf-8",
    )
    with pytest.raises(UnverifiedTrainingHandoffError, match="key store"):
        verify_supervisor_signature(handoff, trust_path, "0" * 64)


def test_modified_signed_handoff_is_rejected(tmp_path):
    handoff, _, _, _, _, _ = signed_handoff(tmp_path)
    handoff["hashes"]["dataset_sha256"] = "f" * 64
    trust_path = tmp_path / "config/trusted_supervisor_keys.json"
    with pytest.raises(UnverifiedTrainingHandoffError, match="signature verification failed"):
        verify_supervisor_signature(handoff, trust_path, sha256_file(trust_path))


def test_handoff_artifact_checksum_mismatch_is_rejected(tmp_path):
    _, _, _, _, _, _ = signed_handoff(tmp_path)
    (tmp_path / "data/validation_labels.csv").write_text(
        "row_key,target_label,validation_position\n1,1,0\n",
        encoding="utf-8",
    )
    with pytest.raises(UnverifiedTrainingHandoffError, match="Checksum mismatch"):
        load_verified_training_handoff(
            tmp_path,
            tmp_path / "artifacts/handoff/training_handoff.json",
            tmp_path / "config/trusted_supervisor_keys.json",
            sha256_file(tmp_path / "config/trusted_supervisor_keys.json"),
        )


def split_fixture():
    index_rows = pd.DataFrame(
        {
            "source_row_index": [1, 2, 3, 4, 5, 6],
            "row_key": [
                "uci-000001",
                "uci-000002",
                "uci-000003",
                "uci-000004",
                "uci-000005",
                "uci-000006",
            ],
            "split": ["train", "train", "validation", "validation", "test", "test"],
            "duplicate_group_id": ["a", "b", "c", "d", "e", "f"],
        }
    )
    manifest_splits = {}
    for name in ("train", "validation", "test"):
        part = index_rows.loc[index_rows["split"] == name]
        keys = part["source_row_index"].tolist()
        row_keys = part["row_key"].tolist()
        manifest_splits[name] = {
            "source_row_indices": keys,
            "row_keys": row_keys,
            "membership_sha256": membership_hash(keys),
            "row_key_sha256": membership_hash(row_keys),
            "row_count": len(keys),
        }
    manifest = {
        "source_dataframe_sha256": "1" * 64,
        "split_overlap": False,
        "all_rows_assigned_once": True,
        "splits": manifest_splits,
    }
    hashes = {
        "dataset_sha256": "1" * 64,
        "training_split_sha256": manifest_splits["train"]["membership_sha256"],
        "validation_split_sha256": manifest_splits["validation"]["membership_sha256"],
    }
    return manifest, index_rows, hashes


def test_split_validation_checks_all_partitions_without_label_access():
    manifest, indices, hashes = split_fixture()
    indices = indices.sample(frac=1, random_state=23).reset_index(drop=True)
    keys, groups = validate_split_evidence(manifest, indices, hashes)
    assert keys == ["uci-000003", "uci-000004"]
    assert groups.tolist() == ["c", "d"]


def test_split_validation_rejects_duplicate_groups_crossing_partitions():
    manifest, indices, hashes = split_fixture()
    indices.loc[0, "duplicate_group_id"] = "c"
    with pytest.raises(CalibrationInputError, match="crosses data-split"):
        validate_split_evidence(manifest, indices, hashes)


def test_split_validation_rejects_hash_mismatch():
    manifest, indices, hashes = split_fixture()
    hashes["training_split_sha256"] = "f" * 64
    with pytest.raises(CalibrationInputError, match="Training membership"):
        validate_split_evidence(manifest, indices, hashes)


def test_split_validation_rejects_source_to_canonical_key_mismatch():
    manifest, indices, hashes = split_fixture()
    indices.loc[indices["source_row_index"] == 3, "row_key"] = "uci-999999"
    with pytest.raises(CalibrationInputError, match="canonical row keys"):
        validate_split_evidence(manifest, indices, hashes)


def test_rowwise_label_evidence_is_validated_by_row_key_not_file_order():
    labels = pd.DataFrame(
        {
            "row_key": [
                "uci-000011",
                "uci-000012",
                "uci-000013",
                "uci-000014",
            ],
            "target": [0, 1, 0, 1],
        }
    )
    shuffled = labels.sample(frac=1, random_state=7)
    result = validate_validation_label_evidence(
        shuffled,
        ["uci-000011", "uci-000012", "uci-000013", "uci-000014"],
    )
    assert result["row_key"].tolist() == [
        "uci-000011",
        "uci-000012",
        "uci-000013",
        "uci-000014",
    ]
    assert result["target_label"].tolist() == [0, 1, 0, 1]
    assert result["validation_position"].tolist() == [0, 1, 2, 3]


@pytest.mark.parametrize(
    "frame",
    [
        pd.DataFrame({"row_key": [1], "target": [0]}),
        pd.DataFrame({"row_key": [1, 1], "target": [0, 1]}),
        pd.DataFrame({"row_key": [1, 3], "target": [0, 1]}),
        pd.DataFrame({"row_key": [1, 2], "target": [0, 2]}),
    ],
)
def test_incomplete_or_duplicate_label_evidence_is_rejected(frame):
    with pytest.raises(CalibrationInputError):
        validate_validation_label_evidence(frame, [1, 2])


def test_canonical_label_file_rejects_unregistered_columns():
    labels = pd.DataFrame(
        {
            "row_key": ["uci-000001", "uci-000002"],
            "target": [0, 1],
            "validation_position": [0, 1],
        }
    )
    with pytest.raises(CalibrationInputError, match="exactly row_key,target"):
        validate_validation_label_evidence(labels, ["uci-000001", "uci-000002"])




def test_calibration_runner_requires_protected_trust_store_pin(tmp_path, monkeypatch):
    params_path = write_file(tmp_path, "params.yaml", b"{}\n")
    monkeypatch.delenv("CREDITGUARD_TRUST_STORE_SHA256", raising=False)
    from development.calibrate import run_calibration_from_artifacts

    with pytest.raises(RuntimeError, match="protected CREDITGUARD_TRUST_STORE_SHA256"):
        run_calibration_from_artifacts(
            project_root=tmp_path,
            params_path=params_path,
        )


def test_membership_hash_matches_data_preparation_scalar_normalization():
    from development.calibration_contract import membership_hash

    values = [np.float64(2.5), np.int64(3), np.float64(1.25)]
    normalized = ["2.5", 3, "1.25"]
    normalized.sort(key=lambda value: json.dumps(value, sort_keys=True))
    payload = json.dumps(
        normalized,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    assert membership_hash(values) == digest(payload.encode("utf-8"))
