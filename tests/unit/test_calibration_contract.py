"""Synthetic tests for signed handoffs and canonical validation evidence."""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

import development.calibration_contract as calibration_contract

from development.calibration_contract import (
    CalibrationInputError,
    UnverifiedTrainingHandoffError,
    _canonical_handoff_payload,
    _load_verified_training_handoff,
    _verify_supervisor_signature_with_pin,
    membership_hash,
    sha256_file,
    validate_split_evidence,
    validate_validation_label_evidence,
)


def write_file(root, relative_path, content):
    path = root / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def signed_handoff(
    root,
    *,
    manifest_overrides=None,
    remove_manifest_fields=(),
    candidate_names=("logistic_regression", "random_forest", "xgboost"),
    artifact_names=(
        "predictions",
        "validation_labels",
        "split_manifest",
        "split_indices",
        "cv_metrics",
    ),
):
    private_key = Ed25519PrivateKey.generate()
    public_bytes = private_key.public_key().public_bytes(
        serialization.Encoding.Raw,
        serialization.PublicFormat.Raw,
    )
    key_id = digest(public_bytes)
    feature_names = [
        "LIMIT_BAL", "EDUCATION", "AGE",
        "PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
        "BILL_AMT1", "BILL_AMT2", "BILL_AMT3",
        "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
        "PAY_AMT1", "PAY_AMT2", "PAY_AMT3",
        "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
    ]
    candidates = {}
    model_paths = {}
    manifest_paths = {}
    for model_name in candidate_names:
        model_id = f"synthetic-run-{model_name}"
        model_bytes = f"synthetic-model-payload:{model_name}".encode()
        model_path = write_file(root, f"models/{model_name}.joblib", model_bytes)
        model_manifest = {
            "model_name": model_name,
            "artifact_sha256": digest(model_bytes),
            "dataset_sha256": "1" * 64,
            "training_split_sha256": "2" * 64,
            "validation_split_sha256": "3" * 64,
            "source_git_commit": "a" * 40,
            "mlflow_run_id": model_id,
            "test_data_accessed": False,
            "validation_used_for_search": False,
            "model_version": "0.1",
            "feature_names_and_order": feature_names,
        }
        model_manifest.update(manifest_overrides or {})
        for field in remove_manifest_fields:
            model_manifest.pop(field, None)
        model_manifest_bytes = json.dumps(
            model_manifest,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        manifest_path = write_file(
            root,
            f"models/{model_name}.manifest.json",
            model_manifest_bytes,
        )
        candidates[model_name] = {
            "training_model_identifier": model_id,
            "model_artifact": {
                "path": str(model_path.relative_to(root)),
                "sha256": digest(model_bytes),
            },
            "model_manifest": {
                "path": str(manifest_path.relative_to(root)),
                "sha256": digest(model_manifest_bytes),
            },
        }
        model_paths[model_name] = model_path
        manifest_paths[model_name] = manifest_path

    all_artifacts = {
        "predictions": ("data/validation_predictions.parquet", b"prediction-fixture"),
        "validation_labels": (
            "data/validation_labels.csv",
            b"row_key,target\nuci-000001,0\nuci-000002,1\n",
        ),
        "split_manifest": ("data/split_manifest.json", b'{"split":"fixture"}'),
        "split_indices": (
            "data/split_indices.csv",
            b"source_row_index,row_key,split,duplicate_group_id\n",
        ),
        "cv_metrics": (
            "reports/cv_metrics.csv",
            b"model_name,status,cv_folds,cv_log_loss_mean,cv_roc_auc_mean\n",
        ),
        "unexpected": ("data/unexpected.txt", b"unexpected"),
    }
    artifact_paths = {}
    for name in artifact_names:
        relative_path, content = all_artifacts[name]
        write_file(root, relative_path, content)
        artifact_paths[name] = {"path": relative_path, "sha256": digest(content)}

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
        "training_source_revision": "b" * 40,
        "integration_provenance": {
            "model_branch": "phase1/model-development",
            "model_branch_sha": "b" * 40,
            "data_branch": "phase1/data-engineering",
            "data_branch_sha": "c" * 40,
            "local_integration_commit": "a" * 40,
            "training_workflow_run_id": 12345,
            "training_artifact_id": 23456,
            "training_archive_sha256": "4" * 64,
            "verification_workflow_run_id": 34567,
            "verification_artifact_id": 45678,
            "verification_archive_sha256": "5" * 64,
        },
        "hashes": {
            "dataset_sha256": "1" * 64,
            "training_split_sha256": "2" * 64,
            "validation_split_sha256": "3" * 64,
        },
        "artifacts": artifact_paths,
        "candidates": candidates,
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
    first_model_name = next(iter(model_paths), None)
    return (
        handoff,
        handoff_path,
        trust_path,
        artifact_paths,
        model_paths.get(first_model_name),
        manifest_paths.get(first_model_name),
    )


def test_signed_training_handoff_verifies_signer_and_artifact_checksums(tmp_path):
    _, _, trust_path, _, model_path, model_manifest_path = signed_handoff(tmp_path)
    verified = _load_verified_training_handoff(
        tmp_path,
        tmp_path / "artifacts/handoff/training_handoff.json",
        trust_path,
        sha256_file(trust_path),
    )
    assert verified["model_metadata"]["logistic_regression"]["artifact_path"] == model_path
    assert verified["model_metadata"]["logistic_regression"]["manifest_path"] == model_manifest_path
    assert set(verified["model_metadata"]) == {
        "logistic_regression",
        "random_forest",
        "xgboost",
    }
    assert verified["model_metadata"]["logistic_regression"]["feature_names_and_order"] == [
        "LIMIT_BAL", "EDUCATION", "AGE",
        "PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
        "BILL_AMT1", "BILL_AMT2", "BILL_AMT3",
        "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
        "PAY_AMT1", "PAY_AMT2", "PAY_AMT3",
        "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
    ]
    assert verified["model_metadata"]["logistic_regression"]["model_manifest"][
        "test_data_accessed"
    ] is False
    assert verified["artifacts"]["validation_labels"].is_file()
    assert verified["hashes"]["validation_split_sha256"] == "3" * 64
    assert verified["model_metadata"]["logistic_regression"]["source_git_commit"] == "a" * 40
    assert verified["model_metadata"]["logistic_regression"]["training_source_revision"] == "b" * 40
    integration = verified["model_metadata"]["logistic_regression"]["integration_provenance"]
    assert integration["data_branch_sha"] == "c" * 40


def test_candidate_manifest_rejects_test_data_accessed(tmp_path):
    _, handoff_path, trust_path, _, _, _ = signed_handoff(
        tmp_path,
        manifest_overrides={"test_data_accessed": True},
    )
    with pytest.raises(UnverifiedTrainingHandoffError, match="test_data_accessed"):
        _load_verified_training_handoff(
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
        _verify_supervisor_signature_with_pin(handoff, empty_store, sha256_file(empty_store))



def test_unknown_supervisor_signer_is_rejected(tmp_path):
    handoff, _, trust_path, _, _, _ = signed_handoff(tmp_path)
    handoff["supervisor_login"] = "untrusted-signer"
    with pytest.raises(UnverifiedTrainingHandoffError, match="not present"):
        _verify_supervisor_signature_with_pin(
            handoff, trust_path, sha256_file(trust_path)
        )


def test_missing_trust_store_is_rejected(tmp_path):
    handoff, _, trust_path, _, _, _ = signed_handoff(tmp_path)
    trust_path.unlink()
    with pytest.raises(UnverifiedTrainingHandoffError, match="No trusted-supervisor key store"):
        _verify_supervisor_signature_with_pin(handoff, trust_path, "0" * 64)


def test_modified_trust_store_is_rejected_before_signature_verification(tmp_path):
    handoff, _, _, _, _, _ = signed_handoff(tmp_path)
    trust_path = tmp_path / "config/trusted_supervisor_keys.json"
    trust_path.write_text(
        json.dumps({"schema_version": 1, "trusted_supervisor_keys": []}),
        encoding="utf-8",
    )
    with pytest.raises(UnverifiedTrainingHandoffError, match="key store"):
        _verify_supervisor_signature_with_pin(handoff, trust_path, "0" * 64)


def test_signed_handoff_requires_complete_integration_provenance(tmp_path):
    handoff, _, trust_path, _, _, _ = signed_handoff(tmp_path)
    handoff.pop("integration_provenance")
    with pytest.raises(UnverifiedTrainingHandoffError, match="missing fields"):
        _verify_supervisor_signature_with_pin(handoff, trust_path, sha256_file(trust_path))


def test_signed_handoff_rejects_mismatched_integration_commit_role(tmp_path):
    handoff, _, trust_path, _, _, _ = signed_handoff(tmp_path)
    handoff["integration_provenance"]["local_integration_commit"] = "9" * 40
    with pytest.raises(UnverifiedTrainingHandoffError, match="does not match"):
        _verify_supervisor_signature_with_pin(handoff, trust_path, sha256_file(trust_path))


def test_signed_handoff_requires_separate_training_source_revision(tmp_path):
    handoff, _, trust_path, _, _, _ = signed_handoff(tmp_path)
    handoff.pop("training_source_revision")
    with pytest.raises(UnverifiedTrainingHandoffError, match="missing fields"):
        _verify_supervisor_signature_with_pin(handoff, trust_path, sha256_file(trust_path))


def test_modified_signed_handoff_is_rejected(tmp_path):
    handoff, _, _, _, _, _ = signed_handoff(tmp_path)
    handoff["hashes"]["dataset_sha256"] = "f" * 64
    trust_path = tmp_path / "config/trusted_supervisor_keys.json"
    with pytest.raises(UnverifiedTrainingHandoffError, match="signature verification failed"):
        _verify_supervisor_signature_with_pin(handoff, trust_path, sha256_file(trust_path))


@pytest.mark.parametrize(
    "artifact_name",
    ["predictions", "validation_labels", "split_manifest", "split_indices", "cv_metrics"],
)
def test_each_handoff_artifact_checksum_is_verified(tmp_path, artifact_name):
    _, _, trust_path, artifact_paths, _, _ = signed_handoff(tmp_path)
    artifact_path = tmp_path / artifact_paths[artifact_name]["path"]
    artifact_path.write_bytes(b"modified-after-signing")
    with pytest.raises(
        UnverifiedTrainingHandoffError,
        match=f"Checksum mismatch for handoff artifact {artifact_name}",
    ):
        _load_verified_training_handoff(
            tmp_path,
            tmp_path / "artifacts/handoff/training_handoff.json",
            trust_path,
            sha256_file(trust_path),
        )


@pytest.mark.parametrize(
    ("file_kind", "candidate"),
    [
        ("model_artifact", "logistic_regression"),
        ("model_artifact", "random_forest"),
        ("model_artifact", "xgboost"),
        ("model_manifest", "logistic_regression"),
        ("model_manifest", "random_forest"),
        ("model_manifest", "xgboost"),
    ],
)
def test_each_candidate_artifact_and_manifest_file_checksum_is_verified(
    tmp_path, file_kind, candidate
):
    _, _, trust_path, _, _, _ = signed_handoff(tmp_path)
    handoff = json.loads(
        (tmp_path / "artifacts/handoff/training_handoff.json").read_text(
            encoding="utf-8"
        )
    )
    relative_path = handoff["candidates"][candidate][file_kind]["path"]
    target = tmp_path / relative_path
    target.write_bytes(b"changed-after-signed-handoff")
    with pytest.raises(
        UnverifiedTrainingHandoffError,
        match=f"Checksum mismatch for handoff artifact {candidate}",
    ):
        _load_verified_training_handoff(
            tmp_path,
            tmp_path / "artifacts/handoff/training_handoff.json",
            trust_path,
            sha256_file(trust_path),
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("model_name", "unknown_model"),
        ("artifact_sha256", "f" * 64),
        ("dataset_sha256", "f" * 64),
        ("training_split_sha256", "f" * 64),
        ("validation_split_sha256", "f" * 64),
        ("source_git_commit", "b" * 40),
        ("mlflow_run_id", "different-run"),
        ("test_data_accessed", True),
        ("validation_used_for_search", True),
        ("model_version", ""),
        ("feature_names_and_order", ["AGE", "LIMIT_BAL"]),
    ],
)
def test_each_candidate_manifest_field_is_bound_to_the_signed_handoff(
    tmp_path, field, value
):
    _, handoff_path, trust_path, _, _, _ = signed_handoff(
        tmp_path,
        manifest_overrides={field: value},
    )
    with pytest.raises(UnverifiedTrainingHandoffError):
        _load_verified_training_handoff(
            tmp_path,
            handoff_path,
            trust_path,
            sha256_file(trust_path),
        )


@pytest.mark.parametrize(
    "field",
    ["test_data_accessed", "validation_used_for_search"],
)
def test_each_required_manifest_safety_field_must_be_present(tmp_path, field):
    _, handoff_path, trust_path, _, _, _ = signed_handoff(
        tmp_path,
        remove_manifest_fields=(field,),
    )
    with pytest.raises(UnverifiedTrainingHandoffError, match=field):
        _load_verified_training_handoff(
            tmp_path,
            handoff_path,
            trust_path,
            sha256_file(trust_path),
        )


@pytest.mark.parametrize(
    "candidate_names",
    [
        ("logistic_regression", "random_forest"),
        ("logistic_regression", "xgboost"),
        ("random_forest", "xgboost"),
        ("logistic_regression", "random_forest", "xgboost", "extra"),
    ],
)
def test_handoff_must_include_exactly_the_three_registered_candidates(
    tmp_path, candidate_names
):
    _, handoff_path, trust_path, _, _, _ = signed_handoff(
        tmp_path,
        candidate_names=candidate_names,
    )
    with pytest.raises(UnverifiedTrainingHandoffError, match="exactly the three"):
        _load_verified_training_handoff(
            tmp_path,
            handoff_path,
            trust_path,
            sha256_file(trust_path),
        )


@pytest.mark.parametrize(
    "artifact_names",
    [
        ("validation_labels", "split_manifest", "split_indices", "cv_metrics"),
        (
            "predictions",
            "validation_labels",
            "split_manifest",
            "split_indices",
            "cv_metrics",
            "unexpected",
        ),
    ],
)
def test_handoff_must_contain_exactly_the_five_registered_artifacts(
    tmp_path, artifact_names
):
    _, handoff_path, trust_path, _, _, _ = signed_handoff(
        tmp_path,
        artifact_names=artifact_names,
    )
    with pytest.raises(
        UnverifiedTrainingHandoffError,
        match="Handoff artifacts must be exactly",
    ):
        _load_verified_training_handoff(
            tmp_path,
            handoff_path,
            trust_path,
            sha256_file(trust_path),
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




def test_calibration_runner_requires_protected_github_actions_runtime(monkeypatch):
    from development.calibration_contract import load_verified_training_handoff
    from development.calibration_security import CalibrationAuthorizationError

    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.delenv("ACTIONS_ID_TOKEN_REQUEST_URL", raising=False)
    monkeypatch.delenv("ACTIONS_ID_TOKEN_REQUEST_TOKEN", raising=False)
    with pytest.raises(CalibrationAuthorizationError, match="outside the protected"):
        load_verified_training_handoff()


@pytest.mark.parametrize(
    "frame",
    [
        pd.DataFrame({
            "model_name": ["logistic_regression", "random_forest"],
            "status": ["trained", "trained"],
            "cv_folds": [5, 5],
            "cv_log_loss_mean": [0.4, 0.5],
            "cv_roc_auc_mean": [0.7, 0.8],
        }),
        pd.DataFrame({
            "model_name": ["logistic_regression", "random_forest", "xgboost", "xgboost"],
            "status": ["trained"] * 4,
            "cv_folds": [5] * 4,
            "cv_log_loss_mean": [0.4, 0.5, 0.6, 0.7],
            "cv_roc_auc_mean": [0.7, 0.8, 0.9, 0.8],
        }),
        pd.DataFrame({
            "model_name": ["logistic_regression", "random_forest", "xgboost"],
            "status": ["trained", "failed", "trained"],
            "cv_folds": [5] * 3,
            "cv_log_loss_mean": [0.4, 0.5, 0.6],
            "cv_roc_auc_mean": [0.7, 0.8, 0.9],
        }),
        pd.DataFrame({
            "model_name": ["logistic_regression", "random_forest", "xgboost"],
            "status": ["trained"] * 3,
            "cv_folds": [5] * 3,
            "cv_log_loss_mean": [0.4, float("nan"), 0.6],
            "cv_roc_auc_mean": [0.7, 0.8, 0.9],
        }),
        pd.DataFrame({
            "model_name": ["logistic_regression", "random_forest", "xgboost"],
            "status": ["trained"] * 3,
            "cv_folds": [5] * 3,
            "cv_log_loss_mean": [0.4, 0.5, 0.6],
            "cv_roc_auc_mean": [0.7, 1.1, 0.9],
        }),
        pd.DataFrame({
            "model_name": ["logistic_regression", "random_forest", "xgboost"],
            "status": ["trained"] * 3,
            "cv_folds": [4, 5, 5],
            "cv_log_loss_mean": [0.4, 0.5, 0.6],
            "cv_roc_auc_mean": [0.7, 0.8, 0.9],
        }),
    ],
)
def test_cv_metrics_artifact_rejects_missing_duplicate_untrained_or_invalid_rows(frame):
    from development.calibration_contract import validate_cv_metrics_artifact

    with pytest.raises(CalibrationInputError):
        validate_cv_metrics_artifact(frame)


def test_cv_metrics_artifact_validates_all_candidates_without_ranking():
    from development.calibration_contract import validate_cv_metrics_artifact

    frame = pd.DataFrame(
        {
            "model_name": ["xgboost", "logistic_regression", "random_forest"],
            "status": ["trained"] * 3,
            "cv_folds": [5, 5, 5],
            "cv_log_loss_mean": [0.42, 0.47, 0.43],
            "cv_roc_auc_mean": [0.78, 0.72, 0.77],
        }
    )
    checked = validate_cv_metrics_artifact(frame)
    assert checked["model_name"].tolist() == [
        "logistic_regression",
        "random_forest",
        "xgboost",
    ]
    assert checked["cv_log_loss_mean"].tolist() == [0.47, 0.43, 0.42]
    assert checked["cv_roc_auc_mean"].tolist() == [0.72, 0.77, 0.78]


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


def test_registered_threshold_costs_and_empirical_acceptance_fields_are_unchanged():
    from pathlib import Path

    import yaml

    root = Path(__file__).resolve().parents[2]
    params = yaml.safe_load((root / "params.yaml").read_text(encoding="utf-8"))
    criteria = yaml.safe_load(
        (root / "config/validation_criteria.yaml").read_text(encoding="utf-8")
    )
    assert params["threshold_selection"]["false_negative_cost"] == 5.0
    assert params["threshold_selection"]["false_positive_cost"] == 1.0
    assert criteria["acceptance"]["minimum_test_roc_auc"] is None
    assert criteria["acceptance"]["maximum_train_test_auc_gap"] is None
    assert criteria["acceptance"]["maximum_subgroup_tpr_gap"] is None



def test_trust_store_replacement_after_hash_cannot_inject_signer(tmp_path, monkeypatch):
    """A path swap after hash verification must not replace the parsed trust root."""
    handoff, _, trust_path, _, _, _ = signed_handoff(tmp_path)
    attacker_private_key = Ed25519PrivateKey.generate()
    attacker_public_bytes = attacker_private_key.public_key().public_bytes(
        serialization.Encoding.Raw,
        serialization.PublicFormat.Raw,
    )
    attacker_key_id = digest(attacker_public_bytes)
    attacker_handoff = json.loads(json.dumps(handoff))
    attacker_handoff["supervisor_login"] = "attacker"
    attacker_handoff["supervisor_key_id"] = attacker_key_id
    attacker_handoff["signature"] = base64.b64encode(
        attacker_private_key.sign(_canonical_handoff_payload(attacker_handoff))
    ).decode("ascii")
    attacker_store = {
        "schema_version": 1,
        "trusted_supervisor_keys": [
            {
                "supervisor_login": "attacker",
                "key_id": attacker_key_id,
                "public_key_base64": base64.b64encode(attacker_public_bytes).decode("ascii"),
            }
        ],
    }
    attacker_store_bytes = json.dumps(attacker_store).encode("utf-8")
    original_store_hash = hashlib.sha256(trust_path.read_bytes()).hexdigest()
    real_sha256_file = calibration_contract.sha256_file
    swapped = False

    def replace_after_hash(path):
        nonlocal swapped
        actual = real_sha256_file(path)
        if Path(path).resolve() == trust_path.resolve():
            swapped = True
            trust_path.write_bytes(attacker_store_bytes)
        return actual

    monkeypatch.setattr(calibration_contract, "sha256_file", replace_after_hash)
    with pytest.raises(UnverifiedTrainingHandoffError):
        _verify_supervisor_signature_with_pin(
            attacker_handoff,
            trust_path,
            original_store_hash,
        )

    # The verifier must use a single read/hash/parse snapshot; the old
    # hash-then-read implementation invoked replace_after_hash and trusted it.
    assert not swapped


def test_candidate_manifest_replacement_after_hash_is_not_parsed(tmp_path, monkeypatch):
    """The parsed candidate metadata must come from the exact hashed bytes."""
    _, handoff_path, trust_path, _, _, manifest_path = signed_handoff(tmp_path)
    original_trust_hash = hashlib.sha256(trust_path.read_bytes()).hexdigest()
    original_sha256_file = calibration_contract.sha256_file
    attacker_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    attacker_manifest["model_version"] = "attacker-substituted-version"
    attacker_manifest_bytes = json.dumps(
        attacker_manifest,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    replaced = False

    def replace_after_hash(path):
        nonlocal replaced
        actual = original_sha256_file(path)
        if Path(path).resolve() == manifest_path.resolve():
            replaced = True
            manifest_path.write_bytes(attacker_manifest_bytes)
        return actual

    monkeypatch.setattr(calibration_contract, "sha256_file", replace_after_hash)
    verified = _load_verified_training_handoff(
        tmp_path,
        handoff_path,
        trust_path,
        original_trust_hash,
    )
    assert verified["model_metadata"]["logistic_regression"]["model_version"] == "0.1"
    assert not replaced



@pytest.mark.parametrize(
    "malformed_store",
    [
        b"{not-json",
        b"[]",
        b'{"schema_version":1,"trusted_supervisor_keys":[null]}',
    ],
)
def test_malformed_trust_store_is_rejected_even_when_its_pin_matches(
    tmp_path,
    malformed_store,
):
    handoff, _, trust_path, _, _, _ = signed_handoff(tmp_path)
    trust_path.write_bytes(malformed_store)

    with pytest.raises(UnverifiedTrainingHandoffError):
        _verify_supervisor_signature_with_pin(
            handoff,
            trust_path,
            hashlib.sha256(malformed_store).hexdigest(),
        )


def test_mismatched_trust_store_pin_is_rejected(tmp_path):
    handoff, _, trust_path, _, _, _ = signed_handoff(tmp_path)

    with pytest.raises(UnverifiedTrainingHandoffError, match="protected SHA256 pin"):
        _verify_supervisor_signature_with_pin(
            handoff,
            trust_path,
            "0" * 64,
        )
