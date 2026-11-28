"""Synthetic producer-to-calibration-reader contract tests.

All signed keys, predictions, labels, model bytes and manifests in this module
are generated under pytest's temporary directory. This is interface evidence,
not project training or calibration evidence.
"""
from __future__ import annotations

import base64
import hashlib
import json

import numpy as np
import pandas as pd
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from development.calibrate import (
    PlattCalibrator,
    persist_calibrator,
    run_calibration_from_artifacts,
)
from development.calibration_contract import (
    MODEL_CANDIDATES,
    MODEL_FEATURE_ORDER,
    _canonical_handoff_payload,
    load_verified_training_handoff,
    membership_hash,
    sha256_file,
)


def _write_bytes(root, relative_path, content):
    path = root / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def _write_json(root, relative_path, value):
    content = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")
    return _write_bytes(root, relative_path, content)


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _producer_shaped_handoff(root):
    """Write the same five-artifact schema and candidate manifest shape as training."""
    dataset_sha = hashlib.sha256(b"synthetic-only-source-dataset").hexdigest()
    integration_commit = "c" * 40
    training_source_revision = "d" * 40
    data_branch_sha = "e" * 40

    split_rows = []
    split_definitions = (
        ("train", 20),
        ("validation", 100),
        ("test", 20),
    )
    source_index = 0
    split_records = {}
    for split_name, row_count in split_definitions:
        source_indices = list(range(source_index, source_index + row_count))
        row_keys = [f"synthetic-{value:04d}" for value in source_indices]
        split_rows.extend(
            {
                "source_row_index": row_index,
                "row_key": row_key,
                "split": split_name,
                "duplicate_group_id": f"group-{row_index:04d}",
            }
            for row_index, row_key in zip(source_indices, row_keys)
        )
        split_records[split_name] = {
            "source_row_indices": source_indices,
            "row_keys": row_keys,
            "membership_sha256": membership_hash(source_indices),
            "row_key_sha256": membership_hash(row_keys),
            "row_count": row_count,
        }
        source_index += row_count

    split_indices = pd.DataFrame(split_rows)
    split_index_path = root / "data/processed/split_indices.csv"
    split_index_path.parent.mkdir(parents=True, exist_ok=True)
    split_indices.to_csv(split_index_path, index=False)

    split_manifest = {
        "source_dataframe_sha256": dataset_sha,
        "split_overlap": False,
        "all_rows_assigned_once": True,
        "row_count": len(split_indices),
        "splits": split_records,
    }
    split_manifest_path = _write_json(
        root,
        "data/processed/split_manifest.json",
        split_manifest,
    )

    validation_keys = split_records["validation"]["row_keys"]
    labels = np.tile(np.array([0, 1], dtype=np.int64), 50)
    label_frame = pd.DataFrame({"row_key": validation_keys, "target": labels})
    label_path = root / "data/processed/validation_labels.csv"
    label_frame.to_csv(label_path, index=False)

    training_split_sha = split_records["train"]["membership_sha256"]
    validation_split_sha = split_records["validation"]["membership_sha256"]
    rng = np.random.default_rng(17)
    predictions = []
    for candidate_index, model_name in enumerate(MODEL_CANDIDATES):
        noise = rng.normal(0.0, 0.10 + candidate_index * 0.01, len(labels))
        probability = np.clip(0.18 + 0.62 * labels + noise, 0.01, 0.99)
        predictions.extend(
            {
                "model_name": model_name,
                "row_key": row_key,
                "target_label": int(target),
                "validation_position": position,
                "raw_probability": float(probability[position]),
                "dataset_sha256": dataset_sha,
                "training_split_sha256": training_split_sha,
                "validation_split_sha256": validation_split_sha,
            }
            for position, (row_key, target) in enumerate(zip(validation_keys, labels))
        )
    prediction_frame = pd.DataFrame(predictions)
    prediction_path = root / "data/processed/validation_predictions.parquet"
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    prediction_frame.to_parquet(prediction_path, index=False)

    cv_frame = pd.DataFrame(
        {
            "model_name": list(MODEL_CANDIDATES),
            "status": ["trained"] * 3,
            "cv_folds": [5] * 3,
            "cv_log_loss_mean": [0.48, 0.44, 0.43],
            "cv_roc_auc_mean": [0.71, 0.75, 0.76],
        }
    )
    cv_path = root / "reports/tables/model_cv_comparison.csv"
    cv_path.parent.mkdir(parents=True, exist_ok=True)
    cv_frame.to_csv(cv_path, index=False)

    artifact_paths = {
        "predictions": prediction_path,
        "validation_labels": label_path,
        "split_manifest": split_manifest_path,
        "split_indices": split_index_path,
        "cv_metrics": cv_path,
    }
    artifact_records = {
        name: {
            "path": str(path.relative_to(root)),
            "sha256": _digest(path),
        }
        for name, path in artifact_paths.items()
    }

    candidates = {}
    model_paths = {}
    for model_name in MODEL_CANDIDATES:
        model_bytes = f"synthetic-only-model:{model_name}".encode("utf-8")
        model_path = _write_bytes(
            root,
            f"models/{model_name}.joblib",
            model_bytes,
        )
        model_manifest = {
            "model_name": model_name,
            "artifact_sha256": _digest(model_path),
            "dataset_sha256": dataset_sha,
            "training_split_sha256": training_split_sha,
            "validation_split_sha256": validation_split_sha,
            "source_git_commit": integration_commit,
            "mlflow_run_id": f"synthetic-mlflow-{model_name}",
            "test_data_accessed": False,
            "validation_used_for_search": False,
            "model_version": "synthetic-0.0.1",
            "feature_names_and_order": list(MODEL_FEATURE_ORDER),
        }
        manifest_path = _write_json(
            root,
            f"models/{model_name}.manifest.json",
            model_manifest,
        )
        candidates[model_name] = {
            "training_model_identifier": f"synthetic-mlflow-{model_name}",
            "model_artifact": {
                "path": str(model_path.relative_to(root)),
                "sha256": _digest(model_path),
            },
            "model_manifest": {
                "path": str(manifest_path.relative_to(root)),
                "sha256": _digest(manifest_path),
            },
        }
        model_paths[model_name] = model_path

    private_key = Ed25519PrivateKey.generate()
    public_bytes = private_key.public_key().public_bytes(
        serialization.Encoding.Raw,
        serialization.PublicFormat.Raw,
    )
    key_id = hashlib.sha256(public_bytes).hexdigest()
    trust_store_path = _write_json(
        root,
        "config/trusted_supervisor_keys.json",
        {
            "schema_version": 1,
            "trusted_supervisor_keys": [
                {
                    "supervisor_login": "synthetic-test-supervisor",
                    "key_id": key_id,
                    "public_key_base64": base64.b64encode(public_bytes).decode("ascii"),
                }
            ],
        },
    )

    handoff = {
        "schema_version": 1,
        "status": "supervisor_verified",
        "supervisor_login": "synthetic-test-supervisor",
        "supervisor_key_id": key_id,
        "approval_reference": "https://github.com/synthetic-tests/CreditGuard/pull/999",
        "approved_at_utc": "2026-11-28T00:00:00Z",
        "training_commit_sha": integration_commit,
        "training_source_revision": training_source_revision,
        "integration_provenance": {
            "model_branch": "phase1/model-development",
            "model_branch_sha": training_source_revision,
            "data_branch": "phase1/data-engineering",
            "data_branch_sha": data_branch_sha,
            "local_integration_commit": integration_commit,
            "training_workflow_run_id": 12345,
            "training_artifact_id": 23456,
            "training_archive_sha256": "1" * 64,
            "verification_workflow_run_id": 34567,
            "verification_artifact_id": 45678,
            "verification_archive_sha256": "2" * 64,
        },
        "hashes": {
            "dataset_sha256": dataset_sha,
            "training_split_sha256": training_split_sha,
            "validation_split_sha256": validation_split_sha,
        },
        "artifacts": artifact_records,
        "candidates": candidates,
    }
    handoff["signature"] = base64.b64encode(
        private_key.sign(_canonical_handoff_payload(handoff))
    ).decode("ascii")
    handoff_path = _write_json(
        root,
        "artifacts/handoff/training_handoff.json",
        handoff,
    )
    return handoff_path, trust_store_path, model_paths


def test_producer_shaped_artifacts_round_trip_through_calibration_reader(
    tmp_path,
    monkeypatch,
):
    """Exercise producer-shaped files through the reader using synthetic data."""
    handoff_path, trust_store_path, model_paths = _producer_shaped_handoff(tmp_path)
    monkeypatch.setenv(
        "CREDITGUARD_TRUST_STORE_SHA256",
        sha256_file(trust_store_path),
    )

    _write_bytes(
        tmp_path,
        "params.yaml",
        b"reproducibility:\n  random_seed: 17\n"
        b"threshold_selection:\n  false_negative_cost: 5.0\n"
        b"  false_positive_cost: 1.0\n",
    )
    _write_bytes(
        tmp_path,
        "config/validation_criteria.yaml",
        b"status: draft\n",
    )

    verified = load_verified_training_handoff(
        tmp_path,
        handoff_path,
        trust_store_path,
        sha256_file(trust_store_path),
    )
    assert verified["handoff"]["training_commit_sha"] == "c" * 40
    assert verified["handoff"]["training_source_revision"] == "d" * 40
    for model_name in MODEL_CANDIDATES:
        metadata = verified["model_metadata"][model_name]
        assert metadata["source_git_commit"] == "c" * 40
        assert metadata["training_source_revision"] == "d" * 40
        assert metadata["integration_provenance"]["data_branch_sha"] == "e" * 40

    outputs = run_calibration_from_artifacts(
        project_root=tmp_path,
        handoff_path=handoff_path,
        trusted_keys_path=trust_store_path,
        params_path=tmp_path / "params.yaml",
        output_dir=tmp_path / "reports",
        calibrated_artifact_dir=tmp_path / "models/calibrated",
        n_splits=5,
    )

    oof = pd.read_csv(outputs["calibration_oof_predictions"])
    comparison = pd.read_csv(outputs["calibration_comparison"])
    selected_methods = pd.read_csv(outputs["selected_calibration_methods"])
    assert len(oof) == 3 * 100
    assert set(oof["model_name"]) == set(MODEL_CANDIDATES)
    assert oof.groupby("model_name")["row_key"].nunique().to_dict() == {
        name: 100 for name in MODEL_CANDIDATES
    }
    assert set(comparison["model_name"]) == set(MODEL_CANDIDATES)
    assert len(comparison) == 3 * len(MODEL_CANDIDATES)
    assert set(selected_methods["model_name"]) == set(MODEL_CANDIDATES)

    candidate_selection = pd.read_csv(outputs["development_candidate_selection"])
    assert candidate_selection["selection_status"].eq("blocked").all()

    for manifest_path in (tmp_path / "models/calibrated").glob("*_manifest.json"):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["serving_approved"] is False
        assert manifest["source_git_commit"] == "c" * 40
        assert manifest["training_source_revision"] == "d" * 40
        assert manifest["integration_provenance"]["data_branch_sha"] == "e" * 40

    assert all(path.is_file() for path in model_paths.values())
    assert all(path.is_relative_to(tmp_path) for path in model_paths.values())


def test_synthetic_sidecar_preserves_both_training_revisions(tmp_path):
    """Keep manifest provenance distinct without changing serving JSON."""
    original_model = _write_bytes(
        tmp_path,
        "models/synthetic-logistic-regression.joblib",
        b"synthetic-only-model-bytes",
    )
    probabilities = np.linspace(0.1, 0.9, 100)
    labels = np.tile(np.array([0, 1], dtype=np.int64), 50)
    calibrator = PlattCalibrator().fit(probabilities, labels)

    artifact_path, manifest_path = persist_calibrator(
        calibrator,
        output_dir=tmp_path / "models/calibrated",
        model_name="logistic_regression",
        model_version="synthetic-0.0.1",
        original_model_path=original_model,
        original_model_sha256=sha256_file(original_model),
        model_manifest_sha256="a" * 64,
        training_model_identifier="synthetic-mlflow-run",
        dataset_sha256="b" * 64,
        training_split_sha256="c" * 64,
        validation_split_sha256="d" * 64,
        validation_labels_sha256="e" * 64,
        split_manifest_sha256="f" * 64,
        validation_predictions_sha256="0" * 64,
        feature_names_and_order=MODEL_FEATURE_ORDER,
        oof_metrics={
            "validation_rows": 100,
            "duplicate_groups": 100,
            "folds": 5,
        },
        threshold=0.5,
        threshold_objective={"name": "synthetic-test-only"},
        false_negative_cost=5.0,
        false_positive_cost=1.0,
        random_seed=17,
        source_commit="1" * 40,
        training_source_revision="2" * 40,
        integration_provenance={
            "model_branch": "phase1/model-development",
            "model_branch_sha": "2" * 40,
            "data_branch": "phase1/data-engineering",
            "data_branch_sha": "3" * 40,
            "local_integration_commit": "1" * 40,
            "training_workflow_run_id": 12,
            "training_artifact_id": 23,
            "training_archive_sha256": "4" * 64,
            "verification_workflow_run_id": 34,
            "verification_artifact_id": 45,
            "verification_archive_sha256": "5" * 64,
        },
    )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    serving_artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert manifest["source_git_commit"] == "1" * 40
    assert manifest["training_source_revision"] == "2" * 40
    assert manifest["integration_provenance"]["data_branch_sha"] == "3" * 40
    assert manifest["serving_approved"] is False
    assert set(serving_artifact) == {
        "schema_version",
        "method",
        "clip",
        "parameters",
    }
