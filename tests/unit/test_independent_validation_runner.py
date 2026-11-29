"""Fail-closed regression tests for the independent validation CLI."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from validation.runner import ValidationRunnerError, run_independent_validation


class BadPredictions:
    classes_ = np.array([0, 1])

    def predict_proba(self, X):
        return np.full((len(X), 2), np.nan)


class ConstantPredictions:
    classes_ = np.array([0, 1])

    def predict_proba(self, X):
        return np.tile([0.5, 0.5], (len(X), 1))


def _json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fixture(root: Path, model_type=LogisticRegression, leakage=False):
    side, models, config = (root / x for x in ("sidecars", "models", "config"))
    for directory in (side, models, config):
        directory.mkdir(parents=True)
    rng = np.random.default_rng(88)
    tx, vx = rng.normal(size=(120, 2)), rng.normal(size=(80, 2))
    ty = (tx[:, 0] + tx[:, 1] > 0).astype(int)
    vy = (vx[:, 0] + vx[:, 1] > 0).astype(int)
    features, records, partitions = ["f1", "f2"], {}, {}
    for name, X, y in (("train", tx, ty), ("validation", vx, vy)):
        keys = [f"{name}-{i}" for i in range(len(X))]
        groups = [f"{name}-g-{i}" for i in range(len(X))]
        if leakage and name == "validation":
            groups[0] = "train-g-0"
        feature_frame = pd.DataFrame(X, columns=features).assign(row_key=keys)
        frames = {
            f"{name}_features.csv": feature_frame[["row_key", *features]],
            f"{name}_labels.csv": pd.DataFrame({"row_key": keys, "target": y}),
            f"{name}_duplicate_groups.csv": pd.DataFrame(
                {"row_key": keys, "duplicate_group_id": groups}
            ),
        }
        for filename, frame in frames.items():
            path = side / filename
            frame.to_csv(path, index=False)
            records[filename] = {
                "path": filename,
                "sha256": _hash(path),
                "row_count": len(frame),
                "columns": frame.columns.tolist(),
                "key_column": "row_key",
                "unique_row_keys": True,
            }
        membership = hashlib.sha256("\n".join(sorted(keys)).encode()).hexdigest()
        partitions[name] = {
            "row_count": len(keys),
            "unique_row_key_count": len(keys),
            "row_key_membership_sha256": membership,
            "source_index_membership_sha256": (
                "b" * 64 if name == "train" else "c" * 64
            ),
            "feature_columns": features,
            "duplicate_group_ids_aligned_by_row_key": True,
        }
    forbidden_flags = (
        "test_data_exported",
        "test_rows_written",
        "test_features_written",
        "test_labels_written",
        "test_sensitive_attributes_written",
        "test_duplicate_group_ids_written",
    )
    sidecar = {
        "manifest_version": 1,
        "source_revision": "d" * 40,
        "source_dataset_sha256": "a" * 64,
        "feature_schema": {
            "column_count": 2,
            "columns_in_order": features,
            "sensitive_columns_excluded": ["SEX", "MARRIAGE"],
        },
        "partitions": partitions,
        "files": records,
        "security_boundary": {
            "exported_splits": ["train", "validation"],
            **{key: False for key in forbidden_flags},
        },
    }
    sidecar_path = side / "validation_sidecar_manifest.json"
    _json(sidecar_path, sidecar)
    criteria = config / "validation_criteria.yaml"
    criteria.write_text(
        "status: draft\n"
        "selection:\n"
        "  primary_cv_metric: neg_log_loss\n"
        "  secondary_metric: roc_auc\n"
        "  roc_auc_tolerance: 0.005\n"
        "  calibration_slope:\n"
        "    minimum: 0.9\n"
        "    maximum: 1.1\n"
        "acceptance:\n"
        "  minimum_test_roc_auc: null\n"
    )
    if model_type is LogisticRegression:
        estimator = LogisticRegression().fit(pd.DataFrame(tx, columns=features), ty)
    else:
        estimator = model_type()
    artifact = models / "candidate.joblib"
    joblib.dump(estimator, artifact)
    model_meta = {
        "model_name": "candidate",
        "model_version": "0.1",
        "algorithm": model_type.__name__,
        "python_version": platform.python_version(),
        "dependency_versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": importlib.metadata.version("scikit-learn"),
            "joblib": joblib.__version__,
        },
        "training_timestamp_utc": "2026-11-29T00:00:00+00:00",
        "source_git_commit": "e" * 40,
        "dataset_sha256": "a" * 64,
        "training_split_sha256": "b" * 64,
        "validation_split_sha256": "c" * 64,
        "feature_names_and_order": features,
        "artifact_sha256": _hash(artifact),
        "artifact_filename": artifact.name,
        "sensitive_attributes_excluded": ["SEX", "MARRIAGE"],
        "test_data_accessed": False,
        "validation_used_for_search": False,
        "search_configuration": {"seed": 7},
        "best_hyperparameters": {"C": 1.0},
        "cross_validation_metrics": {"cv_roc_auc_mean": 0.7},
    }
    model_manifest = models / "candidate.manifest.json"
    _json(model_manifest, model_meta)
    top = {
        "schema_version": 1,
        "source_revision": "f" * 40,
        "target_definition": {
            "column": "target",
            "positive_label": 1,
            "negative_label": 0,
            "description": "Synthetic default; 1 means default.",
        },
        "sidecar_manifest": {
            "path": "sidecars/validation_sidecar_manifest.json",
            "sha256": _hash(sidecar_path),
        },
        "registered_criteria": {
            "path": "config/validation_criteria.yaml",
            "sha256": _hash(criteria),
        },
        "candidates": [
            {
                "candidate_id": "candidate",
                "artifact_path": "models/candidate.joblib",
                "artifact_sha256": _hash(artifact),
                "model_manifest_path": "models/candidate.manifest.json",
                "model_manifest_sha256": _hash(model_manifest),
            }
        ],
        "options": {"bootstrap_resamples": 100, "bootstrap_seed": 9},
    }
    manifest = root / "input.json"
    _json(manifest, top)
    return manifest, sidecar_path, sidecar, model_manifest, artifact


def _refresh_manifest_hash(manifest: Path, sidecar_path: Path, model_manifest: Path | None = None):
    top = json.loads(manifest.read_text())
    top["sidecar_manifest"]["sha256"] = _hash(sidecar_path)
    if model_manifest:
        top["candidates"][0]["model_manifest_sha256"] = _hash(model_manifest)
    _json(manifest, top)


def test_clean_fixture_is_reproducible_and_emits_hashed_evidence(tmp_path: Path):
    manifest, *_ = _fixture(tmp_path / "fixture")
    a = run_independent_validation(manifest, tmp_path / "a")
    b = run_independent_validation(manifest, tmp_path / "b")
    assert a["status"] == b["status"] == "completed"
    evidence_files = (
        "candidate_metrics.csv",
        "calibration_diagnostics.csv",
        "candidate_comparisons.csv",
    )
    for file in evidence_files:
        assert (tmp_path / "a" / file).read_bytes() == (tmp_path / "b" / file).read_bytes()
    summary = json.loads((tmp_path / "a/validation_summary.json").read_text())
    assert summary["test_data_loaded"] is False and summary["calibrator_fitted"] is False
    assert summary["candidate_selection_performed"] is False
    provenance = json.loads((tmp_path / "a/provenance.json").read_text())
    assert "validation_summary.json" in provenance["evidence_outputs"]
    metrics = pd.read_csv(tmp_path / "a/candidate_metrics.csv")
    assert metrics.roc_auc.between(0, 1).all() and metrics.log_loss.notna().all()


@pytest.mark.parametrize("bad", ["missing", "malformed"])
def test_missing_or_malformed_manifest_fails_closed(tmp_path: Path, bad: str):
    manifest, *_ = _fixture(tmp_path / "fixture")
    if bad == "missing":
        manifest.unlink()
    else:
        manifest.write_text("{broken")
    with pytest.raises(ValidationRunnerError):
        run_independent_validation(manifest, tmp_path / "out")


def test_hash_mismatch_and_missing_candidate_fail_closed(tmp_path: Path):
    manifest, *_ = _fixture(tmp_path / "fixture")
    artifact = tmp_path / "fixture/models/candidate.joblib"
    artifact.write_bytes(artifact.read_bytes() + b"tamper")
    with pytest.raises(ValidationRunnerError, match="SHA256 mismatch"):
        run_independent_validation(manifest, tmp_path / "out")
    artifact.unlink()
    with pytest.raises(ValidationRunnerError, match="does not exist"):
        run_independent_validation(manifest, tmp_path / "out2")


@pytest.mark.parametrize("key,value,expected", [
    ("dataset_sha256", "9" * 64, "source-dataset lineage"),
    ("training_split_sha256", "9" * 64, "training-split provenance"),
    ("feature_names_and_order", ["f2", "f1"], "feature schema/order mismatch"),
])
def test_dataset_split_and_feature_schema_mismatch_fail_closed(
    tmp_path: Path, key, value, expected
):
    manifest, _, _, model, _ = _fixture(tmp_path / "fixture")
    meta = json.loads(model.read_text())
    meta[key] = value
    _json(model, meta)
    sidecar_path = manifest.parent / "sidecars/validation_sidecar_manifest.json"
    _refresh_manifest_hash(manifest, sidecar_path, model)
    with pytest.raises(ValidationRunnerError, match=expected):
        run_independent_validation(manifest, tmp_path / "out")


def test_duplicate_group_leakage_and_bad_sidecar_fail_closed(tmp_path: Path):
    manifest, sidecar_path, sidecar, _, _ = _fixture(tmp_path / "fixture", leakage=True)
    with pytest.raises(ValidationRunnerError, match="Duplicate-group leakage"):
        run_independent_validation(manifest, tmp_path / "leak")
    sidecar_path.write_text("{bad")
    _refresh_manifest_hash(manifest, sidecar_path)
    with pytest.raises(ValidationRunnerError, match="valid JSON"):
        run_independent_validation(manifest, tmp_path / "bad")


def test_non_finite_predictions_are_rejected(tmp_path: Path):
    manifest, *_ = _fixture(tmp_path / "fixture", model_type=BadPredictions)
    with pytest.raises(ValidationRunnerError, match="non-finite/out-of-range"):
        run_independent_validation(manifest, tmp_path / "out")


def test_incomplete_calibration_is_blocked(tmp_path: Path):
    manifest, *_ = _fixture(tmp_path / "fixture", model_type=ConstantPredictions)
    result = run_independent_validation(manifest, tmp_path / "out")
    assert result["status"] == "blocked" and result["calibration_failures"] == ["candidate"]
    diagnostics = pd.read_csv(tmp_path / "out/calibration_diagnostics.csv")
    assert not bool(diagnostics.loc[0, "converged"])


def test_test_partition_declaration_is_rejected(tmp_path: Path):
    manifest, sidecar_path, sidecar, _, _ = _fixture(tmp_path / "fixture")
    sidecar["partitions"]["test"] = {"row_count": 1}
    _json(sidecar_path, sidecar)
    _refresh_manifest_hash(manifest, sidecar_path)
    with pytest.raises(ValidationRunnerError, match="only train and validation"):
        run_independent_validation(manifest, tmp_path / "out")
