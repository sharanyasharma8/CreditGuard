"""Verify the newest frozen real-data training handoff without retraining.

Only train/validation artifacts are used. Every fitted model is loaded and scored
in a fresh isolated Python process with imports from src/development blocked.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

TRAINING_RUN_ID = 46134589735
TRAINING_ARTIFACT_ID = 15260620104
TRAINING_SOURCE_REVISION = "db0e12a2dc0d18d7a3befe2028992bbcc001ecd5"
TRAINING_INTEGRATION_REVISION = "c79791388979f8f40d2722ea1ceb697cca012278"
TRAINING_DATA_BRANCH_REVISION = "28c066294de346c32a53f8ac425fa7f2159f3d7d"
DATA_RUN_ID = 46147611839
DATA_ARTIFACT_ID = 15264840781
DATA_SOURCE_REVISION = "43f4895873ca1b6ca95ab47284f4bdd6e82267a7"
DATA_ARTIFACT_SHA256 = (
    "16d5becb2cd61f3465dab719b6f45b59d2d775a78df8a990660045aa615b33ca"
)
TRAINING_ARTIFACT_SHA256 = (
    "8c55a6120edb20ba06135f20638a72c38d00097556d7d33601daa3e2d4074449"
)
EXPECTED_DATASET_SHA256 = "e0950b3b66ead082139f09b01deddf92900bcd0486562bfe01f06cf9a88162f2"
EXPECTED_TRAINING_SPLIT_SHA256 = (
    "cd6ce7af97867230e4e6754a2f422ceaa44785642c867deb66911056fb61d5b8"
)
EXPECTED_VALIDATION_SPLIT_SHA256 = (
    "c45be8fe273c8d300d2d454a888b8a53cd285302b464ef3eb7bc7b1be2116b1b"
)
EXPECTED_PREDICTIONS_SHA256 = (
    "793af16d422e81891cfd3ac7ec9c85a12f26bb9a2b6cfd36f170fb7857a0c1d8"
)
EXPECTED_LABELS_SHA256 = "94ee8fb84cf206e60328a52b206863ad4146d4736b4ea05adeff0ef2a5dd5552"
EXPECTED_SPLIT_MANIFEST_SHA256 = "da8600ee1cb741323e342bc4ec47f5662c86ee6435de642e2f08742f85969d2e"
EXPECTED_SPLIT_INDICES_SHA256 = "c91211d7418dd19a5e54c0161a89abf3913035fb960a51b47142f4fb33a2e103"
EXPECTED_MODELS = ("logistic_regression", "random_forest", "xgboost")
FEATURES = [
    "LIMIT_BAL", "EDUCATION", "AGE",
    "PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3",
    "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3",
    "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
]
PINNED_VERSIONS = {
    "numpy": "2.4.6",
    "pandas": "3.1.1",
    "scikit-learn": "1.9.1",
    "scipy": "1.17.1",
    "joblib": "1.6.0",
    "xgboost": "3.2.0",
    "pyarrow": "26.0.1",
}
PREDICTION_COLUMNS = [
    "model_name", "row_key", "target_label", "validation_position",
    "raw_probability", "dataset_sha256", "training_split_sha256",
    "validation_split_sha256",
]

CLEAN_SCORE = r"""
import json
import sys
from importlib.abc import MetaPathFinder

class BlockDevelopment(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".", 1)[0] == "development":
            raise ImportError("src/development import blocked in clean scoring process")
        return None

import joblib
import numpy as np
import pandas as pd
sys.meta_path.insert(0, BlockDevelopment())

artifact_path, feature_path, expected_columns_json, output_path = sys.argv[1:]
expected_columns = json.loads(expected_columns_json)
feature_frame = pd.read_csv(feature_path)
if feature_frame.columns.tolist() != ["row_key", *expected_columns]:
    raise RuntimeError("Clean process received an unexpected feature schema")
features = feature_frame.loc[:, expected_columns]
estimator = joblib.load(artifact_path)
if not callable(getattr(estimator, "predict_proba", None)):
    raise RuntimeError("Loaded estimator has no predict_proba method")
if list(getattr(estimator, "feature_names_in_", [])) != expected_columns:
    raise RuntimeError("Loaded estimator feature order does not match the canonical contract")
probabilities = estimator.predict_proba(features)[:, 1]
if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
    raise RuntimeError("Clean-process scoring produced invalid probabilities")
if any(name == "development" or name.startswith("development.") for name in sys.modules):
    raise RuntimeError("A development module was imported during clean scoring")
np.save(output_path, probabilities)
print(json.dumps({
    "status": "verified",
    "rows": int(len(probabilities)),
    "development_import_blocked": True,
    "feature_names_and_order_verified": True
}))
"""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path, description: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {description}: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{description} must be a JSON object")
    return value


def require_hash(path: Path, expected: str, description: str) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {description}: {path}")
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"{description} SHA256 mismatch: {actual} != {expected}")
    return actual


def verify_versions() -> dict[str, str]:
    observed = {}
    for package, expected in PINNED_VERSIONS.items():
        version = importlib.metadata.version(package)
        observed[package] = version
        if version != expected:
            raise RuntimeError(f"{package} version mismatch: {version} != {expected}")
    return observed


def verify_sidecars(data_root: Path, training: dict[str, Any]) -> dict[str, Any]:
    processed = data_root / "data/processed"
    sidecar_dir = processed / "validation_sidecars"
    split_manifest_path = processed / "split_manifest.json"
    split_indices_path = processed / "split_indices.csv"
    labels_path = processed / "validation_labels.csv"
    sidecar_manifest_path = sidecar_dir / "validation_sidecar_manifest.json"

    require_hash(split_manifest_path, EXPECTED_SPLIT_MANIFEST_SHA256, "split manifest")
    require_hash(split_indices_path, EXPECTED_SPLIT_INDICES_SHA256, "split indices")
    require_hash(labels_path, EXPECTED_LABELS_SHA256, "canonical validation labels")

    split_manifest = read_json(split_manifest_path, "split manifest")
    sidecar_manifest = read_json(sidecar_manifest_path, "sidecar manifest")
    dataset_manifest = read_json(
        data_root / "data/raw/dataset_manifest.json", "dataset manifest"
    )

    if sidecar_manifest.get("source_revision") != DATA_SOURCE_REVISION:
        raise ValueError(
            "Data sidecar source revision differs from the selected Data Engineering run"
        )
    if sidecar_manifest.get("source_dataset_sha256") != EXPECTED_DATASET_SHA256:
        raise ValueError("Sidecar source dataset SHA256 mismatch")
    if dataset_manifest.get("dataset_sha256") != training["dataset"]["raw_file_sha256"]:
        raise ValueError(
            "Training and data artifacts disagree on the raw UCI workbook SHA256"
        )
    if (
        dataset_manifest.get("dataset_sha256")
        != "30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933"
    ):
        raise ValueError("Unexpected raw UCI workbook SHA256")
    if split_manifest.get("source_dataframe_sha256") != EXPECTED_DATASET_SHA256:
        raise ValueError("Split manifest source-data SHA256 mismatch")
    if (
        split_manifest.get("split_overlap") is not False
        or split_manifest.get("all_rows_assigned_once") is not True
    ):
        raise ValueError("Split manifest does not attest complete non-overlapping row allocation")
    if split_manifest.get("feature_group_overlap") is not False:
        raise ValueError("Split manifest reports cross-split duplicate-group overlap")
    if (
        sidecar_manifest.get("security_boundary", {}).get("test_data_exported")
        is not False
    ):
        raise ValueError(
            "Data sidecar security boundary does not attest that test data was excluded"
        )

    indices = pd.read_csv(
        split_indices_path,
        usecols=["source_row_index", "row_key", "split", "duplicate_group_id"],
    )
    if (
        len(indices) != 30000
        or indices["row_key"].duplicated().any()
        or indices["source_row_index"].duplicated().any()
    ):
        raise ValueError("Split index row membership is incomplete or duplicated")
    if set(indices["split"].astype(str)) != {"train", "validation", "test"}:
        raise ValueError("Split index does not contain the three expected partitions")
    if (indices.groupby("duplicate_group_id")["split"].nunique() > 1).any():
        raise ValueError("A duplicate feature group crosses split boundaries")

    validation_features = pd.read_csv(sidecar_dir / "validation_features.csv")
    validation_labels = pd.read_csv(sidecar_dir / "validation_labels.csv")
    validation_sensitive = pd.read_csv(sidecar_dir / "validation_sensitive_attributes.csv")
    validation_groups = pd.read_csv(sidecar_dir / "validation_duplicate_groups.csv")
    training_features = pd.read_csv(sidecar_dir / "train_features.csv")
    training_labels = pd.read_csv(sidecar_dir / "train_labels.csv")
    training_sensitive = pd.read_csv(sidecar_dir / "train_sensitive_attributes.csv")
    training_groups = pd.read_csv(sidecar_dir / "train_duplicate_groups.csv")

    if validation_features.columns.tolist() != ["row_key", *FEATURES]:
        raise ValueError(
            "Validation feature sidecar does not match the canonical 21-feature schema"
        )
    if training_features.columns.tolist() != ["row_key", *FEATURES]:
        raise ValueError(
            "Training feature sidecar does not match the canonical 21-feature schema"
        )
    if any(
        column in validation_features.columns
        for column in ("SEX", "MARRIAGE", "target", "ID")
    ):
        raise ValueError("Sensitive/target/ID columns leaked into validation predictors")
    if any(
        column in training_features.columns
        for column in ("SEX", "MARRIAGE", "target", "ID")
    ):
        raise ValueError("Sensitive/target/ID columns leaked into training predictors")
    for frame, name, rows in (
        (validation_features, "validation features", 6000),
        (validation_labels, "validation labels", 6000),
        (validation_sensitive, "validation sensitive attributes", 6000),
        (validation_groups, "validation duplicate groups", 6000),
        (training_features, "training features", 18000),
        (training_labels, "training labels", 18000),
        (training_sensitive, "training sensitive attributes", 18000),
        (training_groups, "training duplicate groups", 18000),
    ):
        if (
            len(frame) != rows
            or frame["row_key"].isna().any()
            or frame["row_key"].duplicated().any()
        ):
            raise ValueError(f"{name} keys or row count are invalid")
    if validation_sensitive.columns.tolist() != ["row_key", "SEX", "MARRIAGE"]:
        raise ValueError("Validation sensitive attributes are not persisted separately")
    if training_sensitive.columns.tolist() != ["row_key", "SEX", "MARRIAGE"]:
        raise ValueError("Training sensitive attributes are not persisted separately")
    if (
        validation_labels.columns.tolist() != ["row_key", "target"]
        or training_labels.columns.tolist() != ["row_key", "target"]
    ):
        raise ValueError("Train/validation label sidecar schemas are invalid")
    for partition_name, frames in (
        (
            "train",
            (training_features, training_labels, training_sensitive, training_groups),
        ),
        (
            "validation",
            (validation_features, validation_labels, validation_sensitive, validation_groups),
        ),
    ):
        key_sequences = [frame["row_key"].astype(str).tolist() for frame in frames]
        if any(
            keys != key_sequences[0] for keys in key_sequences[1:]
        ):
            raise ValueError(f"{partition_name} sidecar row-key ordering is not aligned")

    canonical_labels = pd.read_csv(labels_path)
    if not canonical_labels["row_key"].astype(str).equals(
        validation_labels["row_key"].astype(str)
    ):
        raise ValueError("Validation sidecar label keys differ from canonical labels")
    if not np.array_equal(
        canonical_labels["target"].to_numpy(),
        validation_labels["target"].to_numpy(),
    ):
        raise ValueError("Validation sidecar labels differ from canonical labels")

    validation_keys = validation_labels["row_key"].astype(str).tolist()
    manifest_keys = split_manifest["splits"]["validation"]["row_keys"]
    if validation_keys != [str(value) for value in manifest_keys]:
        raise ValueError(
            "Validation sidecar labels do not follow canonical split-manifest order"
        )

    for partition_name, exported_groups in (
        ("train", training_groups),
        ("validation", validation_groups),
    ):
        partition_indices = indices.loc[
            indices["split"].astype(str) == partition_name
        ].copy()
        partition_indices["row_key"] = partition_indices["row_key"].astype(str)
        indexed_group = (
            partition_indices.set_index("row_key")["duplicate_group_id"].astype(str)
        )
        exported_group = (
            exported_groups.set_index("row_key")["duplicate_group_id"].astype(str)
        )
        if not indexed_group.sort_index().equals(exported_group.sort_index()):
            raise ValueError(
                f"{partition_name} duplicate-group sidecar differs from split indices"
            )

    if set(training_features.row_key.astype(str)) & set(validation_features.row_key.astype(str)):
        raise ValueError("Training/validation feature row keys overlap")
    if (
        set(training_groups.duplicate_group_id.astype(str))
        & set(validation_groups.duplicate_group_id.astype(str))
    ):
        raise ValueError("Training/validation duplicate-group IDs overlap")

    file_hashes = {}
    for filename, metadata in sidecar_manifest.get("files", {}).items():
        path = sidecar_dir / filename
        actual = require_hash(path, metadata["sha256"], f"sidecar {filename}")
        file_hashes[filename] = actual
        if len(pd.read_csv(path)) != metadata["row_count"]:
            raise ValueError(f"Sidecar row count differs from manifest: {filename}")

    return {
        "data_workflow_run_id": DATA_RUN_ID,
        "data_artifact_id": DATA_ARTIFACT_ID,
        "data_artifact_sha256": DATA_ARTIFACT_SHA256,
        "data_source_revision": DATA_SOURCE_REVISION,
        "training_data_branch_revision": TRAINING_DATA_BRANCH_REVISION,
        "training_and_data_source_revisions_differ": True,
        "dataset_sha256": EXPECTED_DATASET_SHA256,
        "split_manifest_sha256": EXPECTED_SPLIT_MANIFEST_SHA256,
        "split_indices_sha256": EXPECTED_SPLIT_INDICES_SHA256,
        "validation_labels_sha256": EXPECTED_LABELS_SHA256,
        "train_rows": len(training_features),
        "validation_rows": len(validation_features),
        "test_rows_in_split_index_only": int((indices["split"].astype(str) == "test").sum()),
        "sensitive_columns_separate": True,
        "sensitive_columns_excluded_from_predictors": ["SEX", "MARRIAGE"],
        "sidecar_file_sha256": file_hashes,
        "sidecar_security_boundary": sidecar_manifest["security_boundary"],
        "duplicate_groups_cross_split": False,
    }


def run_clean_process(
    artifact_path: Path,
    features_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [
            sys.executable, "-I", "-c", CLEAN_SCORE,
            str(artifact_path),
            str(features_path),
            json.dumps(FEATURES),
            str(output_path),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=300,
    )
    probabilities = np.load(output_path)
    return {
        "process_result": json.loads(result.stdout.strip().splitlines()[-1]),
        "probabilities": probabilities,
    }


def verify_handoff(
    training_root: Path, data_root: Path, output_path: Path
) -> dict[str, Any]:
    versions = verify_versions()
    provenance_path = training_root / "reports/training_run_provenance.json"
    provenance = read_json(provenance_path, "training provenance")
    if (
        provenance.get("status") != "completed"
        or provenance.get("test_data_accessed") is not False
    ):
        raise ValueError("Training provenance is incomplete or reports test-data access")
    if (
        provenance.get("integration", {}).get("model_branch_sha")
        != TRAINING_SOURCE_REVISION
    ):
        raise ValueError("Training provenance model source revision mismatch")
    if provenance.get("integration", {}).get("model_branch") != "phase1/model-development":
        raise ValueError("Unexpected training model branch")
    if (
        provenance.get("integration", {}).get("local_integration_commit")
        != TRAINING_INTEGRATION_REVISION
    ):
        raise ValueError("Training integration commit mismatch")
    if (
        provenance.get("integration", {}).get("data_branch_sha")
        != TRAINING_DATA_BRANCH_REVISION
    ):
        raise ValueError("Training's recorded data branch revision mismatch")
    if (
        provenance.get("validation_export", {}).get("calibration_performed")
        is not False
    ):
        raise ValueError("Training provenance does not attest raw uncalibrated probabilities")
    if (
        provenance.get("validation_export", {}).get("selection_or_champion_declared")
        is not False
    ):
        raise ValueError("Training provenance unexpectedly claims champion selection")

    dataset_manifest_path = training_root / "data/raw/dataset_manifest.json"
    split_manifest_path = training_root / "data/processed/split_manifest.json"
    predictions_path = training_root / "data/processed/validation_predictions.parquet"
    predictions_hash = require_hash(
        predictions_path, EXPECTED_PREDICTIONS_SHA256, "validation prediction Parquet"
    )
    require_hash(split_manifest_path, EXPECTED_SPLIT_MANIFEST_SHA256, "training split manifest")
    require_hash(
        dataset_manifest_path,
        provenance["output_sha256"]["data/raw/dataset_manifest.json"],
        "training dataset manifest",
    )

    dataset_manifest = read_json(dataset_manifest_path, "training dataset manifest")
    if dataset_manifest.get("dataset_sha256") != provenance["dataset"]["raw_file_sha256"]:
        raise ValueError("Training dataset manifest and provenance raw-file hash differ")
    if provenance["dataset"]["source_dataframe_sha256"] != EXPECTED_DATASET_SHA256:
        raise ValueError("Training prepared-data hash mismatch")
    if (
        provenance["split_hashes"]["train"]["membership_sha256"]
        != EXPECTED_TRAINING_SPLIT_SHA256
    ):
        raise ValueError("Training split membership hash mismatch")
    if (
        provenance["split_hashes"]["validation"]["membership_sha256"]
        != EXPECTED_VALIDATION_SPLIT_SHA256
    ):
        raise ValueError("Validation split membership hash mismatch")
    split_manifest = read_json(split_manifest_path, "training split manifest")
    if split_manifest.get("source_dataframe_sha256") != EXPECTED_DATASET_SHA256:
        raise ValueError("Training split manifest source-data hash mismatch")

    data_evidence = verify_sidecars(data_root, provenance)
    predictions = pd.read_parquet(predictions_path)
    if predictions.columns.tolist() != PREDICTION_COLUMNS:
        raise ValueError("Validation prediction Parquet schema mismatch")
    labels = pd.read_csv(data_root / "data/processed/validation_labels.csv")
    if labels.columns.tolist() != ["row_key", "target"] or len(labels) != 6000:
        raise ValueError("Canonical validation labels have an invalid schema or row count")
    labels["row_key"] = labels["row_key"].astype(str)
    if labels["row_key"].duplicated().any() or labels["target"].isna().any():
        raise ValueError("Canonical validation labels contain duplicate keys or missing targets")
    labels_by_key = labels.set_index("row_key")["target"]
    expected_keys = labels["row_key"].tolist()

    model_records = {item["model_name"]: item for item in provenance["models"]}
    if set(model_records) != set(EXPECTED_MODELS):
        raise ValueError("Training provenance candidate set is incomplete")
    model_results = []
    for model_name in EXPECTED_MODELS:
        record = model_records[model_name]
        artifact_path = training_root / record["artifact_path"]
        manifest_path = training_root / record["manifest_path"]
        artifact_hash = require_hash(
            artifact_path, record["artifact_sha256"], f"{model_name} estimator"
        )
        manifest_hash = require_hash(
            manifest_path, record["manifest_sha256"], f"{model_name} manifest"
        )
        model_manifest = read_json(manifest_path, f"{model_name} model manifest")
        if model_manifest.get("artifact_sha256") != artifact_hash:
            raise ValueError(f"{model_name} estimator hash differs from its manifest")
        if model_manifest.get("source_git_commit") != TRAINING_INTEGRATION_REVISION:
            raise ValueError(f"{model_name} model manifest source commit mismatch")
        if (
            model_manifest.get("test_data_accessed") is not False
            or model_manifest.get("validation_used_for_search") is not False
        ):
            raise ValueError(f"{model_name} manifest violates the test/validation boundary")
        if model_manifest.get("feature_names_and_order") != FEATURES:
            raise ValueError(f"{model_name} manifest feature contract mismatch")
        if model_manifest.get("artifact_format") != "sklearn.pipeline.Pipeline":
            raise ValueError(f"{model_name} artifact is not a portable sklearn Pipeline")
        if model_manifest.get("artifact_steps") != ["preprocessor", "model"]:
            raise ValueError(f"{model_name} artifact pipeline steps are unexpected")

        saved = predictions.loc[predictions["model_name"].astype(str) == model_name].copy()
        if len(saved) != 6000 or saved["row_key"].astype(str).duplicated().any():
            raise ValueError(f"{model_name} saved validation prediction rows are incomplete")
        saved["row_key"] = saved["row_key"].astype(str)
        saved = saved.sort_values("validation_position", kind="stable")
        if saved["row_key"].tolist() != expected_keys:
            raise ValueError(
                f"{model_name} prediction row keys/order differ from validation labels"
            )
        if saved["validation_position"].tolist() != list(range(6000)):
            raise ValueError(f"{model_name} validation positions are not consecutive")
        if not np.array_equal(
            saved["target_label"].to_numpy(),
            labels_by_key.reindex(expected_keys).to_numpy(),
        ):
            raise ValueError(
                f"{model_name} embedded prediction labels differ from canonical validation labels"
            )
        saved_probabilities = saved["raw_probability"].to_numpy(dtype=float)
        if (
            not np.isfinite(saved_probabilities).all()
            or ((saved_probabilities < 0) | (saved_probabilities > 1)).any()
        ):
            raise ValueError(f"{model_name} saved raw probabilities are invalid")

        clean_path = output_path.parent / f"{model_name}_clean_probabilities.npy"
        clean = run_clean_process(
            artifact_path,
            data_root / "data/processed/validation_sidecars/validation_features.csv",
            clean_path,
        )
        reproduced = clean["probabilities"]
        if reproduced.shape != (6000,) or not np.allclose(
            reproduced, saved_probabilities, rtol=0, atol=1e-12
        ):
            raise ValueError(
                (
                    f"{model_name} clean-process predictions do not reproduce "
                    "the frozen validation export"
                )
            )
        model_results.append({
            "model_name": model_name,
            "artifact_sha256": artifact_hash,
            "manifest_sha256": manifest_hash,
            "mlflow_run_id": record["mlflow_run_id"],
            "clean_process_rows": int(len(reproduced)),
            "prediction_parity_rows": int(len(reproduced)),
            "max_absolute_probability_difference": float(
                np.max(np.abs(reproduced - saved_probabilities))
            ),
            "development_import_blocked": clean["process_result"][
                "development_import_blocked"
            ],
            "feature_names_and_order_verified": clean["process_result"][
                "feature_names_and_order_verified"
            ],
            "artifact_format": model_manifest["artifact_format"],
            "artifact_steps": model_manifest["artifact_steps"],
            "generalization_gap": model_manifest.get("generalization_gap"),
        })

    report = {
        "status": "verified",
        "workflow_run_id": int(os.environ.get("GITHUB_RUN_ID", "0")),
        "workflow_commit": os.environ.get("GITHUB_SHA", "unknown"),
        "training_workflow_run_id": TRAINING_RUN_ID,
        "training_artifact_id": TRAINING_ARTIFACT_ID,
        "training_artifact_sha256": TRAINING_ARTIFACT_SHA256,
        "training_source_revision": TRAINING_SOURCE_REVISION,
        "training_model_branch_sha": TRAINING_SOURCE_REVISION,
        "training_integration_revision": TRAINING_INTEGRATION_REVISION,
        "training_data_branch_revision": TRAINING_DATA_BRANCH_REVISION,
        "data_workflow_run_id": DATA_RUN_ID,
        "data_artifact_id": DATA_ARTIFACT_ID,
        "data_artifact_sha256": DATA_ARTIFACT_SHA256,
        "data_source_revision": DATA_SOURCE_REVISION,
        "data_revision_matches_training_integration": False,
        "dataset_sha256": EXPECTED_DATASET_SHA256,
        "prepared_dataframe_sha256": EXPECTED_DATASET_SHA256,
        "training_split_sha256": EXPECTED_TRAINING_SPLIT_SHA256,
        "validation_split_sha256": EXPECTED_VALIDATION_SPLIT_SHA256,
        "validation_rows": 6000,
        "canonical_feature_names_and_order": FEATURES,
        "validation_prediction_parquet_sha256": predictions_hash,
        "validation_label_sha256": EXPECTED_LABELS_SHA256,
        "split_manifest_sha256": EXPECTED_SPLIT_MANIFEST_SHA256,
        "split_indices_sha256": EXPECTED_SPLIT_INDICES_SHA256,
        "environment_versions": versions,
        "all_estimators_loaded_in_fresh_isolated_processes": True,
        "all_artifacts_loaded_in_clean_processes": True,
        "development_package_imported_during_scoring": False,
        "development_package_imported": False,
        "all_validation_predictions_reproduced": True,
        "max_absolute_prediction_difference": max(
            item["max_absolute_probability_difference"] for item in model_results
        ),
        "test_labels_features_predictions_or_metrics_read": False,
        "test_labels_or_metrics_accessed": False,
        "calibration_performed": False,
        "thresholds_tuned": False,
        "champion_selected": False,
        "sensitive_attributes_separate_from_predictors": True,
        "data_integrity": data_evidence,
        "models": model_results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-artifact-dir", type=Path, required=True)
    parser.add_argument("--data-artifact-dir", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()
    report = verify_handoff(args.training_artifact_dir, args.data_artifact_dir, args.output_json)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
