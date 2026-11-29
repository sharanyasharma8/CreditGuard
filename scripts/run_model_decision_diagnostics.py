#!/usr/bin/env python3
"""Reproduce candidate selection, subgroup risk assessment and AGE ablation."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pyarrow
import sklearn
import statsmodels
import xgboost
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from development.train import GroupAwareXGBClassifier  # noqa: E402
from validation.decision_diagnostics import (  # noqa: E402
    CANDIDATES,
    DEFAULT_THRESHOLDS,
    compare_candidates,
    raw_calibration_diagnostics,
    threshold_fairness_sweep,
)
from validation.fairness import (  # noqa: E402
    intersectional_groupings,
    registered_groupings,
    subgroup_calibration_assessment,
    subgroup_risk_profiles,
)
from validation.sidecars import read_validation_sidecar_manifest  # noqa: E402

TRAINING_RUN_ID = 46134589735
TRAINING_ARTIFACT_ID = 15260620104
TRAINING_ARCHIVE_SHA256 = "8c55a6120edb20ba06135f20638a72c38d00097556d7d33601daa3e2d4074449"
TRAINING_SOURCE_REVISION = "db0e12a2dc0d18d7a3befe2028992bbcc001ecd5"
DATA_ENGINEERING_RUN_ID = 46147611839
DATA_ENGINEERING_ARTIFACT_ID = 15264840781
DATA_ENGINEERING_ARCHIVE_SHA256 = "16d5becb2cd61f3465dab719b6f45b59d2d775a78df8a990660045aa615b33ca"
DATA_ENGINEERING_SOURCE_REVISION = "43f4895873ca1b6ca95ab47284f4bdd6e82267a7"
DATASET_SHA256 = "e0950b3b66ead082139f09b01deddf92900bcd0486562bfe01f06cf9a88162f2"
TRAIN_SPLIT_SHA256 = "cd6ce7af97867230e4e6754a2f422ceaa44785642c867deb66911056fb61d5b8"
VALIDATION_SPLIT_SHA256 = "c45be8fe273c8d300d2d454a888b8a53cd285302b464ef3eb7bc7b1be2116b1b"
SPLIT_MANIFEST_SHA256 = "da8600ee1cb741323e342bc4ec47f5662c86ee6435de642e2f08742f85969d2e"
SPLIT_INDICES_SHA256 = "c91211d7418dd19a5e54c0161a89abf3913035fb960a51b47142f4fb33a2e103"
CV_CSV_SHA256 = "b0954b575e480cf1b0b2f4102698f151a330fb859837c7019cbba139525cb28d"
MODEL_SHA256 = {
    "logistic_regression": "aeed79ba3d1c6683494fcab68e4b83781b1669d13f194eaed6000205c0b6d9cd",
    "random_forest": "cc480384984b7ae739e1763260eeea3056bbdcf7a61a7dac45ff97eaff0eff82",
    "xgboost": "448033486bc968cd60498acad9002e3db6be9ba30c6efa771734fed65f3e0b7e",
}


def require(ok: bool, message: str) -> None:
    if not ok:
        raise RuntimeError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(json_safe(value), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def verify_runtime(*, strict_pinned: bool = True) -> dict[str, str]:
    actual = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "joblib": joblib.__version__,
        "pyarrow": pyarrow.__version__,
        "statsmodels": statsmodels.__version__,
    }
    expected = {
        "python": "3.11.18",
        "numpy": "2.4.6",
        "pandas": "3.1.1",
        "scikit_learn": "1.9.1",
        "xgboost": "3.2.0",
        "joblib": "1.6.0",
        "pyarrow": "26.0.1",
        "statsmodels": "0.14.6",
    }
    if strict_pinned:
        require(
            actual == expected,
            f"Artifact-compatible runtime mismatch: actual={actual}, expected={expected}",
        )
    return actual


def load_training_evidence(training: Path) -> tuple[dict[str, Any], pd.DataFrame]:
    provenance_path = training / "reports/training_run_provenance.json"
    cv_path = training / "reports/tables/model_cv_comparison.csv"
    split_manifest = training / "data/processed/split_manifest.json"
    split_indices = training / "data/processed/split_indices.csv"
    require(
        provenance_path.is_file() and cv_path.is_file(),
        "Controlled training provenance/CV output is missing.",
    )
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    require(provenance.get("status") == "completed", "Training run was not completed.")
    require(provenance.get("test_data_accessed") is False, "Training run accessed test data.")
    require(
        provenance.get("dataset", {}).get("source_dataframe_sha256") == DATASET_SHA256,
        "Dataset hash mismatch.",
    )
    require(
        provenance.get("integration", {}).get("model_branch_sha") == TRAINING_SOURCE_REVISION,
        "Training source revision mismatch.",
    )
    export = provenance.get("validation_export", {})
    require(
        export.get("probabilities_are_raw_and_uncalibrated") is True,
        "Validation scores are not attested raw.",
    )
    require(
        export.get("calibration_performed") is False,
        "Unexpected calibration in training artifact.",
    )
    require(
        export.get("selection_or_champion_declared") is False,
        "Training artifact already declares a candidate.",
    )
    require(sha256(cv_path) == CV_CSV_SHA256, "CV comparison CSV hash mismatch.")
    for path, expected in (
        (split_manifest, SPLIT_MANIFEST_SHA256),
        (split_indices, SPLIT_INDICES_SHA256),
    ):
        require(path.is_file() and sha256(path) == expected, f"Split hash mismatch: {path.name}")
    hashes = provenance.get("output_sha256", {})
    require(
        hashes.get("data/processed/split_manifest.json") == SPLIT_MANIFEST_SHA256,
        "Training split manifest provenance hash mismatch.",
    )
    cv = pd.read_csv(cv_path).set_index("model_name")
    require(set(cv.index) == set(CANDIDATES), "CV evidence must cover the three candidates.")
    return provenance, cv


def load_partitions(
    training: Path,
    data_engineering: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    sidecar_dir = data_engineering / "data/processed/validation_sidecars"
    manifest, partitions = read_validation_sidecar_manifest(
        sidecar_dir,
        training / "data/processed/split_manifest.json",
        training / "data/processed/split_indices.csv",
        expected_source_revision=DATA_ENGINEERING_SOURCE_REVISION,
        expected_dataset_sha256=DATASET_SHA256,
        expected_training_split_sha256=TRAIN_SPLIT_SHA256,
        expected_validation_split_sha256=VALIDATION_SPLIT_SHA256,
        expected_split_manifest_sha256=SPLIT_MANIFEST_SHA256,
        expected_split_indices_sha256=SPLIT_INDICES_SHA256,
    )
    train = partitions["train"]
    val = partitions["validation"]
    require(train["row_count"] == 18000, "Expected 18,000 training records.")
    require(val["row_count"] == 6000, "Expected 6,000 validation records.")
    for name, partition in (("train", train), ("validation", val)):
        require(
            partition["feature_columns"] == list(partition["X"].columns),
            f"{name} sidecar feature schema mismatch.",
        )
        require(
            partition["provenance"]["dataset_sha256"] == DATASET_SHA256,
            f"{name} sidecar dataset provenance mismatch.",
        )
        require(
            partition["sensitive"].columns.tolist() == ["SEX", "MARRIAGE"],
            f"{name} sidecar sensitive columns mismatch.",
        )
        require(
            len(partition["y"]) == len(partition["X"])
            and len(partition["duplicate_group_ids"]) == len(partition["X"]),
            f"{name} sidecar partitions are misaligned.",
        )
        require(set(partition["y"].unique()) == {0, 1}, f"{name} labels must contain both classes.")
    require(
        not set(train["row_keys"]).intersection(set(val["row_keys"])),
        "Training and validation row keys overlap.",
    )
    require(
        not set(train["duplicate_group_ids"].astype(str)).intersection(
            set(val["duplicate_group_ids"].astype(str))
        ),
        "Training and validation duplicate groups overlap.",
    )
    label_file = training / "data/processed/validation_labels.csv"
    require(label_file.is_file(), "Controlled validation-label evidence is missing.")
    training_labels = (
        pd.read_csv(label_file)
        .set_index("row_key")["target"]
        .reindex(val["row_keys"])
    )
    require(
        not training_labels.isna().any(),
        "Controlled training validation labels do not cover sidecar keys.",
    )
    require(
        np.array_equal(training_labels.to_numpy(), val["y"].to_numpy()),
        "Training and Data Engineering validation labels disagree.",
    )
    return manifest, train, val


def compare_models(
    training: Path,
    val: dict[str, Any],
    cv: pd.DataFrame,
    reference_path: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, np.ndarray]]:
    X = val["X"]
    y = val["y"].to_numpy(dtype=np.int8)
    reference = pd.read_csv(reference_path).set_index("candidate")
    require(
        set(reference.index) == set(CANDIDATES),
        "Historical validation reference is incomplete.",
    )
    cv_metrics: dict[str, dict[str, Any]] = {}
    validation_metrics: dict[str, dict[str, Any]] = {}
    probabilities_by_model: dict[str, np.ndarray] = {}
    for candidate in CANDIDATES:
        model_path = training / "models" / f"{candidate}.joblib"
        manifest_path = training / "models" / f"{candidate}.manifest.json"
        require(
            model_path.is_file() and manifest_path.is_file(),
            f"Missing fitted model: {candidate}",
        )
        model_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        require(
            sha256(model_path) == MODEL_SHA256[candidate] == model_manifest.get("artifact_sha256"),
            f"Model artifact hash mismatch: {candidate}",
        )
        require(
            model_manifest.get("model_name") == candidate,
            f"Model identity mismatch: {candidate}",
        )
        require(
            model_manifest.get("dataset_sha256") == DATASET_SHA256,
            f"Model dataset provenance mismatch: {candidate}",
        )
        require(
            model_manifest.get("training_split_sha256") == TRAIN_SPLIT_SHA256,
            f"Model train split mismatch: {candidate}",
        )
        require(
            model_manifest.get("validation_split_sha256") == VALIDATION_SPLIT_SHA256,
            f"Model validation split mismatch: {candidate}",
        )
        require(
            model_manifest.get("test_data_accessed") is False,
            f"Model test-data attestation failed: {candidate}",
        )
        require(
            model_manifest.get("validation_used_for_search") is False,
            f"Validation used for search: {candidate}",
        )
        require(
            model_manifest.get("feature_names_and_order") == list(X.columns),
            f"Feature order mismatch: {candidate}",
        )
        require(
            model_manifest.get("sensitive_attributes_excluded") == ["SEX", "MARRIAGE"],
            f"Sensitive attributes are not excluded from model X: {candidate}",
        )
        model = joblib.load(model_path)
        probability = np.asarray(model.predict_proba(X)[:, 1], dtype=float)
        require(
            probability.shape == (len(y),)
            and np.isfinite(probability).all()
            and ((probability >= 0) & (probability <= 1)).all(),
            f"Invalid raw probabilities: {candidate}",
        )
        probabilities_by_model[candidate] = probability
        cv_row = cv.loc[candidate]
        manifest_cv = model_manifest.get("cross_validation_metrics", {})
        for field in (
            "cv_log_loss_mean",
            "cv_log_loss_std",
            "cv_roc_auc_mean",
            "cv_roc_auc_std",
        ):
            require(
                np.isclose(
                    float(cv_row[field]),
                    float(manifest_cv[field]),
                    rtol=0,
                    atol=1e-12,
                ),
                f"CV table/manifest mismatch: {candidate}/{field}",
            )
        cv_metrics[candidate] = {
            "cv_folds": int(cv_row["cv_folds"]),
            "cv_log_loss_mean": float(cv_row["cv_log_loss_mean"]),
            "cv_log_loss_std": float(cv_row["cv_log_loss_std"]),
            "cv_roc_auc_mean": float(cv_row["cv_roc_auc_mean"]),
            "cv_roc_auc_std": float(cv_row["cv_roc_auc_std"]),
        }
        auc = float(roc_auc_score(y, probability))
        require(
            np.isclose(auc, float(reference.loc[candidate, "roc_auc"]), rtol=0, atol=1e-8),
            f"Validation AUC differs from historical raw evidence: {candidate}",
        )
        validation_metrics[candidate] = {
            "validation_roc_auc": auc,
            "validation_log_loss": float(log_loss(y, probability, labels=[0, 1])),
            "validation_brier_score": float(brier_score_loss(y, probability)),
            **raw_calibration_diagnostics(y, probability),
        }
    return cv_metrics, validation_metrics, probabilities_by_model


def validate_local_prediction_export(
    predictions: pd.DataFrame,
    validation: dict[str, Any],
    *,
    dataset_sha256: str,
    training_split_sha256: str,
    validation_split_sha256: str,
) -> dict[str, np.ndarray]:
    """Validate model predictions against canonical validation row-key order."""
    expected_columns = [
        "model_name",
        "row_key",
        "target_label",
        "validation_position",
        "raw_probability",
        "dataset_sha256",
        "training_split_sha256",
        "validation_split_sha256",
    ]
    require(
        isinstance(predictions, pd.DataFrame)
        and predictions.columns.tolist() == expected_columns,
        "Local validation predictions do not match the documented column schema.",
    )
    labels = np.asarray(validation["y"], dtype=np.int8)
    row_keys = [str(value) for value in validation["row_keys"]]
    require(
        len(row_keys) == len(labels) and len(set(row_keys)) == len(row_keys),
        "Canonical validation row keys must be unique and aligned with labels.",
    )
    observed_models = set(predictions["model_name"].astype(str).unique())
    require(
        observed_models == set(CANDIDATES),
        "Local validation predictions must contain all three candidates exactly.",
    )
    result: dict[str, np.ndarray] = {}
    for candidate in CANDIDATES:
        subset = predictions.loc[
            predictions["model_name"].astype(str) == candidate
        ].copy()
        positions = pd.to_numeric(
            subset["validation_position"],
            errors="coerce",
        ).to_numpy(dtype=float)
        require(
            np.isfinite(positions).all()
            and np.array_equal(positions, np.floor(positions)),
            f"{candidate} validation prediction positions must be finite integers.",
        )
        subset["validation_position"] = positions.astype(np.int64)
        subset = subset.sort_values("validation_position", kind="stable")
        require(
            len(subset) == len(labels),
            f"{candidate} validation predictions have the wrong row count.",
        )
        require(
            np.array_equal(
                subset["validation_position"].to_numpy(dtype=np.int64),
                np.arange(len(labels), dtype=np.int64),
            ),
            f"{candidate} validation prediction positions are incomplete or duplicated.",
        )
        observed_keys = subset["row_key"].astype(str).tolist()
        require(
            observed_keys == row_keys,
            f"{candidate} validation prediction row keys/order do not match sidecars.",
        )
        observed_labels = pd.to_numeric(
            subset["target_label"],
            errors="coerce",
        ).to_numpy(dtype=float)
        require(
            np.isfinite(observed_labels).all()
            and np.isin(observed_labels, [0, 1]).all()
            and np.array_equal(observed_labels.astype(np.int8), labels),
            f"{candidate} validation prediction labels do not match the canonical sidecar.",
        )
        for field, expected in (
            ("dataset_sha256", dataset_sha256),
            ("training_split_sha256", training_split_sha256),
            ("validation_split_sha256", validation_split_sha256),
        ):
            require(
                set(subset[field].astype(str)) == {expected},
                f"{candidate} prediction provenance mismatch for {field}.",
            )
        probability = pd.to_numeric(
            subset["raw_probability"],
            errors="coerce",
        ).to_numpy(dtype=float)
        require(
            probability.shape == labels.shape
            and np.isfinite(probability).all()
            and ((probability >= 0) & (probability <= 1)).all(),
            f"{candidate} validation probabilities must be finite and in [0, 1].",
        )
        result[candidate] = probability
    return result


def _git_commit(project_root: Path) -> str | None:
    """Return the local checkout commit, or None when Git metadata is unavailable."""
    configured = os.environ.get("CREDITGUARD_SOURCE_HEAD_SHA")
    if configured:
        return configured
    try:
        completed = subprocess.run(
            ["git", "-C", str(project_root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout.strip() or None



def validate_local_input_manifests(
    dataset_manifest: dict[str, Any],
    split_manifest: dict[str, Any],
    sidecar_manifest: dict[str, Any],
    *,
    raw_dataset_sha256: str,
) -> tuple[str, str, str, str]:
    """Validate local dataset/split/sidecar identity before loading sidecar rows."""
    def valid_sha256(value: Any) -> bool:
        return (
            isinstance(value, str)
            and len(value) == 64
            and all(character in "0123456789abcdef" for character in value)
        )

    require(isinstance(dataset_manifest, dict), "Local dataset manifest must be an object.")
    require(isinstance(split_manifest, dict), "Local split manifest must be an object.")
    require(isinstance(sidecar_manifest, dict), "Local sidecar manifest must be an object.")
    expected_raw_sha256 = dataset_manifest.get("dataset_sha256")
    require(
        valid_sha256(expected_raw_sha256) and raw_dataset_sha256 == expected_raw_sha256,
        "Local raw dataset bytes do not match data/raw/dataset_manifest.json.",
    )
    splits = split_manifest.get("splits", {})
    dataset_sha256 = split_manifest.get("source_dataframe_sha256")
    training_split_sha256 = splits.get("train", {}).get("membership_sha256")
    validation_split_sha256 = splits.get("validation", {}).get("membership_sha256")
    require(
        all(valid_sha256(value) for value in (
            dataset_sha256, training_split_sha256, validation_split_sha256
        )),
        "Local split manifest lacks canonical dataset/train/validation SHA256 hashes.",
    )
    require(
        sidecar_manifest.get("source_dataset_sha256") == dataset_sha256,
        "Local sidecar manifest dataset SHA256 differs from the split manifest.",
    )
    require(
        sidecar_manifest.get("manifest_version") == 1,
        "Unsupported local validation sidecar manifest version.",
    )
    sidecar_source_revision = sidecar_manifest.get("source_revision")
    require(
        isinstance(sidecar_source_revision, str) and sidecar_source_revision.strip(),
        "Local sidecar manifest source revision is missing.",
    )
    return (
        dataset_sha256, training_split_sha256,
        validation_split_sha256, sidecar_source_revision,
    )


def load_local_inputs(
    project_root: Path,
    runtime: dict[str, str],
) -> tuple[
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, np.ndarray],
    dict[str, Any],
]:
    """Load and verify local model, prediction, split and sidecar evidence.

    No frozen GitHub run IDs or archive checksums are used in this mode. SHA256
    digests are computed locally and cross-checked against model and sidecar
    manifests. The model probabilities are independently re-scored from the
    local fitted pipelines and must reproduce the persisted validation export.
    """
    root = project_root.resolve()
    dataset_manifest_path = root / "data/raw/dataset_manifest.json"
    raw_dataset_path: Path | None = None
    split_manifest_path = root / "data/processed/split_manifest.json"
    split_indices_path = root / "data/processed/split_indices.csv"
    sidecar_dir = root / "data/processed/validation_sidecars"
    sidecar_manifest_path = sidecar_dir / "validation_sidecar_manifest.json"
    cv_path = root / "reports/tables/model_cv_comparison.csv"
    predictions_path = root / "data/processed/validation_predictions.parquet"
    models_dir = root / "models"
    criteria_path = root / "config/validation_criteria.yaml"

    required_paths = (
        dataset_manifest_path,
        split_manifest_path,
        split_indices_path,
        sidecar_manifest_path,
        cv_path,
        predictions_path,
        criteria_path,
    )
    for required_path in required_paths:
        require(
            required_path.is_file(),
            f"Required local validation input is missing: {required_path.relative_to(root)}",
        )

    dataset_manifest = json.loads(
        dataset_manifest_path.read_text(encoding="utf-8")
    )
    raw_filename = dataset_manifest.get("file_name") or dataset_manifest.get(
        "raw_file_name"
    )
    require(
        isinstance(raw_filename, str) and raw_filename,
        "Local dataset manifest does not identify the downloaded source file.",
    )
    raw_dataset_path = root / "data/raw" / raw_filename
    require(
        raw_dataset_path.is_file(),
        f"Local raw dataset file is missing: {raw_dataset_path.relative_to(root)}",
    )
    raw_dataset_sha256 = sha256(raw_dataset_path)
    split_manifest = json.loads(split_manifest_path.read_text(encoding="utf-8"))
    sidecar_manifest = json.loads(sidecar_manifest_path.read_text(encoding="utf-8"))
    (
        dataset_sha256,
        training_split_sha256,
        validation_split_sha256,
        sidecar_source_revision,
    ) = validate_local_input_manifests(
        dataset_manifest,
        split_manifest,
        sidecar_manifest,
        raw_dataset_sha256=raw_dataset_sha256,
    )

    verified_manifest, partitions = read_validation_sidecar_manifest(
        sidecar_dir,
        split_manifest_path,
        split_indices_path,
        expected_source_revision=sidecar_source_revision,
        expected_dataset_sha256=dataset_sha256,
        expected_training_split_sha256=training_split_sha256,
        expected_validation_split_sha256=validation_split_sha256,
        expected_split_manifest_sha256=sha256(split_manifest_path),
        expected_split_indices_sha256=sha256(split_indices_path),
    )
    train = partitions["train"]
    val = partitions["validation"]
    require(
        train["row_count"] == int(split_manifest["splits"]["train"]["row_count"]),
        "Local training sidecar row count differs from the split manifest.",
    )
    require(
        val["row_count"] == int(split_manifest["splits"]["validation"]["row_count"]),
        "Local validation sidecar row count differs from the split manifest.",
    )
    require(
        train["feature_columns"] == list(train["X"].columns)
        and val["feature_columns"] == list(val["X"].columns)
        and train["feature_columns"] == val["feature_columns"],
        "Local train/validation feature schema order is inconsistent.",
    )
    require(
        train["feature_columns"] == sidecar_manifest["feature_schema"]["columns_in_order"],
        "Local sidecar feature schema differs from the manifest.",
    )
    require(
        train["sensitive"].columns.tolist() == ["SEX", "MARRIAGE"]
        and val["sensitive"].columns.tolist() == ["SEX", "MARRIAGE"],
        "Local sensitive-attribute sidecar columns are invalid.",
    )
    require(
        not set(train["row_keys"]).intersection(set(val["row_keys"])),
        "Local train and validation row keys overlap.",
    )
    require(
        not set(train["duplicate_group_ids"].astype(str)).intersection(
            set(val["duplicate_group_ids"].astype(str))
        ),
        "Local train and validation duplicate groups overlap.",
    )
    require(
        sidecar_manifest.get("security_boundary", {}).get("test_data_exported") is False,
        "Local sidecar manifest does not attest that test data were excluded.",
    )

    cv = pd.read_csv(cv_path)
    require(
        cv["model_name"].is_unique
        and set(cv["model_name"].astype(str)) == set(CANDIDATES),
        "Local CV comparison must contain each candidate exactly once.",
    )
    cv = cv.set_index("model_name")
    predictions = pd.read_parquet(predictions_path)
    baseline_probabilities = validate_local_prediction_export(
        predictions,
        val,
        dataset_sha256=dataset_sha256,
        training_split_sha256=training_split_sha256,
        validation_split_sha256=validation_split_sha256,
    )

    model_file_hashes: dict[str, str] = {}
    model_manifest_hashes: dict[str, str] = {}
    cv_metrics: dict[str, dict[str, Any]] = {}
    validation_metrics: dict[str, dict[str, Any]] = {}
    y_validation = val["y"].to_numpy(dtype=np.int8)
    model_source_commits: set[str] = set()
    dependency_names = {
        "numpy": "numpy",
        "pandas": "pandas",
        "scikit-learn": "scikit_learn",
        "xgboost": "xgboost",
        "joblib": "joblib",
        "pyarrow": "pyarrow",
    }

    for candidate in CANDIDATES:
        model_path = models_dir / f"{candidate}.joblib"
        manifest_path = models_dir / f"{candidate}.manifest.json"
        require(
            model_path.is_file() and manifest_path.is_file(),
            f"Local fitted model or manifest is missing for {candidate}.",
        )
        model_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        artifact_sha256 = sha256(model_path)
        manifest_sha256 = sha256(manifest_path)
        require(
            model_manifest.get("model_name") == candidate,
            f"Local model manifest identity mismatch for {candidate}.",
        )
        require(
            model_manifest.get("python_version") == runtime.get("python"),
            f"Local {candidate} artifact Python version does not match the runtime.",
        )
        require(
            model_manifest.get("artifact_filename") == model_path.name
            and model_manifest.get("artifact_sha256") == artifact_sha256,
            f"Local model artifact checksum/filename mismatch for {candidate}.",
        )
        require(
            model_manifest.get("dataset_sha256") == dataset_sha256,
            f"Local model dataset provenance mismatch for {candidate}.",
        )
        require(
            model_manifest.get("training_split_sha256") == training_split_sha256
            and model_manifest.get("validation_split_sha256") == validation_split_sha256,
            f"Local model split provenance mismatch for {candidate}.",
        )
        require(
            model_manifest.get("feature_names_and_order") == list(val["X"].columns),
            f"Local model feature schema mismatch for {candidate}.",
        )
        require(
            model_manifest.get("sensitive_attributes_excluded") == ["SEX", "MARRIAGE"]
            and set(model_manifest.get("excluded_columns", []))
            == {"ID", "SEX", "MARRIAGE"},
            f"Local model manifest does not exclude identifier/sensitive fields for {candidate}.",
        )
        require(
            model_manifest.get("test_data_accessed") is False
            and model_manifest.get("validation_used_for_search") is False,
            f"Local model manifest violates validation/test isolation for {candidate}.",
        )
        source_commit = model_manifest.get("source_git_commit")
        if source_commit:
            model_source_commits.add(str(source_commit))
        dependencies = model_manifest.get("dependency_versions", {})
        for dependency, runtime_key in dependency_names.items():
            expected_version = dependencies.get(dependency)
            require(
                expected_version == runtime.get(runtime_key),
                f"Local {candidate} artifact requires {dependency}={expected_version}; "
                f"runtime has {runtime.get(runtime_key)}.",
            )

        cv_row = cv.loc[candidate]
        cv_manifest = model_manifest.get("cross_validation_metrics", {})
        for field in (
            "cv_log_loss_mean",
            "cv_log_loss_std",
            "cv_roc_auc_mean",
            "cv_roc_auc_std",
        ):
            require(
                field in cv.columns
                and np.isclose(
                    float(cv_row[field]),
                    float(cv_manifest[field]),
                    rtol=0,
                    atol=1e-12,
                ),
                f"Local CV table/model manifest mismatch for {candidate}/{field}.",
            )
        require(
            int(cv_row["cv_folds"]) == int(model_manifest["cross_validation_folds"]),
            f"Local CV fold count mismatch for {candidate}.",
        )
        require(
            str(cv_row.get("status", "")) == "trained",
            f"Local candidate {candidate} is not recorded as trained.",
        )

        model = joblib.load(model_path)
        model_probability = np.asarray(
            model.predict_proba(val["X"])[:, 1],
            dtype=float,
        )
        require(
            np.allclose(
                model_probability,
                baseline_probabilities[candidate],
                rtol=0,
                atol=1e-12,
            ),
            f"Persisted local validation probabilities do not reproduce for {candidate}.",
        )
        probability = baseline_probabilities[candidate]
        cv_metrics[candidate] = {
            "cv_folds": int(cv_row["cv_folds"]),
            "cv_log_loss_mean": float(cv_row["cv_log_loss_mean"]),
            "cv_log_loss_std": float(cv_row["cv_log_loss_std"]),
            "cv_roc_auc_mean": float(cv_row["cv_roc_auc_mean"]),
            "cv_roc_auc_std": float(cv_row["cv_roc_auc_std"]),
        }
        validation_metrics[candidate] = {
            "validation_roc_auc": float(roc_auc_score(y_validation, probability)),
            "validation_log_loss": float(
                log_loss(y_validation, probability, labels=[0, 1])
            ),
            "validation_brier_score": float(
                brier_score_loss(y_validation, probability)
            ),
            **raw_calibration_diagnostics(y_validation, probability),
        }
        model_file_hashes[candidate] = artifact_sha256
        model_manifest_hashes[candidate] = manifest_sha256

    require(
        len(model_source_commits) <= 1,
        "Local candidate manifests identify inconsistent training source commits.",
    )
    local_input_hashes = {
        "data/raw/dataset_manifest.json": sha256(dataset_manifest_path),
        f"data/raw/{raw_filename}": raw_dataset_sha256,
        "data/processed/split_manifest.json": sha256(split_manifest_path),
        "data/processed/split_indices.csv": sha256(split_indices_path),
        "data/processed/validation_sidecars/validation_sidecar_manifest.json": sha256(
            sidecar_manifest_path
        ),
        "reports/tables/model_cv_comparison.csv": sha256(cv_path),
        "data/processed/validation_predictions.parquet": sha256(predictions_path),
        "config/validation_criteria.yaml": sha256(criteria_path),
    }
    for split_name, records in verified_manifest["files"].items():
        local_input_hashes[
            f"data/processed/validation_sidecars/{records['path']}"
        ] = records["sha256"]
    for candidate in CANDIDATES:
        local_input_hashes[f"models/{candidate}.joblib"] = model_file_hashes[candidate]
        local_input_hashes[f"models/{candidate}.manifest.json"] = (
            model_manifest_hashes[candidate]
        )

    local_provenance = {
        "execution_mode": "local",
        "source_commit": _git_commit(root),
        "model_source_commit": (
            next(iter(model_source_commits)) if model_source_commits else None
        ),
        "dataset_sha256": dataset_sha256,
        "raw_dataset_sha256": raw_dataset_sha256,
        "training_split_sha256": training_split_sha256,
        "validation_split_sha256": validation_split_sha256,
        "split_manifest_sha256": sha256(split_manifest_path),
        "split_indices_sha256": sha256(split_indices_path),
        "sidecar_manifest_sha256": sha256(sidecar_manifest_path),
        "sidecar_source_revision": sidecar_source_revision,
        "sidecar_manifest_version": verified_manifest.get("manifest_version"),
        "cv_comparison_sha256": sha256(cv_path),
        "validation_predictions_sha256": sha256(predictions_path),
        "model_file_sha256": model_file_hashes,
        "model_manifest_sha256": model_manifest_hashes,
        "input_sha256": local_input_hashes,
        "training_rows": int(train["row_count"]),
        "validation_rows": int(val["row_count"]),
        "validation_positive_count": int(y_validation.sum()),
        "validation_negative_count": int(len(y_validation) - y_validation.sum()),
        "test_data_accessed": False,
    }
    return (
        verified_manifest,
        train,
        val,
        cv_metrics,
        validation_metrics,
        baseline_probabilities,
        local_provenance,
    )


def _make_age_excluded_preprocessor(model_name: str, columns: list[str]) -> Any:
    if model_name == "logistic_regression":
        numeric = [column for column in columns if column != "EDUCATION"]
        return ColumnTransformer(
            [
                ("numeric", StandardScaler(), numeric),
                ("education", OneHotEncoder(handle_unknown="ignore"), ["EDUCATION"]),
            ],
            remainder="drop",
        )
    return ColumnTransformer(
        [("model_inputs", "passthrough", columns)],
        remainder="drop",
    )


def fit_age_excluded_models(
    training: Path,
    train: dict[str, Any],
    val: dict[str, Any],
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
    """Refit candidate pipelines using training partition rows only with AGE removed."""
    X_train = train["X"].drop(columns=["AGE"])
    X_validation = val["X"].drop(columns=["AGE"])
    y_train = train["y"].astype(int)
    y_validation = val["y"].to_numpy(dtype=np.int8)
    train_groups = train["duplicate_group_ids"].astype(str)
    predictions: dict[str, np.ndarray] = {}
    run_info: dict[str, dict[str, Any]] = {}
    for candidate in CANDIDATES:
        manifest_path = training / "models" / f"{candidate}.manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        params = manifest["best_hyperparameters"]
        preprocessor = _make_age_excluded_preprocessor(candidate, list(X_train.columns))
        if candidate == "logistic_regression":
            estimator = Pipeline(
                [
                    ("preprocessor", preprocessor),
                    (
                        "model",
                        LogisticRegression(
                            solver="lbfgs",
                            max_iter=int(manifest["search_configuration"]["max_iter"]),
                            random_state=42,
                            C=float(params["model__C"]),
                        ),
                    ),
                ]
            )
            estimator.fit(X_train, y_train)
            fitted = estimator
            details = {"fit_strategy": "fixed_parameters_train_only_full_train_fit"}
        elif candidate == "random_forest":
            estimator = Pipeline(
                [
                    ("preprocessor", preprocessor),
                    (
                        "model",
                        RandomForestClassifier(
                            random_state=42,
                            oob_score=True,
                            n_jobs=int(manifest["search_configuration"].get("n_jobs", 1)),
                            max_depth=params["model__max_depth"],
                            max_features=params["model__max_features"],
                            min_samples_leaf=int(params["model__min_samples_leaf"]),
                            n_estimators=int(params["model__n_estimators"]),
                        ),
                    ),
                ]
            )
            estimator.fit(X_train, y_train)
            fitted = estimator
            details = {"fit_strategy": "fixed_parameters_train_only_full_train_fit"}
        else:
            settings = manifest["search_configuration"]
            estimator = GroupAwareXGBClassifier(
                preprocessor=preprocessor,
                learning_rate=float(params["learning_rate"]),
                max_depth=int(params["max_depth"]),
                n_estimators=int(params["n_estimators"]),
                subsample=float(params["subsample"]),
                colsample_bytree=float(params["colsample_bytree"]),
                min_child_weight=float(params["min_child_weight"]),
                reg_lambda=float(params["reg_lambda"]),
                scale_pos_weight=1.0,
                early_stopping_rounds=int(settings["early_stopping_rounds"]),
                inner_cv_folds=int(settings["inner_cv_folds"]),
                random_seed=42,
                n_jobs=int(settings.get("n_jobs", 1)),
            )
            estimator.fit_final(X_train, y_train, train_groups)
            fitted = estimator
            details = {
                "fit_strategy": (
                    "group_isolated_training_inner_early_stopping_then_full_train_refit"
                ),
                "selected_tree_count": int(estimator.final_n_estimators_),
                "inner_train_row_count": len(estimator.inner_train_indices_),
                "inner_early_stop_row_count": len(estimator.inner_stop_indices_),
            }
        probability = np.asarray(fitted.predict_proba(X_validation)[:, 1], dtype=float)
        require(
            probability.shape == (len(y_validation),)
            and np.isfinite(probability).all()
            and ((probability >= 0) & (probability <= 1)).all(),
            f"Invalid AGE-excluded probabilities for {candidate}.",
        )
        predictions[candidate] = probability
        run_info[candidate] = {
            "age_feature_excluded": True,
            "training_rows": int(len(X_train)),
            "validation_rows": int(len(X_validation)),
            "feature_count": int(X_train.shape[1]),
            "feature_columns": list(X_train.columns),
            "selected_hyperparameters_reused": params,
            "validation_used_for_fit_or_search": False,
            "test_accessed": False,
            **details,
        }
    return predictions, run_info


def performance_comparison(
    labels: np.ndarray,
    baseline: dict[str, np.ndarray],
    no_age: dict[str, np.ndarray],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for candidate in CANDIDATES:
        for age_policy, probability in (
            ("age_included", baseline[candidate]),
            ("age_excluded", no_age[candidate]),
        ):
            calibration = raw_calibration_diagnostics(labels, probability)
            rows.append(
                {
                    "candidate": candidate,
                    "age_policy": age_policy,
                    "validation_rows": int(len(labels)),
                    "validation_roc_auc": float(roc_auc_score(labels, probability)),
                    "validation_log_loss": float(log_loss(labels, probability, labels=[0, 1])),
                    "validation_brier_score": float(brier_score_loss(labels, probability)),
                    "mean_predicted_default_rate": float(np.mean(probability)),
                    "observed_default_rate": float(np.mean(labels)),
                    **calibration,
                }
            )
    frame = pd.DataFrame(rows)
    baseline_rows = frame.loc[frame["age_policy"] == "age_included"].set_index("candidate")
    ablated_rows = frame.loc[frame["age_policy"] == "age_excluded"].set_index("candidate")
    for metric in (
        "validation_roc_auc",
        "validation_log_loss",
        "validation_brier_score",
        "calibration_intercept",
        "calibration_slope",
    ):
        delta = ablated_rows[metric] - baseline_rows[metric]
        frame[f"{metric}_delta_age_excluded_minus_included"] = frame["candidate"].map(delta)
    return frame


def age_ablation_gap_comparison(gaps: pd.DataFrame) -> pd.DataFrame:
    """Compare subgroup gaps at each diagnostic threshold for both AGE policies."""
    metric_names = [
        "selection_rate",
        "true_positive_rate",
        "false_positive_rate",
        "precision",
        "demographic_parity_difference",
        "equalized_odds_difference",
    ]
    included = gaps.loc[gaps["model"].str.endswith("__age_included")].copy()
    excluded = gaps.loc[gaps["model"].str.endswith("__age_excluded")].copy()
    included["candidate"] = included["model"].str.replace("__age_included", "", regex=False)
    excluded["candidate"] = excluded["model"].str.replace("__age_excluded", "", regex=False)
    keys = ["candidate", "grouping", "threshold", "metric"]
    value_columns = [
        "maximum_subgroup_gap",
        "ci_95_lower",
        "ci_95_upper",
        "ci_valid_resamples",
        "unstable_estimate_flag",
    ]
    left = included[keys + value_columns].rename(
        columns={
            "maximum_subgroup_gap": "age_included_gap",
            "ci_95_lower": "age_included_ci_95_lower",
            "ci_95_upper": "age_included_ci_95_upper",
            "ci_valid_resamples": "age_included_ci_valid_resamples",
            "unstable_estimate_flag": "age_included_unstable_flag",
        }
    )
    right = excluded[keys + value_columns].rename(
        columns={
            "maximum_subgroup_gap": "age_excluded_gap",
            "ci_95_lower": "age_excluded_ci_95_lower",
            "ci_95_upper": "age_excluded_ci_95_upper",
            "ci_valid_resamples": "age_excluded_ci_valid_resamples",
            "unstable_estimate_flag": "age_excluded_unstable_flag",
        }
    )
    result = left.merge(right, on=keys, how="inner", validate="one_to_one")
    result = result.loc[result["metric"].isin(metric_names)].copy()
    result["gap_delta_age_excluded_minus_included"] = (
        result["age_excluded_gap"] - result["age_included_gap"]
    )
    result["ci_scope"] = (
        "model-specific marginal cluster-bootstrap intervals; delta is a point-estimate "
        "difference and has no paired interval"
    )
    return result.sort_values(keys, ignore_index=True)


def threshold_gap_sensitivity(gaps: pd.DataFrame) -> pd.DataFrame:
    """Summarize maximum subgroup-gap variation across registered thresholds."""
    required = {
        "model", "grouping", "threshold", "metric",
        "maximum_subgroup_gap", "unstable_estimate_flag",
    }
    require(required.issubset(gaps.columns), "Threshold gap table has an invalid schema.")
    rows: list[dict[str, Any]] = []
    for (model, grouping, metric), subset in gaps.groupby(
        ["model", "grouping", "metric"], sort=True
    ):
        finite = subset.dropna(subset=["maximum_subgroup_gap"])
        if finite.empty:
            minimum = maximum = spread = float("nan")
            threshold_min = threshold_max = float("nan")
        else:
            low = finite["maximum_subgroup_gap"].idxmin()
            high = finite["maximum_subgroup_gap"].idxmax()
            minimum = float(finite.loc[low, "maximum_subgroup_gap"])
            maximum = float(finite.loc[high, "maximum_subgroup_gap"])
            spread = maximum - minimum
            threshold_min = float(finite.loc[low, "threshold"])
            threshold_max = float(finite.loc[high, "threshold"])
        rows.append({
            "model": model,
            "grouping": grouping,
            "metric": metric,
            "thresholds_reported": int(subset["threshold"].nunique()),
            "defined_thresholds": int(len(finite)),
            "minimum_gap": minimum,
            "maximum_gap": maximum,
            "threshold_gap_range": spread,
            "threshold_at_minimum_gap": threshold_min,
            "threshold_at_maximum_gap": threshold_max,
            "unstable_threshold_count": int(subset["unstable_estimate_flag"].sum()),
            "threshold_grid_is_diagnostic_only": True,
        })
    return pd.DataFrame(rows).sort_values(
        ["model", "grouping", "metric"], ignore_index=True
    )


def build_findings(
    gaps: pd.DataFrame,
    profiles: pd.DataFrame,
    performance: pd.DataFrame,
    calibration: pd.DataFrame,
) -> list[dict[str, Any]]:
    findings = []
    for grouping in ("SEX", "AGE_BAND", "MARRIAGE"):
        subset = profiles.loc[profiles["grouping"] == grouping]
        flagged = subset.loc[
            subset["small_sample_flag"] | subset["small_class_count_flag"]
            | subset["unstable_estimate_flag"]
        ]
        if not flagged.empty:
            findings.append(
                {
                    "finding_id": f"FV-{grouping}-SAMPLE",
                    "area": "subgroup_risk",
                    "severity": "diagnostic_limitation",
                    "finding": (
                        f"{len(flagged)} model/subgroup profiles have small sample/class "
                        "counts or unstable cluster-bootstrap intervals."
                    ),
                    "evidence_file": "subgroup_risk_profiles.csv",
                    "evidence_filter": {"grouping": grouping, "flagged": True},
                    "owner": "independent_validation",
                    "status": "requires_interpretation",
                }
            )
    for metric in ("demographic_parity_difference", "equalized_odds_difference"):
        defined = gaps.loc[gaps["metric"] == metric].dropna(subset=["maximum_subgroup_gap"])
        if not defined.empty:
            worst = defined.loc[defined["maximum_subgroup_gap"].idxmax()]
            findings.append(
                {
                    "finding_id": f"FV-{metric.upper()}-MAX",
                    "area": "threshold_fairness",
                    "severity": "descriptive_signal",
                    "finding": (
                        f"Largest {metric} across the diagnostic grid was "
                        f"{worst['maximum_subgroup_gap']:.6f} for {worst['model']} / "
                        f"{worst['grouping']} at {worst['threshold']:.2f}."
                    ),
                    "evidence_file": "threshold_fairness_gaps.csv",
                    "evidence_filter": {
                        "model": worst["model"],
                        "grouping": worst["grouping"],
                        "threshold": float(worst["threshold"]),
                        "metric": metric,
                    },
                    "owner": "independent_validation",
                    "status": "requires_owner_review_not_certification",
                }
            )
    flagged_calibration = calibration.loc[calibration["unstable_estimate_flag"]]
    if not flagged_calibration.empty:
        findings.append({
            "finding_id": "FV-SUBGROUP-CALIBRATION-SUPPORT",
            "area": "subgroup_calibration",
            "severity": "diagnostic_limitation",
            "finding": (
                str(len(flagged_calibration)) +
                " model/subgroup calibration profiles have insufficient support " +
                "or unstable diagnostic estimates."
            ),
            "evidence_file": "subgroup_calibration_assessment.csv",
            "evidence_filter": {"unstable_estimate_flag": True},
            "owner": "independent_validation",
            "status": "requires_interpretation_not_certification",
        })
    for candidate in CANDIDATES:
        pair = performance.loc[performance["candidate"] == candidate].set_index("age_policy")
        delta = float(
            pair.loc["age_excluded", "validation_roc_auc"]
            - pair.loc["age_included", "validation_roc_auc"]
        )
        findings.append(
            {
                "finding_id": f"FV-AGE-ABLATION-{candidate.upper()}",
                "area": "feature_ablation",
                "severity": "exploratory",
                "finding": (
                    f"Removing AGE changed validation ROC-AUC by {delta:+.6f} "
                    "under frozen original hyperparameters."
                ),
                "evidence_file": "age_ablation_comparison.csv",
                "evidence_filter": {"candidate": candidate},
                "owner": "model_development_and_independent_validation",
                "status": "exploratory_not_reselection",
            }
        )
    return findings


def format_number(value: Any, *, signed: bool = False) -> str:
    if pd.isna(value):
        return "Unavailable"
    return f"{float(value):+.4f}" if signed else f"{float(value):.4f}"


def build_report(
    frames: dict[str, pd.DataFrame],
    bootstrap: dict[str, Any],
    provenance: dict[str, Any],
    findings: list[dict[str, Any]],
) -> str:
    candidates = frames["candidate"].sort_values("candidate")
    profiles = frames["profiles"]
    gaps = frames["gaps"]
    performance = frames["age_performance"]
    age_gaps = frames["age_gaps"]
    calibration = frames["calibration"]
    gap_sensitivity = frames["gap_sensitivity"]
    metadata = bootstrap["threshold_sweep"]
    if provenance.get("execution_mode") == "local":
        provenance_lines = [
            "- Execution mode: local clean-clone inputs (not a frozen GitHub artifact).",
            f"- Source Git commit: {provenance.get('source_commit') or 'unavailable'}.",
            f"- Local input files SHA256-verified: {len(provenance['input_sha256'])}.",
            (
                f"- Dataset/train/validation split SHA256: "
                f"{provenance['dataset_sha256']} / "
                f"{provenance['training_split_sha256']} / "
                f"{provenance['validation_split_sha256']}."
            ),
            (
                f"- Training/validation rows: {provenance['training_rows']:,}/"
                f"{provenance['validation_rows']:,}; validation defaults/"
                f"non-defaults: {metadata['validation_positive_count']:,}/"
                f"{metadata['validation_negative_count']:,}."
            ),
            (
                f"- Training model source commit: "
                f"{provenance.get('model_source_commit') or 'unavailable'}."
            ),
            "- Model manifests, sidecar SHA256, feature/split provenance, row-key "
            "coverage/order and persisted validation prediction parity were verified.",
            "- No GitHub Actions run IDs or pinned archive hashes are asserted for this local run.",
            "- Only train/validation data were read; final-test rows/outcomes were not accessed.",
        ]
    else:
        provenance_lines = [
            (
                f"- Training run/artifact: {provenance['training_artifact']['run_id']} / "
                f"{provenance['training_artifact']['artifact_id']}; archive SHA256 "
                f"{provenance['training_artifact']['archive_sha256']}."
            ),
            (
                f"- Data Engineering run/artifact: "
                f"{provenance['data_engineering_artifact']['run_id']} / "
                f"{provenance['data_engineering_artifact']['artifact_id']}; archive SHA256 "
                f"{provenance['data_engineering_artifact']['archive_sha256']}."
            ),
            (
                f"- Dataset/training split/validation split SHA256: "
                f"{provenance['dataset_sha256']} / {provenance['training_split_sha256']} / "
                f"{provenance['validation_split_sha256']}."
            ),
            f"- Runtime: {json.dumps(provenance['runtime'], sort_keys=True)}.",
            (
                f"- {provenance['training_rows']:,} training rows; "
                f"{provenance['validation_rows']:,} validation rows; validation "
                "defaults/non-defaults "
                f"{metadata['validation_positive_count']:,}/"
                f"{metadata['validation_negative_count']:,}."
            ),
            "- Only train and validation sidecars were loaded. No final-test labels, "
            "outcomes, predictions or metrics were read.",
        ]
    candidate_lines = [
        "| Candidate | CV negative log loss (higher is better) | CV ROC-AUC | "
        "Validation ROC-AUC | "
        "Raw intercept | Raw slope | Converged | AUC tolerance | Slope gate |",
        "|---|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for row in candidates.to_dict(orient="records"):
        candidate_lines.append(
            f"| {row['candidate']} | {row['cv_negative_log_loss_mean']:.6f} | "
            f"{row['cv_roc_auc_mean']:.6f} | {row['validation_roc_auc']:.6f} | "
            f"{row['calibration_intercept']:.4f} | {row['calibration_slope']:.4f} | "
            f"{row['calibration_converged']} | "
            f"{row['within_validation_roc_auc_tolerance']} | {row['calibration_slope_pass']} |"
        )
    threshold_table = frames["thresholds"]
    threshold_summary = (
        threshold_table.groupby(
            ["model", "grouping", "subgroup", "metric"],
            as_index=False,
            sort=True,
        )
        .agg(
            sample_size=("sample_size", "first"),
            positive_count=("positive_count", "first"),
            negative_count=("negative_count", "first"),
            estimate_min=("estimate", "min"),
            estimate_median=("estimate", "median"),
            estimate_max=("estimate", "max"),
            thresholds_reported=("threshold", "nunique"),
            unstable_threshold_count=("unstable_estimate_flag", "sum"),
        )
    )
    threshold_lines = [
        "| Model variant | Grouping | Group | Metric | n | Defaults | Non-defaults "
        "| Estimate min–max | Thresholds | Unstable |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in threshold_summary.to_dict(orient="records"):
        threshold_lines.append(
            f"| {row['model']} | {row['grouping']} | {row['subgroup']} | "
            f"{row['metric']} | {row['sample_size']} | {row['positive_count']} | "
            f"{row['negative_count']} | "
            f"{format_number(row['estimate_min'])}–{format_number(row['estimate_max'])} | "
            f"{row['thresholds_reported']} | {row['unstable_threshold_count']} |"
        )
    profile_lines = [
        "| Model variant | Grouping | Group | n | Defaults | Non-defaults | AUC "
        "| AUC 95% CI | Brier | Brier 95% CI | Mean predicted | Predicted 95% CI "
        "| Observed | Observed 95% CI | Flagged |",
        "|---|---|---|---:|---:|---:|---:|---|---:|---|---:|---|---:|---|---|",
    ]
    for row in profiles.sort_values(["model", "grouping", "subgroup"]).to_dict(orient="records"):
        profile_lines.append(
            f"| {row['model']} | {row['grouping']} | {row['subgroup']} | "
            f"{row['sample_size']} | {row['positive_count']} | {row['negative_count']} | "
            f"{format_number(row['roc_auc'])} | "
            f"[{format_number(row['roc_auc_ci_95_lower'])}, "
            f"{format_number(row['roc_auc_ci_95_upper'])}] | "
            f"{row['brier_score']:.4f} | "
            f"[{format_number(row['brier_ci_95_lower'])}, "
            f"{format_number(row['brier_ci_95_upper'])}] | "
            f"{row['mean_predicted_default_rate']:.4f} | "
            f"[{format_number(row['mean_predicted_default_rate_ci_95_lower'])}, "
            f"{format_number(row['mean_predicted_default_rate_ci_95_upper'])}] | "
            f"{row['observed_default_rate']:.4f} | "
            f"[{format_number(row['observed_default_rate_ci_95_lower'])}, "
            f"{format_number(row['observed_default_rate_ci_95_upper'])}] | "
            f"{row['unstable_estimate_flag']} |"
        )
    calibration_table = calibration.loc[
        calibration["grouping"].isin(
            ["SEX", "AGE_BAND", "MARRIAGE", "SEX_x_AGE_BAND", "SEX_x_MARRIAGE"]
        )
    ].copy()

    def calibration_ci(value: Any, lower: Any, upper: Any) -> str:
        if pd.isna(value) or pd.isna(lower) or pd.isna(upper):
            return "Unavailable"
        return (
            f"{float(value):.3f} "
            f"[{float(lower):.3f}, {float(upper):.3f}]"
        )

    calibration_lines = [
        "| Model | Grouping | Subgroup | n | Defaults / non-defaults | "
        "Observed event rate [95% CI] | Predicted event rate [95% CI] | "
        "Brier [95% CI] | Brier delta vs overall [95% CI] | "
        "Intercept [95% CI] | Slope [95% CI] | Slope delta vs overall [95% CI] | "
        "Fit status |",
        "|---|---|---|---:|---:|---|---|---|---|---|---|---|---|",
    ]
    for row in calibration_table.sort_values(
        ["model", "grouping", "subgroup"]
    ).to_dict(orient="records"):
        observed_ci = calibration_ci(
            row["observed_event_rate"],
            row["observed_event_rate_ci_95_lower"],
            row["observed_event_rate_ci_95_upper"],
        )
        predicted_ci = calibration_ci(
            row["predicted_event_rate"],
            row["predicted_event_rate_ci_95_lower"],
            row["predicted_event_rate_ci_95_upper"],
        )
        brier_ci = calibration_ci(
            row["brier_score"],
            row["brier_score_ci_95_lower"],
            row["brier_score_ci_95_upper"],
        )
        brier_delta_ci = calibration_ci(
            row["brier_score_delta_vs_overall"],
            row["brier_score_delta_ci_95_lower"],
            row["brier_score_delta_ci_95_upper"],
        )
        intercept_ci = calibration_ci(
            row["calibration_intercept"],
            row["calibration_intercept_ci_95_lower"],
            row["calibration_intercept_ci_95_upper"],
        )
        slope_ci = calibration_ci(
            row["calibration_slope"],
            row["calibration_slope_ci_95_lower"],
            row["calibration_slope_ci_95_upper"],
        )
        slope_delta_ci = calibration_ci(
            row["calibration_slope_delta_vs_overall"],
            row["calibration_slope_delta_ci_95_lower"],
            row["calibration_slope_delta_ci_95_upper"],
        )
        calibration_lines.append(
            f"| {row['model']} | {row['grouping']} | {row['subgroup']} | "
            f"{row['sample_size']} | {row['positive_count']} / "
            f"{row['negative_count']} | "
            f"{observed_ci} | {predicted_ci} | {brier_ci} | "
            f"{brier_delta_ci} | {intercept_ci} | {slope_ci} | "
            f"{slope_delta_ci} | {row['calibration_fit_status']}; "
            f"unstable={row['unstable_estimate_flag']} |"
        )
    sensitivity_lines = [
        "| Model | Grouping | Gap metric | Cutoffs | Defined | Gap min–max | "
        "Range | Unstable cutoffs |",
        "|---|---|---|---:|---:|---|---:|---:|",
    ]
    for row in gap_sensitivity.sort_values(
        "threshold_gap_range", ascending=False
    ).head(30).to_dict(orient="records"):
        sensitivity_lines.append(
            f"| {row['model']} | {row['grouping']} | {row['metric']} | "
            f"{row['thresholds_reported']} | {row['defined_thresholds']} | "
            f"{format_number(row['minimum_gap'])}–{format_number(row['maximum_gap'])} | "
            f"{format_number(row['threshold_gap_range'])} | "
            f"{row['unstable_threshold_count']} |"
        )
    gap_lines = [
        "| Model | Grouping | Metric | Largest gap | Threshold | 95% CI |",
        "|---|---|---|---:|---:|---:|",
    ]
    for _, frame in gaps.groupby(["model", "grouping", "metric"], sort=True):
        defined = frame.dropna(subset=["maximum_subgroup_gap"])
        if defined.empty:
            continue
        row = defined.loc[defined["maximum_subgroup_gap"].idxmax()]
        gap_lines.append(
            f"| {row['model']} | {row['grouping']} | {row['metric']} | "
            f"{row['maximum_subgroup_gap']:.4f} | {row['threshold']:.2f} | "
            f"[{format_number(row['ci_95_lower'])}, {format_number(row['ci_95_upper'])}] |"
        )
    ablation_lines = [
        "| Candidate | Metric | AGE included | AGE excluded | Excluded − included |",
        "|---|---|---:|---:|---:|",
    ]
    for metric, label in (
        ("validation_roc_auc", "ROC-AUC"),
        ("validation_log_loss", "Log loss"),
        ("validation_brier_score", "Brier"),
    ):
        for candidate in CANDIDATES:
            pair = performance.loc[performance["candidate"] == candidate].set_index("age_policy")
            ablation_lines.append(
                f"| {candidate} | {label} | {pair.loc['age_included', metric]:.6f} | "
                f"{pair.loc['age_excluded', metric]:.6f} | "
                f"{pair.loc['age_excluded', metric] - pair.loc['age_included', metric]:+.6f} |"
            )
    age_gap_lines = [
        "| Candidate | Grouping | Threshold | Metric | AGE included gap | AGE "
        "excluded gap | Delta |",
        "|---|---|---:|---|---:|---:|---:|",
    ]
    age_gap_summary = []
    for _, frame in age_gaps.groupby(["candidate", "grouping", "metric"], sort=True):
        selected = frame.loc[
            frame["gap_delta_age_excluded_minus_included"].abs().idxmax()
        ]
        age_gap_summary.append(selected)
    for row in age_gap_summary:
        age_gap_lines.append(
            f"| {row['candidate']} | {row['grouping']} | {row['threshold']:.2f} | "
            f"{row['metric']} | {format_number(row['age_included_gap'])} | "
            f"{format_number(row['age_excluded_gap'])} | "
            f"{format_number(row['gap_delta_age_excluded_minus_included'], signed=True)} |"
        )
    small_profiles = profiles.loc[
        profiles["small_sample_flag"] | profiles["small_class_count_flag"]
        | profiles["unstable_estimate_flag"]
    ]
    return "\n".join(
        [
            "Candidate Assessment and Subgroup Fairness Diagnostics",
            "",
            "**Disposition:** development candidate evidence completed. This report does "
            "not name a production champion, certify fairness or recommend an operating "
            "threshold.",
            "",
            "## Controlled provenance and scope",
            "",
            *provenance_lines,
            "",
            "## Part A — registered candidate decision",
            "",
            "The registered rule is unchanged: training-only CV negative log loss "
            "primary; candidates within 0.005 of the best validation ROC-AUC; converged "
            "raw validation calibration slope in [0.9, 1.1]; then Logistic Regression → "
            "Random Forest → XGBoost.",
            "",
            *candidate_lines,
            "",
            f"**Development candidate:** {provenance['candidate_disposition']}. This is "
            f"not a production champion.",
            "",
            "## Part B — full subgroup-risk assessment",
            "",
            "- Required groupings: SEX and all four AGE_BAND groups. MARRIAGE is retained "
            "as an additional diagnostic grouping.",
            f"- Fixed 17-threshold diagnostic grid: "
            f"{', '.join(f'{value:.2f}' for value in metadata['thresholds'])}.",
            f"- Duplicate-group bootstrap: {metadata['bootstrap_resamples']:,} resamples, "
            f"seed {metadata['random_seed']}, {metadata['duplicate_group_count']:,} "
            f"clusters including {metadata['repeated_duplicate_group_count']} repeated "
            f"clusters.",
            "- Threshold metrics include selection rate, TPR, FPR and precision with n, "
            "positive/negative counts and percentile cluster-bootstrap intervals.",
            "- Threshold-free risk profiles include ROC-AUC, mean predicted default "
            "probability and observed default rate with duplicate-group-bootstrap "
            "intervals.",
            "- Subgroup calibration adds Brier score, observed/predicted rates, raw "
            "diagnostic GLM intercept/slope and paired subgroup-versus-overall intervals.",
            (
                "- Diagnostic GLMs require at least "
                f"{bootstrap['subgroup_calibration_assessment']['minimum_group_n']} rows, "
                f"{bootstrap['subgroup_calibration_assessment']['minimum_class_n']} "
                "observations in each class, and "
                f"{bootstrap['subgroup_calibration_assessment']['minimum_cluster_n']} "
                "duplicate-group clusters."
            ),
            "- Pairwise SEX×AGE_BAND and SEX×MARRIAGE intersections are assessed; no "
            "three-way intersection is emitted.",
            "- DP difference is the range of subgroup selection rates. EO difference is "
            "the maximum of the subgroup TPR range and FPR range. Both have "
            "threshold-specific cluster-bootstrap intervals.",
            "",
            "### Threshold-dependent subgroup metrics",
            "",
            "Each row summarizes the minimum-to-maximum estimate over the complete "
            "17-cutoff diagnostic grid. The underlying CSV/JSON retains each individual "
            "threshold estimate and its duplicate-group-bootstrap 95% interval; this "
            "summary does not select a threshold.",
            "",
            *threshold_lines,
            "",
            "### Subgroup risk profiles",
            "",
            *profile_lines,
            "",
            f"{len(small_profiles)} profile rows have small sample/class counts or "
            f"unstable estimates. Undefined denominators remain unavailable; intervals are "
            f"omitted where fewer than 95% of replicates are valid.",
            "",
            "### Subgroup calibration assessment",
            "",
            "Observed and predicted event rates and Brier scores are shown with "
            "duplicate-group-bootstrap 95% intervals. Calibration intercept/slope are "
            "diagnostic binomial GLMs on logit(raw probability), not transformations "
            "or serving calibrators. Subgroup-minus-overall deltas are paired by "
            "duplicate-group bootstrap. Negative Brier deltas indicate lower subgroup "
            "Brier loss. Intervals excluding zero are unadjusted descriptive signals, "
            "not formal findings or certification.",
            "",
            f"{int(calibration['unstable_estimate_flag'].sum())} of "
            f"{len(calibration)} model/group rows are flagged as small, unsupported, "
            "non-converged or bootstrap-unstable. Under-supported estimates are "
            "unavailable rather than interpreted.",
            "",
            *calibration_lines,
            "",
            "Pairwise intersection groups are included alongside SEX, AGE_BAND and "
            "MARRIAGE. Three-way intersections are not emitted. Review the full CSV/JSON "
            "for every estimate and uncertainty interval.",
            "",
            "### Threshold-gap sensitivity",
            "",
            "The table below summarizes maximum subgroup-gap ranges across the existing "
            "17 diagnostic cutoffs. A wider range indicates more threshold-dependent "
            "diagnostic behaviour; it does not recommend a cutoff.",
            "",
            *sensitivity_lines,
            "",
            "### Largest threshold-specific gaps",
            "",
            *gap_lines,
            "",
            "The displayed maxima are descriptive across the diagnostic grid. They are "
            "not chosen operating thresholds.",
            "",
            "## Part C — AGE ablation",
            "",
            "All three candidate pipelines were refit with AGE excluded using training "
            "partition rows only and the original frozen best hyperparameters. XGBoost "
            "used a duplicate-group-isolated internal training early-stopping split. "
            "Validation was used only for scoring. No AGE-excluded hyperparameter search, "
            "calibration fit or candidate reselection was run.",
            "",
            *ablation_lines,
            "",
            "### AGE-included versus AGE-excluded subgroup gaps",
            "",
            *age_gap_lines,
            "",
            "Each AGE policy retains its own marginal cluster-bootstrap interval in the "
            "gap source table. The delta is a point-estimate difference without a paired "
            "confidence interval. Hyperparameters were not retuned after AGE removal; the "
            "ablation is exploratory, not causal and not a new candidate selection.",
            "",
            "## Evidence-linked findings",
            "",
            *[
                f"- **{item['finding_id']}** ({item['severity']}): {item['finding']} Evidence: "
                f"{item['evidence_file']} with filter "
                f"{json.dumps(item['evidence_filter'], sort_keys=True)}."
                for item in findings
            ],
            "",
            "## Limitations and restrictions",
            "",
            "Small-sample groups, low class counts, undefined denominators and unstable "
            "estimates are flagged. Duplicate-group bootstrap preserves the recorded "
            "group IDs only and does not address unknown dependence or population "
            "representativeness.",
            "",
            "No fairness certification, legal compliance conclusion, production champion, "
            "operating threshold, calibration fit, serving approval or final-test "
            "evaluation is claimed. Registered null acceptance thresholds remain "
            "unresolved.",
            "",
            "## Reproduction",
            "",
            (
                "Local mode verifies locally trained candidate models, CV metrics, "
                "persisted validation predictions and row-keyed train/validation sidecars. "
                "Pinned mode preserves the separate frozen GitHub artifact run IDs and "
                "archive digest checks."
            ),
            "",
        ]
    )


def write_outputs(
    output: Path,
    report_path: Path,
    criteria: dict[str, Any],
    val_manifest: dict[str, Any],
    candidate: dict[str, Any],
    threshold_rows: pd.DataFrame,
    threshold_gaps: pd.DataFrame,
    risk_profiles: pd.DataFrame,
    calibration_profiles: pd.DataFrame,
    calibration_metadata: dict[str, Any],
    gap_sensitivity: pd.DataFrame,
    fairness_metadata: dict[str, Any],
    profile_metadata: dict[str, Any],
    performance: pd.DataFrame,
    age_gap_comparison: pd.DataFrame,
    validation_metrics: dict[str, dict[str, Any]],
    age_refit_info: dict[str, dict[str, Any]],
    runtime: dict[str, str],
    *,
    input_mode: str = "pinned",
    local_provenance: dict[str, Any] | None = None,
    run_timing: dict[str, Any] | None = None,
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    candidate_frame = pd.DataFrame(candidate["candidates"])
    candidate_frame.to_csv(output / "candidate_comparison.csv", index=False, float_format="%.10g")
    write_json(output / "candidate_comparison.json", candidate)
    threshold_rows.to_csv(
        output / "threshold_fairness_validation.csv",
        index=False,
        float_format="%.10g",
    )
    threshold_gaps.to_csv(
        output / "threshold_fairness_gaps.csv",
        index=False,
        float_format="%.10g",
    )
    risk_profiles.to_csv(
        output / "subgroup_risk_profiles.csv",
        index=False,
        float_format="%.10g",
    )
    calibration_profiles.to_csv(
        output / "subgroup_calibration_assessment.csv",
        index=False,
        float_format="%.10g",
    )
    gap_sensitivity.to_csv(
        output / "threshold_gap_sensitivity.csv",
        index=False,
        float_format="%.10g",
    )
    write_json(
        output / "subgroup_calibration_assessment.json",
        {
            "metadata": calibration_metadata,
            "subgroup_calibration_assessment": calibration_profiles.to_dict(orient="records"),
        },
    )
    performance.to_csv(
        output / "age_ablation_comparison.csv",
        index=False,
        float_format="%.10g",
    )
    age_gap_comparison.to_csv(
        output / "age_ablation_gap_comparison.csv",
        index=False,
        float_format="%.10g",
    )
    write_json(
        output / "threshold_fairness_validation.json",
        {
            "metadata": fairness_metadata,
            "subgroup_metrics": threshold_rows.to_dict(orient="records"),
            "maximum_subgroup_gaps": threshold_gaps.to_dict(orient="records"),
        },
    )
    write_json(
        output / "subgroup_risk_profiles.json",
        {
            "metadata": profile_metadata,
            "subgroup_risk_profiles": risk_profiles.to_dict(orient="records"),
        },
    )
    write_json(
        output / "age_ablation_comparison.json",
        {
            "scope": "validation_only",
            "fit_data": "training_partition_only",
            "age_excluded_refits": age_refit_info,
            "performance_comparison": performance.to_dict(orient="records"),
            "subgroup_gap_comparison_csv": "age_ablation_gap_comparison.csv",
            "limitations": [
                "Original best hyperparameters were held fixed; no AGE-excluded search was run.",
                "Validation was used only for descriptive scoring, never fitting, early "
                "stopping or search.",
                "The AGE-excluded models are training-only refits and are not replacements.",
                "This post-hoc feature ablation is not a causal AGE effect or a new champion "
                "selection.",
            ],
        },
    )
    bootstrap_metadata = {
        "threshold_sweep": fairness_metadata,
        "subgroup_risk_profiles": profile_metadata,
        "subgroup_calibration_assessment": calibration_metadata,
        "threshold_gap_sensitivity": {
            "diagnostic_only": True,
            "thresholds": [float(value) for value in DEFAULT_THRESHOLDS],
            "summary_rows": int(len(gap_sensitivity)),
        },
        "threshold_grid": [float(value) for value in DEFAULT_THRESHOLDS],
        "resampling_unit": "duplicate_group_id",
        "resamples": int(fairness_metadata["bootstrap_resamples"]),
        "seed": int(fairness_metadata["random_seed"]),
        "confidence": 0.95,
        "test_data_accessed": False,
    }
    write_json(output / "bootstrap_metadata.json", bootstrap_metadata)
    findings = build_findings(
        threshold_gaps, risk_profiles, performance, calibration_profiles
    )
    write_json(output / "findings.json", findings)
    require(
        input_mode in {"pinned", "local"},
        "input_mode must be pinned or local.",
    )
    if input_mode == "local":
        require(
            local_provenance is not None
            and local_provenance.get("execution_mode") == "local",
            "Local provenance must be supplied for local input mode.",
        )
        provenance = {
            "status": "completed",
            "scope": "development_candidate_selection_subgroup_risk_calibration_and_age_ablation",
            "execution_mode": "local",
            "source_commit": local_provenance.get("source_commit"),
            "model_source_commit": local_provenance.get("model_source_commit"),
            "command": (
                "PYTHONPATH=src python scripts/run_model_decision_diagnostics.py "
                "--project-root . --output-dir reports/validation/fairness "
                "--input-mode local"
            ),
            "start_time_utc": (run_timing or {}).get("start_time_utc"),
            "end_time_utc": (run_timing or {}).get("end_time_utc"),
            "runtime_seconds": (run_timing or {}).get("runtime_seconds"),
            "runtime": runtime,
            "criteria_file": "config/validation_criteria.yaml",
            "criteria_status": criteria.get("status"),
            "registered_selection_rule": candidate["registered_rule"],
            "candidate_disposition": candidate["selected_development_candidate"],
            "candidate_validation_metrics": validation_metrics,
            "candidate_model_hashes": local_provenance["model_file_sha256"],
            "candidate_model_manifest_hashes": local_provenance[
                "model_manifest_sha256"
            ],
            "dataset_sha256": local_provenance["dataset_sha256"],
            "raw_dataset_sha256": local_provenance["raw_dataset_sha256"],
            "training_split_sha256": local_provenance["training_split_sha256"],
            "validation_split_sha256": local_provenance["validation_split_sha256"],
            "split_manifest_sha256": local_provenance["split_manifest_sha256"],
            "split_indices_sha256": local_provenance["split_indices_sha256"],
            "sidecar_manifest_sha256": local_provenance["sidecar_manifest_sha256"],
            "sidecar_source_revision": local_provenance["sidecar_source_revision"],
            "cv_comparison_sha256": local_provenance["cv_comparison_sha256"],
            "validation_predictions_sha256": local_provenance[
                "validation_predictions_sha256"
            ],
            "input_sha256": local_provenance["input_sha256"],
            "training_rows": local_provenance["training_rows"],
            "validation_rows": local_provenance["validation_rows"],
            "validation_positive_count": fairness_metadata[
                "validation_positive_count"
            ],
            "validation_negative_count": fairness_metadata[
                "validation_negative_count"
            ],
            "age_ablation_refits": age_refit_info,
            "test_rows_or_outcomes_read": False,
            "calibration_fitted": False,
            "operating_threshold_selected_or_recommended": False,
            "production_champion_declared": False,
            "fairness_certification": False,
        }
    else:
        require(
            local_provenance is None,
            "Pinned input mode must not include local execution provenance.",
        )
        provenance = {
            "status": "completed",
            "scope": "development_candidate_selection_full_subgroup_risk_and_age_ablation",
            "execution_mode": "pinned_artifact",
            "source_commit": os.environ.get(
                "CREDITGUARD_SOURCE_HEAD_SHA",
                os.environ.get("GITHUB_SHA", "local"),
            ),
            "workflow_event_sha": os.environ.get("GITHUB_SHA"),
            "workflow_run_id": os.environ.get("GITHUB_RUN_ID"),
            "workflow_run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT"),
            "criteria_file": "config/validation_criteria.yaml",
            "criteria_status": criteria.get("status"),
            "candidate_disposition": candidate["selected_development_candidate"],
            "registered_selection_rule": candidate["registered_rule"],
            "training_artifact": {
                "run_id": TRAINING_RUN_ID,
                "artifact_id": TRAINING_ARTIFACT_ID,
                "archive_sha256": TRAINING_ARCHIVE_SHA256,
                "source_revision": TRAINING_SOURCE_REVISION,
            },
            "data_engineering_artifact": {
                "run_id": DATA_ENGINEERING_RUN_ID,
                "artifact_id": DATA_ENGINEERING_ARTIFACT_ID,
                "archive_sha256": DATA_ENGINEERING_ARCHIVE_SHA256,
                "source_revision": DATA_ENGINEERING_SOURCE_REVISION,
                "sidecar_manifest_version": val_manifest.get("manifest_version"),
            },
            "dataset_sha256": DATASET_SHA256,
            "training_split_sha256": TRAIN_SPLIT_SHA256,
            "validation_split_sha256": VALIDATION_SPLIT_SHA256,
            "split_manifest_sha256": SPLIT_MANIFEST_SHA256,
            "split_indices_sha256": SPLIT_INDICES_SHA256,
            "training_rows": 18000,
            "validation_rows": 6000,
            "validation_positive_count": fairness_metadata[
                "validation_positive_count"
            ],
            "validation_negative_count": fairness_metadata[
                "validation_negative_count"
            ],
            "candidate_model_hashes": MODEL_SHA256,
            "candidate_validation_metrics": validation_metrics,
            "age_ablation_refits": age_refit_info,
            "test_rows_or_outcomes_read": False,
            "calibration_fitted": False,
            "operating_threshold_selected_or_recommended": False,
            "production_champion_declared": False,
            "fairness_certification": False,
            "runtime": runtime,
        }
    write_json(output / "provenance_manifest.json", provenance)
    if input_mode == "local":
        findings_frame = pd.DataFrame(findings)
        if "evidence_filter" in findings_frame.columns:
            findings_frame["evidence_filter"] = findings_frame[
                "evidence_filter"
            ].map(json.dumps)
        findings_frame.to_csv(output / "findings.csv", index=False)
        write_json(output / "provenance.json", provenance)
        summary = {
            "status": "completed",
            "execution_mode": "local",
            "candidate_disposition": candidate["selected_development_candidate"],
            "development_disposition": candidate["development_disposition"],
            "training_rows": provenance["training_rows"],
            "validation_rows": provenance["validation_rows"],
            "validation_positive_count": provenance["validation_positive_count"],
            "validation_negative_count": provenance["validation_negative_count"],
            "threshold_count": len(fairness_metadata["thresholds"]),
            "models_assessed": fairness_metadata["models"],
            "groupings": fairness_metadata["sensitive_groupings"],
            "subgroup_metric_rows": len(threshold_rows),
            "subgroup_gap_rows": len(threshold_gaps),
            "subgroup_risk_profile_rows": len(risk_profiles),
            "subgroup_calibration_rows": len(calibration_profiles),
            "intersectional_calibration_rows": int(
                calibration_profiles["grouping"].isin(
                    ["SEX_x_AGE_BAND", "SEX_x_MARRIAGE"]
                ).sum()
            ),
            "threshold_gap_sensitivity_rows": len(gap_sensitivity),
            "age_ablation_models": sorted(age_refit_info),
            "age_ablation_gap_rows": len(age_gap_comparison),
            "bootstrap": bootstrap_metadata,
            "final_test_accessed": False,
            "production_champion_declared": False,
            "fairness_certification": False,
        }
        write_json(output / "summary.json", summary)
    report_frames = {
        "candidate": pd.read_csv(output / "candidate_comparison.csv"),
        "thresholds": pd.read_csv(output / "threshold_fairness_validation.csv"),
        "gaps": pd.read_csv(output / "threshold_fairness_gaps.csv"),
        "profiles": pd.read_csv(output / "subgroup_risk_profiles.csv"),
        "calibration": pd.read_csv(output / "subgroup_calibration_assessment.csv"),
        "gap_sensitivity": pd.read_csv(output / "threshold_gap_sensitivity.csv"),
        "age_performance": pd.read_csv(output / "age_ablation_comparison.csv"),
        "age_gaps": pd.read_csv(output / "age_ablation_gap_comparison.csv"),
    }
    report = build_report(report_frames, bootstrap_metadata, provenance, findings)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    (output / "MODEL_DECISION_AND_FAIRNESS_REPORT.md").write_text(
        report,
        encoding="utf-8",
    )
    if input_mode == "local":
        hash_root = Path(local_provenance.pop("_project_root")).resolve()
    else:
        hash_root = Path.cwd().resolve()

    output_hashes: dict[str, str] = {}
    for generated in sorted(output.rglob("*")):
        if generated.is_file() and generated.name not in {
            "provenance.json",
            "provenance_manifest.json",
        }:
            try:
                key = str(generated.relative_to(hash_root))
            except ValueError:
                key = generated.name
            output_hashes[key] = sha256(generated)
    if report_path.is_file():
        try:
            report_key = str(report_path.relative_to(hash_root))
        except ValueError:
            report_key = report_path.name
        output_hashes[report_key] = sha256(report_path)

    governance_reports = (
        Path("reports/INDEPENDENT_VALIDATION_ADDENDUM.md"),
        Path("reports/independent_validation_addendum.json"),
        Path("reports/validation_report.md"),
    )
    for governance_report in governance_reports:
        source_path = hash_root / governance_report
        if not source_path.is_file():
            require(
                input_mode == "local",
                f"Governance report required for evidence binding is missing: {governance_report}",
            )
            continue
        output_hashes[governance_report.as_posix()] = sha256(source_path)

    provenance["output_sha256"] = output_hashes
    if input_mode == "pinned":
        provenance["input_sha256"] = {
            "training_artifact_archive": TRAINING_ARCHIVE_SHA256,
            "data_engineering_artifact_archive": DATA_ENGINEERING_ARCHIVE_SHA256,
            "prepared_dataset": DATASET_SHA256,
            "training_split_membership": TRAIN_SPLIT_SHA256,
            "validation_split_membership": VALIDATION_SPLIT_SHA256,
            "split_manifest": SPLIT_MANIFEST_SHA256,
            "split_indices": SPLIT_INDICES_SHA256,
            **{
                f"candidate_model:{name}": digest
                for name, digest in MODEL_SHA256.items()
            },
        }
    write_json(output / "provenance_manifest.json", provenance)
    if input_mode == "local":
        write_json(output / "provenance.json", provenance)


def _project_path(project_root: Path, value: Path) -> Path:
    """Resolve CLI paths relative to the explicit project root."""
    return value if value.is_absolute() else project_root / value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path("."),
        help="CreditGuard project root for local or pinned inputs.",
    )
    parser.add_argument(
        "--input-mode",
        choices=("pinned", "local"),
        default="pinned",
        help="Pinned frozen GitHub artifact evidence, or locally generated clean-clone evidence.",
    )
    parser.add_argument("--training-dir", type=Path, default=Path("artifacts/training"))
    parser.add_argument(
        "--data-engineering-dir",
        type=Path,
        default=Path("artifacts/data-engineering"),
    )
    parser.add_argument(
        "--criteria",
        type=Path,
        default=Path("config/validation_criteria.yaml"),
    )
    parser.add_argument(
        "--reference-performance",
        type=Path,
        default=Path("reports/tables/real_data_validation_performance.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/validation/fairness"),
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=Path("reports/MODEL_DECISION_AND_FAIRNESS_DIAGNOSTICS.md"),
    )
    parser.add_argument("--bootstrap-resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    start_clock = time.perf_counter()
    start_time_utc = datetime.now(timezone.utc).isoformat()
    project_root = args.project_root.resolve()
    criteria_path = _project_path(project_root, args.criteria).resolve()
    output = _project_path(project_root, args.output_dir).resolve()
    report_path = _project_path(project_root, args.report_path).resolve()
    require(
        criteria_path.is_file(),
        f"Registered validation criteria are missing: {criteria_path}",
    )
    criteria = yaml.safe_load(criteria_path.read_text(encoding="utf-8"))
    require(
        criteria.get("status") == "registered",
        "Validation criteria are not registered.",
    )
    require(
        criteria.get("registration", {}).get("test_set_used") is False,
        "Criteria registration did not precede test access.",
    )
    runtime = verify_runtime(strict_pinned=args.input_mode == "pinned")

    local_provenance: dict[str, Any] | None = None
    if args.input_mode == "local":
        try:
            output.relative_to(project_root)
            report_path.relative_to(project_root)
        except ValueError as error:
            raise RuntimeError(
                "Local output and report paths must remain inside the project root."
            ) from error
        (
            sidecar_manifest,
            train,
            val,
            cv_metrics,
            validation_metrics,
            baseline_probabilities,
            local_provenance,
        ) = load_local_inputs(project_root, runtime)
        local_provenance["_project_root"] = str(project_root)
        criteria_relative = str(criteria_path.relative_to(project_root))
        local_provenance["criteria_sha256"] = sha256(criteria_path)
        local_provenance["input_sha256"][criteria_relative] = (
            local_provenance["criteria_sha256"]
        )
        candidate = compare_candidates(criteria, cv_metrics, validation_metrics)
    else:
        training = _project_path(project_root, args.training_dir).resolve()
        data_engineering = _project_path(
            project_root,
            args.data_engineering_dir,
        ).resolve()
        reference_path = _project_path(
            project_root,
            args.reference_performance,
        ).resolve()
        for input_path, label in (
            (training, "controlled training artifact"),
            (data_engineering, "Data Engineering sidecars"),
            (reference_path, "historical raw validation reference"),
        ):
            require(input_path.exists(), f"Missing {label}: {input_path}")
        _, cv = load_training_evidence(training)
        sidecar_manifest, train, val = load_partitions(
            training,
            data_engineering,
        )
        cv_metrics, validation_metrics, baseline_probabilities = compare_models(
            training,
            val,
            cv,
            reference_path,
        )
        candidate = compare_candidates(criteria, cv_metrics, validation_metrics)

    no_age_probabilities, age_refit_info = fit_age_excluded_models(
        project_root if args.input_mode == "local" else training,
        train,
        val,
    )

    labels = val["y"].to_numpy(dtype=np.int8)
    groupings = registered_groupings(
        val["sensitive"],
        val["X"]["AGE"].to_numpy(),
    )
    all_probabilities: dict[str, np.ndarray] = {}
    for name in CANDIDATES:
        all_probabilities[f"{name}__age_included"] = baseline_probabilities[name]
        all_probabilities[f"{name}__age_excluded"] = no_age_probabilities[name]
    threshold_rows, threshold_gaps, fairness_metadata = threshold_fairness_sweep(
        labels,
        all_probabilities,
        groupings,
        val["duplicate_group_ids"].astype(str).to_numpy(),
        thresholds=DEFAULT_THRESHOLDS,
        bootstrap_resamples=args.bootstrap_resamples,
        random_seed=args.seed,
    )
    risk_profiles, profile_metadata = subgroup_risk_profiles(
        labels,
        all_probabilities,
        groupings,
        val["duplicate_group_ids"].astype(str).to_numpy(),
        n_resamples=args.bootstrap_resamples,
        random_seed=args.seed,
    )
    calibration_groupings = {
        **groupings,
        **intersectional_groupings(groupings),
    }
    calibration_profiles, calibration_metadata = subgroup_calibration_assessment(
        labels,
        all_probabilities,
        calibration_groupings,
        val["duplicate_group_ids"].astype(str).to_numpy(),
        n_resamples=args.bootstrap_resamples,
        random_seed=args.seed,
    )
    gap_sensitivity = threshold_gap_sensitivity(threshold_gaps)
    performance = performance_comparison(
        labels,
        baseline_probabilities,
        no_age_probabilities,
    )
    age_gaps = age_ablation_gap_comparison(threshold_gaps)
    run_timing = {
        "start_time_utc": start_time_utc,
        "end_time_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": round(time.perf_counter() - start_clock, 6),
    }
    write_outputs(
        output,
        report_path,
        criteria,
        sidecar_manifest,
        candidate,
        threshold_rows,
        threshold_gaps,
        risk_profiles,
        calibration_profiles,
        calibration_metadata,
        gap_sensitivity,
        fairness_metadata,
        profile_metadata,
        performance,
        age_gaps,
        validation_metrics,
        age_refit_info,
        runtime,
        input_mode=args.input_mode,
        local_provenance=local_provenance,
        run_timing=run_timing,
    )
    print(
        f"Execution mode: {args.input_mode}; candidate disposition: "
        f"{candidate['development_disposition']} "
        f"({candidate['selected_development_candidate']})"
    )
    print(
        f"Fairness output rows: {len(threshold_rows)} subgroup metrics; "
        f"{len(threshold_gaps)} subgroup-gap rows"
    )
    print(
        f"Subgroup profiles: {len(risk_profiles)}; subgroup calibration rows: "
        f"{len(calibration_profiles)}; AGE ablation refits: "
        f"{len(no_age_probabilities)}"
    )
    print(
        f"Validation rows: {fairness_metadata['validation_row_count']}; "
        f"duplicate groups: {fairness_metadata['duplicate_group_count']}"
    )
    print(f"Output directory: {output}")
    print(f"Report: {report_path}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
