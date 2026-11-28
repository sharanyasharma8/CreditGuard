"""Run group-aware uncertainty on frozen validation predictions only.

This focused runner reuses the completed row-bootstrap table. It does not repeat
raw validation scoring, load model objects, access feature/sensitive sidecars,
or read test labels, predictions or metrics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from validation.performance import bootstrap_group_confidence_intervals

SOURCE_RUN_ID = 46135031900
SOURCE_ARTIFACT_ID = 15260665457
DATA_RUN_ID = 46147611839
DATA_ARTIFACT_ID = 15264840781
EXPECTED_HASHES = {
    "predictions": "793af16d422e81891cfd3ac7ec9c85a12f26bb9a2b6cfd36f170fb7857a0c1d8",
    "validation_labels": "94ee8fb84cf206e60328a52b206863ad4146d4736b4ea05adeff0ef2a5dd5552",
    "split_manifest": "da8600ee1cb741323e342bc4ec47f5662c86ee6435de642e2f08742f85969d2e",
    "split_indices": "c91211d7418dd19a5e54c0161a89abf3913035fb960a51b47142f4fb33a2e103",
}
EXPECTED_PROVENANCE = {
    "dataset_sha256": "e0950b3b66ead082139f09b01deddf92900bcd0486562bfe01f06cf9a88162f2",
    "training_split_sha256": "cd6ce7af97867230e4e6754a2f422ceaa44785642c867deb66911056fb61d5b8",
    "validation_split_sha256": "c45be8fe273c8d300d2d454a888b8a53cd285302b464ef3eb7bc7b1be2116b1b",
}
EXPECTED_MODELS = ("logistic_regression", "random_forest", "xgboost")
PREDICTION_COLUMNS = [
    "model_name",
    "row_key",
    "target_label",
    "validation_position",
    "raw_probability",
    "dataset_sha256",
    "training_split_sha256",
    "validation_split_sha256",
]
ROW_KEY_PATTERN = re.compile(r"^uci-[0-9]{5,}$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_hash(path: Path, expected: str, name: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required {name} artifact is missing: {path}")
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(f"{name} SHA256 mismatch: expected {expected}, got {actual}")


def load_and_validate_inputs(
    training_artifact_dir: Path,
    data_artifact_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Read only validation predictions, canonical labels and split membership."""
    prediction_path = training_artifact_dir / "data/processed/validation_predictions.parquet"
    labels_path = data_artifact_dir / "data/processed/validation_labels.csv"
    manifest_path = data_artifact_dir / "data/processed/split_manifest.json"
    indices_path = data_artifact_dir / "data/processed/split_indices.csv"
    provenance_path = training_artifact_dir / "reports/training_run_provenance.json"

    require_hash(prediction_path, EXPECTED_HASHES["predictions"], "validation predictions")
    require_hash(labels_path, EXPECTED_HASHES["validation_labels"], "validation labels")
    require_hash(manifest_path, EXPECTED_HASHES["split_manifest"], "split manifest")
    require_hash(indices_path, EXPECTED_HASHES["split_indices"], "split indices")

    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    training_dataset = provenance["dataset"]["source_dataframe_sha256"]
    training_hashes = provenance["split_hashes"]
    if training_dataset != EXPECTED_PROVENANCE["dataset_sha256"]:
        raise ValueError("Training provenance source-data SHA256 does not match the frozen split.")
    for split_name, field in (
        ("train", "training_split_sha256"),
        ("validation", "validation_split_sha256"),
    ):
        if training_hashes[split_name]["membership_sha256"] != EXPECTED_PROVENANCE[field]:
            raise ValueError(
                f"Training provenance {split_name} membership hash mismatch."
            )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("source_dataframe_sha256") != EXPECTED_PROVENANCE["dataset_sha256"]:
        raise ValueError("Split manifest source-data SHA256 mismatch.")
    if (
        manifest.get("split_overlap") is not False
        or manifest.get("all_rows_assigned_once") is not True
    ):
        raise ValueError(
            "Split manifest does not confirm complete non-overlapping partitions."
        )

    labels = pd.read_csv(labels_path)
    if labels.columns.tolist() != ["row_key", "target"]:
        raise ValueError("Canonical validation labels must contain exactly row_key,target.")
    if labels.empty or labels["row_key"].isna().any() or labels["row_key"].duplicated().any():
        raise ValueError("Canonical validation labels have missing or duplicate row keys.")
    labels["row_key"] = labels["row_key"].astype(str)
    if not labels["row_key"].map(lambda value: bool(ROW_KEY_PATTERN.fullmatch(value))).all():
        raise ValueError("Canonical validation labels contain a non-canonical row key.")
    if labels["target"].isna().any() or not set(labels["target"].unique()).issubset({0, 1}):
        raise ValueError("Canonical validation labels must be binary and complete.")
    if set(labels["target"].unique()) != {0, 1}:
        raise ValueError("Canonical validation labels must contain both classes.")

    split = manifest["splits"]["validation"]
    expected_keys = [str(value) for value in split["row_keys"]]
    if len(expected_keys) != 6000 or len(set(expected_keys)) != len(expected_keys):
        raise ValueError("The frozen validation manifest must contain 6,000 unique row keys.")
    if set(labels["row_key"]) != set(expected_keys):
        raise ValueError("Validation labels do not match the frozen validation membership.")
    if int(split["row_count"]) != len(expected_keys):
        raise ValueError("Validation split row_count does not match its row-key list.")
    if split["membership_sha256"] != EXPECTED_PROVENANCE["validation_split_sha256"]:
        raise ValueError("Validation split membership hash mismatch.")

    indices = pd.read_csv(indices_path, usecols=[
        "source_row_index", "row_key", "split", "duplicate_group_id"
    ])
    membership_columns = [
        "source_row_index", "row_key", "split", "duplicate_group_id"
    ]
    if indices.empty or indices[membership_columns].isna().any().any():
        raise ValueError("Persisted split indices contain missing membership fields.")
    if (
        indices["row_key"].duplicated().any()
        or indices["source_row_index"].duplicated().any()
    ):
        raise ValueError("Persisted split indices contain duplicate row membership.")
    if set(indices["split"].astype(str)) != {"train", "validation", "test"}:
        raise ValueError("Persisted split index must include the three named partitions.")
    group_split_counts = indices.groupby("duplicate_group_id")["split"].nunique()
    if (group_split_counts > 1).any():
        raise ValueError("A duplicate feature group crosses split boundaries.")

    validation_indices = indices.loc[indices["split"].astype(str) == "validation"].copy()
    validation_indices["row_key"] = validation_indices["row_key"].astype(str)
    if (
        len(validation_indices) != len(expected_keys)
        or set(validation_indices["row_key"]) != set(expected_keys)
        or validation_indices["row_key"].duplicated().any()
    ):
        raise ValueError("Validation split-index row keys do not match the split manifest.")
    group_by_key = validation_indices.set_index("row_key")["duplicate_group_id"].astype(str)
    groups = group_by_key.reindex(expected_keys)
    if groups.isna().any() or groups.str.strip().eq("").any():
        raise ValueError("A validation row has no duplicate-group ID.")

    predictions = pd.read_parquet(prediction_path)
    if predictions.columns.tolist() != PREDICTION_COLUMNS:
        raise ValueError("Validation prediction Parquet schema does not match the frozen contract.")
    if set(predictions["model_name"].astype(str)) != set(EXPECTED_MODELS):
        raise ValueError("Prediction Parquet does not contain exactly the three candidates.")
    for column, value in EXPECTED_PROVENANCE.items():
        observed = predictions[column].dropna().astype(str).unique().tolist()
        if observed != [value]:
            raise ValueError(f"Prediction provenance column {column} is not uniformly correct.")
    if predictions[PREDICTION_COLUMNS].isna().any().any():
        raise ValueError("Validation predictions contain missing required values.")

    labels_by_key = labels.set_index("row_key")["target"]
    candidate_frames = []
    for model_name in EXPECTED_MODELS:
        candidate = predictions.loc[predictions["model_name"] == model_name].copy()
        if len(candidate) != len(expected_keys) or candidate["row_key"].duplicated().any():
            raise ValueError(f"{model_name} does not contain each validation row exactly once.")
        candidate["row_key"] = candidate["row_key"].astype(str)
        if set(candidate["row_key"]) != set(expected_keys):
            raise ValueError(f"{model_name} prediction row keys differ from validation membership.")
        candidate = candidate.sort_values("validation_position", kind="stable")
        if candidate["validation_position"].tolist() != list(range(len(expected_keys))):
            raise ValueError(f"{model_name} validation positions are not consecutive.")
        if candidate["row_key"].tolist() != expected_keys:
            raise ValueError(f"{model_name} row-key positions differ from frozen validation order.")
        expected_labels = labels_by_key.reindex(candidate["row_key"]).to_numpy()
        if not np.array_equal(candidate["target_label"].to_numpy(), expected_labels):
            raise ValueError(f"{model_name} embedded labels differ from canonical truth.")
        probabilities = candidate["raw_probability"].to_numpy(dtype=float)
        if (
            not np.isfinite(probabilities).all()
            or ((probabilities < 0) | (probabilities > 1)).any()
        ):
            raise ValueError(f"{model_name} raw probabilities are invalid.")
        candidate_frames.append(candidate)

    return pd.concat(candidate_frames, ignore_index=True), labels, groups, {
        "validation_rows": len(expected_keys),
        "validation_group_count": int(groups.nunique()),
        "validation_label_sha256": EXPECTED_HASHES["validation_labels"],
        "validation_split_indices_sha256": EXPECTED_HASHES["split_indices"],
        "validation_split_manifest_sha256": EXPECTED_HASHES["split_manifest"],
        "prediction_parquet_sha256": EXPECTED_HASHES["predictions"],
        **EXPECTED_PROVENANCE,
    }


def run_group_bootstrap(
    training_artifact_dir: Path,
    data_artifact_dir: Path,
    row_bootstrap_path: Path,
    output_dir: Path,
    *,
    n_resamples: int = 1000,
    random_seed: int = 42,
) -> dict[str, Path]:
    """Compute group-bootstrap CIs and compare to already-published row-bootstrap CIs."""
    predictions, labels, groups, inputs = load_and_validate_inputs(
        training_artifact_dir, data_artifact_dir
    )
    y_by_key = labels.set_index("row_key")["target"]
    ordered_keys = labels["row_key"].astype(str).tolist()
    y = y_by_key.reindex(ordered_keys).to_numpy(dtype=int)
    group_values = groups.reindex(ordered_keys).to_numpy()
    group_profile = pd.DataFrame({"duplicate_group_id": group_values, "target": y})
    group_summary = group_profile.groupby("duplicate_group_id").agg(
        group_size=("target", "size"),
        distinct_target_count=("target", "nunique"),
    )
    repeated_group_mask = group_summary["group_size"] > 1
    group_diagnostics = {
        "unique_groups": int(len(group_summary)),
        "singleton_groups": int((~repeated_group_mask).sum()),
        "repeated_groups": int(repeated_group_mask.sum()),
        "rows_in_repeated_groups": int(
            group_summary.loc[repeated_group_mask, "group_size"].sum()
        ),
        "conflicting_target_groups": int(
            (group_summary["distinct_target_count"] > 1).sum()
        ),
    }

    row_intervals = pd.read_csv(row_bootstrap_path)
    required_row_columns = {
        "candidate",
        "metric",
        "estimate",
        "lower",
        "upper",
        "confidence",
        "resamples",
    }
    if not required_row_columns.issubset(row_intervals.columns):
        raise ValueError("Existing row-bootstrap table lacks required columns.")
    if len(row_intervals) != len(EXPECTED_MODELS) * 4:
        raise ValueError("Existing row-bootstrap table must contain four metrics per candidate.")

    grouped_records = []
    for model_name in EXPECTED_MODELS:
        candidate = predictions.loc[predictions["model_name"] == model_name].sort_values(
            "validation_position", kind="stable"
        )
        probability = candidate["raw_probability"].to_numpy(dtype=float)
        result = bootstrap_group_confidence_intervals(
            y,
            probability,
            group_values,
            n_resamples=n_resamples,
            random_seed=random_seed,
            confidence=0.95,
        )
        result.insert(0, "candidate", model_name)
        grouped_records.append(result)

    group_intervals = pd.concat(grouped_records, ignore_index=True)
    comparison = row_intervals.merge(
        group_intervals,
        on=["candidate", "metric"],
        how="inner",
        suffixes=("_row", "_group"),
        validate="one_to_one",
    )
    if len(comparison) != len(EXPECTED_MODELS) * 4:
        raise ValueError(
            "Row and group bootstrap tables have mismatched candidate/metric rows."
        )
    if not np.allclose(
        comparison["estimate_row"].to_numpy(dtype=float),
        comparison["estimate_group"].to_numpy(dtype=float),
        rtol=0,
        atol=1e-12,
    ):
        raise ValueError("Row and group bootstrap point estimates do not agree.")
    comparison["row_interval_width"] = comparison["upper_row"] - comparison["lower_row"]
    comparison["group_interval_width"] = comparison["upper_group"] - comparison["lower_group"]
    comparison["group_to_row_width_ratio"] = (
        comparison["group_interval_width"] / comparison["row_interval_width"]
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    group_path = output_dir / "real_data_validation_group_bootstrap.csv"
    comparison_path = output_dir / "real_data_validation_group_vs_row_bootstrap.csv"
    metadata_path = output_dir / "real_data_validation_group_bootstrap.json"
    group_intervals.to_csv(group_path, index=False)
    comparison.to_csv(comparison_path, index=False)
    metadata = {
        "status": "completed",
        "method": "ordinary cluster bootstrap with duplicate_group_id as the sampling unit",
        "source_training_run_id": SOURCE_RUN_ID,
        "source_training_artifact_id": SOURCE_ARTIFACT_ID,
        "source_data_run_id": DATA_RUN_ID,
        "source_data_artifact_id": DATA_ARTIFACT_ID,
        "source_training_revision": "9fbed7d25619ce6848b02a4dbf5a3d5a59fa1d78",
        "source_data_revision": "43f4895873ca1b6ca95ab47284f4bdd6e82267a7",
        "source_training_artifact_sha256": (
            "358aa4c578b22bff927a1ffdc7ed857775fca7f53d9d59f19dea8e2e954a8729"
        ),
        "source_data_artifact_sha256": (
            "16d5becb2cd61f3465dab719b6f45b59d2d775a78df8a990660045aa615b33ca"
        ),
        "validation_rows": inputs["validation_rows"],
        "validation_group_count": inputs["validation_group_count"],
        "group_diagnostics": group_diagnostics,
        "n_resamples": int(n_resamples),
        "confidence": 0.95,
        "random_seed": int(random_seed),
        "inputs": inputs,
        "test_labels_features_predictions_or_metrics_read": False,
        "training_features_or_labels_read": False,
        "sensitive_attributes_read": False,
        "model_artifacts_deserialized": False,
        "calibration_or_threshold_analysis_performed": False,
        "raw_validation_review_repeated": False,
        "limitations": [
            "Group bootstrap intervals treat duplicate feature groups as the sampling units.",
            (
                "There are 23 repeated validation groups among 6,000 validation rows; "
                "the remaining validation rows are singleton groups."
            ),
            (
                "The cluster bootstrap is a sensitivity comparison to the already-completed "
                "row bootstrap, not a correction for every possible source of dependence."
            ),
            (
                "No fairness, feature-based challenger or explainability analysis is "
                "performed by this runner."
            ),
        ],
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "group_intervals": group_path,
        "row_comparison": comparison_path,
        "metadata": metadata_path,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-artifact-dir", type=Path, required=True)
    parser.add_argument("--data-artifact-dir", type=Path, required=True)
    parser.add_argument(
        "--row-bootstrap-csv",
        type=Path,
        default=Path("reports/tables/real_data_validation_confidence_intervals.csv"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("reports/group_bootstrap"))
    parser.add_argument("--n-resamples", type=int, default=1000)
    parser.add_argument("--random-seed", type=int, default=42)
    args = parser.parse_args()
    outputs = run_group_bootstrap(
        args.training_artifact_dir,
        args.data_artifact_dir,
        args.row_bootstrap_csv,
        args.output_dir,
        n_resamples=args.n_resamples,
        random_seed=args.random_seed,
    )
    for name, path in outputs.items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
