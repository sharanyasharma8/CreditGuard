"""Compare validation-only singleton and repeated-pair group behaviour.

This analysis reads only the frozen validation predictions, validation labels and
validation duplicate-group IDs. It does not open test outcomes or import development.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)

TRAINING_RUN_ID = 46135031900
TRAINING_ARTIFACT_ID = 15260665457
DATA_RUN_ID = 46147611839
DATA_ARTIFACT_ID = 15264840781
PREDICTIONS_SHA256 = "793af16d422e81891cfd3ac7ec9c85a12f26bb9a2b6cfd36f170fb7857a0c1d8"
LABELS_SHA256 = "94ee8fb84cf206e60328a52b206863ad4146d4736b4ea05adeff0ef2a5dd5552"
SPLIT_MANIFEST_SHA256 = "da8600ee1cb741323e342bc4ec47f5662c86ee6435de642e2f08742f85969d2e"
SPLIT_INDICES_SHA256 = "c91211d7418dd19a5e54c0161a89abf3913035fb960a51b47142f4fb33a2e103"
EXPECTED_MODELS = ("logistic_regression", "random_forest", "xgboost")
METRICS = ("roc_auc", "average_precision", "log_loss", "brier_score")
PREDICTION_COLUMNS = [
    "model_name", "row_key", "target_label", "validation_position",
    "raw_probability", "dataset_sha256", "training_split_sha256",
    "validation_split_sha256",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_metrics(y: np.ndarray, probability: np.ndarray) -> dict[str, float | None]:
    """Return threshold-free validation diagnostics; ROC/AP are null if one class."""
    y = np.asarray(y, dtype=int)
    probability = np.asarray(probability, dtype=float)
    if not len(y):
        return {name: None for name in METRICS}
    if (
        not np.isfinite(probability).all()
        or ((probability < 0) | (probability > 1)).any()
    ):
        raise ValueError("Raw probabilities must be finite and in [0, 1].")
    both_classes = len(np.unique(y)) == 2
    return {
        "roc_auc": float(roc_auc_score(y, probability)) if both_classes else None,
        "average_precision": (
            float(average_precision_score(y, probability))
            if both_classes
            else None
        ),
        "log_loss": float(log_loss(y, probability, labels=[0, 1])),
        "brier_score": float(brier_score_loss(y, probability)),
    }


def classify_group_sizes(group_sizes: pd.Series) -> pd.Series:
    """Map group-size Series to stable categories without dropping larger groups."""
    return pd.Series(
        np.where(group_sizes.eq(1), "singleton",
                 np.where(group_sizes.eq(2), "repeated_pair", "other_repeated")),
        index=group_sizes.index,
        name="group_type",
    )


def _distribution(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=float)
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        "median": float(np.median(values)),
        "p10": float(np.quantile(values, 0.10)),
        "p90": float(np.quantile(values, 0.90)),
        "minimum": float(np.min(values)),
        "maximum": float(np.max(values)),
    }


def group_bootstrap_difference(
    y: np.ndarray,
    probability: np.ndarray,
    group_ids: np.ndarray,
    group_types: pd.Series,
    *,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, dict[str, float | int | None]]:
    """Bootstrap pair-minus-singleton metric differences by resampling whole groups.

    Each stratum is resampled independently with replacement, preserving its
    observed number of groups and retaining every member row of a sampled group.
    """
    rng = np.random.default_rng(seed)
    groups_by_type = {
        group_type: np.asarray(sorted(group_types.index[group_types == group_type].astype(str)))
        for group_type in ("singleton", "repeated_pair")
    }
    if not len(groups_by_type["singleton"]) or not len(groups_by_type["repeated_pair"]):
        return {
            metric: {
                "estimate_pair_minus_singleton": None,
                "lower_95": None,
                "upper_95": None,
                "valid_resamples": 0,
                "requested_resamples": n_resamples,
            }
            for metric in METRICS
        }

    positions_by_group = {
        str(group): np.flatnonzero(group_ids.astype(str) == str(group))
        for group in group_types.index.astype(str)
    }
    samples = {metric: [] for metric in METRICS}
    valid_counts = {metric: 0 for metric in METRICS}

    for _ in range(n_resamples):
        sampled_metrics = {}
        for group_type in ("singleton", "repeated_pair"):
            pool = groups_by_type[group_type]
            selected = rng.choice(pool, size=len(pool), replace=True)
            row_positions = np.concatenate(
                [positions_by_group[str(group)] for group in selected]
            )
            sampled_metrics[group_type] = compute_metrics(
                y[row_positions], probability[row_positions]
            )
        for metric in METRICS:
            singleton_value = sampled_metrics["singleton"][metric]
            pair_value = sampled_metrics["repeated_pair"][metric]
            if singleton_value is None or pair_value is None:
                continue
            samples[metric].append(float(pair_value - singleton_value))
            valid_counts[metric] += 1

    output: dict[str, dict[str, float | int | None]] = {}
    for metric in METRICS:
        values = np.asarray(samples[metric], dtype=float)
        output[metric] = {
            "estimate_pair_minus_singleton": None,
            "lower_95": float(np.quantile(values, 0.025)) if len(values) else None,
            "upper_95": float(np.quantile(values, 0.975)) if len(values) else None,
            "valid_resamples": int(valid_counts[metric]),
            "requested_resamples": int(n_resamples),
            "bootstrap_method": (
                "Stratified cluster percentile bootstrap; whole duplicate groups "
                "sampled within group type."
            ),
        }
    return output


def run_challenge(
    training_root: Path,
    data_root: Path,
    output_dir: Path,
    *,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Path]:
    predictions_path = training_root / "data/processed/validation_predictions.parquet"
    labels_path = data_root / "data/processed/validation_labels.csv"
    manifest_path = data_root / "data/processed/split_manifest.json"
    indices_path = data_root / "data/processed/split_indices.csv"
    group_path = (
        data_root
        / "data/processed/validation_sidecars/validation_duplicate_groups.csv"
    )

    for path, expected, name in (
        (predictions_path, PREDICTIONS_SHA256, "validation predictions"),
        (labels_path, LABELS_SHA256, "validation labels"),
        (manifest_path, SPLIT_MANIFEST_SHA256, "split manifest"),
        (indices_path, SPLIT_INDICES_SHA256, "split indices"),
    ):
        if sha256(path) != expected:
            raise ValueError(f"{name} SHA256 mismatch")
    labels = pd.read_csv(labels_path)
    groups_frame = pd.read_csv(group_path)
    if labels.columns.tolist() != ["row_key", "target"]:
        raise ValueError("Validation label schema mismatch")
    if groups_frame.columns.tolist() != ["row_key", "duplicate_group_id"]:
        raise ValueError("Validation duplicate-group schema mismatch")
    if labels["row_key"].duplicated().any() or groups_frame["row_key"].duplicated().any():
        raise ValueError("Validation row keys are not unique")
    labels["row_key"] = labels["row_key"].astype(str)
    groups_frame["row_key"] = groups_frame["row_key"].astype(str)
    if labels["row_key"].tolist() != groups_frame["row_key"].tolist():
        raise ValueError("Validation label/group sidecars do not share canonical key order")
    if (
        len(labels) != 6000
        or labels["target"].isna().any()
        or set(labels["target"].unique()) != {0, 1}
    ):
        raise ValueError("Validation labels are incomplete or non-binary")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        manifest.get("split_overlap") is not False
        or manifest.get("feature_group_overlap") is not False
    ):
        raise ValueError("Split manifest does not attest no cross-split leakage")
    indices = pd.read_csv(
        indices_path,
        usecols=["row_key", "split", "duplicate_group_id"],
    )
    if (indices.groupby("duplicate_group_id")["split"].nunique() > 1).any():
        raise ValueError("A duplicate group crosses split boundaries")
    validation_index = indices.loc[indices["split"].astype(str) == "validation"].copy()
    validation_index["row_key"] = validation_index["row_key"].astype(str)
    group_by_key = validation_index.set_index("row_key")["duplicate_group_id"].astype(str)
    sidecar_group = groups_frame.set_index("row_key")["duplicate_group_id"].astype(str)
    if not group_by_key.sort_index().equals(sidecar_group.sort_index()):
        raise ValueError("Validation sidecar group IDs differ from persisted split indices")

    row_level = labels.merge(groups_frame, on="row_key", how="inner", validate="one_to_one")
    group_sizes = row_level.groupby("duplicate_group_id").size()
    type_map = classify_group_sizes(group_sizes)
    row_level["group_type"] = row_level["duplicate_group_id"].map(type_map)
    if set(row_level["group_type"].unique()) - {"singleton", "repeated_pair", "other_repeated"}:
        raise ValueError("Unexpected group category")
    group_outcomes = row_level.groupby("duplicate_group_id").agg(
        group_size=("target", "size"),
        defaults=("target", "sum"),
        non_defaults=("target", lambda values: int((values == 0).sum())),
    )
    group_outcomes["group_type"] = type_map
    group_outcomes["outcome_composition"] = np.select(
        [
            group_outcomes["defaults"].eq(0),
            group_outcomes["defaults"].eq(group_outcomes["group_size"]),
        ],
        ["all_non_default", "all_default"],
        default="mixed_labels",
    )

    predictions = pd.read_parquet(predictions_path)
    if predictions.columns.tolist() != PREDICTION_COLUMNS:
        raise ValueError("Validation prediction schema mismatch")
    if set(predictions["model_name"].astype(str)) != set(EXPECTED_MODELS):
        raise ValueError("Validation prediction candidate set mismatch")
    row_keys = labels["row_key"].tolist()
    y = labels["target"].to_numpy(dtype=int)
    group_ids = row_level["duplicate_group_id"].astype(str).to_numpy()
    type_series = type_map.copy()
    type_series.index = type_series.index.astype(str)

    group_rows = []
    prediction_rows = []
    bootstrap_rows = []
    within_pair_rows = []
    candidate_point_metrics = {}

    for model_name in EXPECTED_MODELS:
        candidate = predictions.loc[predictions["model_name"].astype(str) == model_name].copy()
        if (
            len(candidate) != 6000
            or candidate["row_key"].astype(str).duplicated().any()
        ):
            raise ValueError(f"{model_name} prediction count/key uniqueness mismatch")
        candidate["row_key"] = candidate["row_key"].astype(str)
        candidate = candidate.sort_values("validation_position", kind="stable")
        if candidate["row_key"].tolist() != row_keys:
            raise ValueError(f"{model_name} prediction row keys/order mismatch")
        if candidate["validation_position"].tolist() != list(range(6000)):
            raise ValueError(f"{model_name} validation positions are not consecutive")
        if not np.array_equal(candidate["target_label"].to_numpy(dtype=int), y):
            raise ValueError(
                f"{model_name} embedded labels do not match canonical validation labels"
            )
        probability = candidate["raw_probability"].to_numpy(dtype=float)
        if (
            not np.isfinite(probability).all()
            or ((probability < 0) | (probability > 1)).any()
        ):
            raise ValueError(f"{model_name} probability values are invalid")

        full_metrics = compute_metrics(y, probability)
        candidate_point_metrics[model_name] = full_metrics
        row_level[f"{model_name}_probability"] = probability

        for group_type in ("singleton", "repeated_pair", "other_repeated"):
            mask = row_level["group_type"].eq(group_type).to_numpy()
            if not mask.any():
                continue
            metrics = compute_metrics(y[mask], probability[mask])
            prediction = _distribution(probability[mask])
            row = {
                "candidate": model_name,
                "group_type": group_type,
                "group_count": int(
                    group_outcomes.loc[
                        group_outcomes["group_type"] == group_type
                    ].shape[0]
                ),
                "row_count": int(mask.sum()),
                "defaults": int(y[mask].sum()),
                "non_defaults": int((y[mask] == 0).sum()),
                "default_rate": float(y[mask].mean()),
                **metrics,
                **{f"probability_{key}": value for key, value in prediction.items()},
            }
            group_rows.append(row)
            prediction_rows.append({
                "candidate": model_name,
                "group_type": group_type,
                **prediction,
            })

        repeated_mask = row_level["group_type"].eq("repeated_pair")
        if repeated_mask.any():
            repeated_rows = row_level.loc[
                repeated_mask, ["row_key", "duplicate_group_id"]
            ].copy()
            repeated_rows["probability"] = probability[repeated_mask.to_numpy()]
            pair_ranges = repeated_rows.groupby("duplicate_group_id")[
                "probability"
            ].agg(lambda values: float(values.max() - values.min()))
            within_pair_rows.append({
                "candidate": model_name,
                "repeated_pair_groups": int(len(pair_ranges)),
                "groups_with_nonidentical_raw_scores": int(
                    (pair_ranges > 1e-12).sum()
                ),
                "maximum_within_pair_probability_range": (
                    float(pair_ranges.max()) if len(pair_ranges) else None
                ),
            })

        differences = group_bootstrap_difference(
            y, probability, group_ids, type_series,
            n_resamples=n_resamples, seed=seed,
        )
        point_by_type = {
            row["group_type"]: row
            for row in group_rows
            if row["candidate"] == model_name
        }
        for metric, result in differences.items():
            singleton_value = point_by_type.get("singleton", {}).get(metric)
            pair_value = point_by_type.get("repeated_pair", {}).get(metric)
            result["estimate_pair_minus_singleton"] = (
                float(pair_value - singleton_value)
                if singleton_value is not None and pair_value is not None
                else None
            )
            bootstrap_rows.append({
                "candidate": model_name,
                "metric": metric,
                **result,
            })

    group_type_summary = (
        group_outcomes.groupby(["group_type", "group_size"], dropna=False)
        .agg(
            group_count=("defaults", "size"),
            rows=("group_size", "sum"),
            defaults=("defaults", "sum"),
            non_defaults=("non_defaults", "sum"),
            mixed_label_groups=(
                "outcome_composition",
                lambda s: int((s == "mixed_labels").sum()),
            ),
            all_default_groups=(
                "outcome_composition",
                lambda s: int((s == "all_default").sum()),
            ),
            all_non_default_groups=(
                "outcome_composition",
                lambda s: int((s == "all_non_default").sum()),
            ),
        )
        .reset_index()
    )
    candidate_metrics_path = (
        output_dir / "real_data_validation_group_type_metrics.csv"
    )
    prediction_distribution_path = (
        output_dir / "real_data_validation_group_type_prediction_distributions.csv"
    )
    outcome_summary_path = (
        output_dir / "real_data_validation_group_type_outcomes.csv"
    )
    bootstrap_path = (
        output_dir / "real_data_validation_group_type_bootstrap.csv"
    )
    within_pair_path = (
        output_dir / "real_data_validation_repeated_pair_score_identity.csv"
    )
    metadata_path = (
        output_dir / "real_data_validation_group_type_challenge.json"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(group_rows).to_csv(candidate_metrics_path, index=False)
    pd.DataFrame(prediction_rows).to_csv(prediction_distribution_path, index=False)
    group_type_summary.to_csv(outcome_summary_path, index=False)
    pd.DataFrame(bootstrap_rows).to_csv(bootstrap_path, index=False)
    pd.DataFrame(within_pair_rows).to_csv(within_pair_path, index=False)

    n_groups = int(group_outcomes.shape[0])
    counts = group_outcomes.groupby("group_type").agg(
        groups=("group_size", "size"),
        rows=("group_size", "sum"),
        defaults=("defaults", "sum"),
        non_defaults=("non_defaults", "sum"),
        conflicting_label_groups=(
            "outcome_composition",
            lambda s: int((s == "mixed_labels").sum()),
        ),
    ).to_dict(orient="index")
    metadata = {
        "status": "completed",
        "scope": "validation partition only",
        "source_training_workflow_run_id": TRAINING_RUN_ID,
        "source_training_artifact_id": TRAINING_ARTIFACT_ID,
        "source_data_workflow_run_id": DATA_RUN_ID,
        "source_data_artifact_id": DATA_ARTIFACT_ID,
        "validation_prediction_sha256": PREDICTIONS_SHA256,
        "validation_label_sha256": LABELS_SHA256,
        "split_manifest_sha256": SPLIT_MANIFEST_SHA256,
        "split_indices_sha256": SPLIT_INDICES_SHA256,
        "validation_rows": int(len(row_level)),
        "validation_unique_groups": n_groups,
        "group_counts_and_outcomes": counts,
        "group_size_counts": {
            str(int(k)): int(v)
            for k, v in group_sizes.value_counts().sort_index().items()
        },
        "full_validation_metrics": candidate_point_metrics,
        "n_group_bootstrap_resamples": int(n_resamples),
        "bootstrap_seed": int(seed),
        "bootstrap_interpretation": (
            "Percentile intervals for repeated-pair minus singleton metric differences; "
            "whole duplicate groups are sampled independently within each group type. "
            "Only 23 validation pair groups are available, so intervals are descriptive "
            "and may be unstable; they do not establish causality or fairness impact."
        ),
        "sensitive_attributes_used": False,
        "test_data_used": False,
        "test_labels_predictions_features_or_metrics_read": False,
        "development_package_imported": False,
        "calibration_or_threshold_tuning_performed": False,
        "champion_selected": False,
        "limitations": [
            "The repeated-pair stratum contains only 23 groups (46 rows).",
            (
                "The singleton stratum is much larger, so group-type metrics have "
                "very different sample sizes."
            ),
            (
                "Repeated feature groups can contain conflicting outcomes; identical raw "
                "scores within a pair do not imply identical outcomes."
            ),
            (
                "This is descriptive model behaviour on the fixed validation partition, "
                "not a causal effect, fairness assessment, or generalisation guarantee."
            ),
            (
                "The separate full-validation group bootstrap does not make the "
                "pair-versus-singleton comparison causal or certify fairness."
            ),
        ],
        "output_files": {
            "group_type_metrics": candidate_metrics_path.name,
            "prediction_distributions": prediction_distribution_path.name,
            "group_outcomes": outcome_summary_path.name,
            "group_bootstrap": bootstrap_path.name,
            "repeated_pair_score_identity": within_pair_path.name,
        },
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "metrics": candidate_metrics_path,
        "prediction_distributions": prediction_distribution_path,
        "group_outcomes": outcome_summary_path,
        "bootstrap": bootstrap_path,
        "within_pair_score_identity": within_pair_path,
        "metadata": metadata_path,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-artifact-dir", type=Path, required=True)
    parser.add_argument("--data-artifact-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    outputs = run_challenge(
        args.training_artifact_dir,
        args.data_artifact_dir,
        args.output_dir,
        n_resamples=args.n_resamples,
        seed=args.seed,
    )
    for name, path in outputs.items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
