"""Run an isolated feature-engineering challenger on train/validation sidecars.

Example:
    python scripts/run_feature_engineering_challenge.py \
      --sidecar-dir /path/to/validation_sidecars \
      --output-dir reports/feature_engineering_challenge

Only train and validation sidecars are read. No test partition, candidate artifact,
core training pipeline, or production decision interface is used or modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from challenges.feature_engineering import (  # noqa: E402
    BASE_FEATURE_COLUMNS,
    DELAY_COUNT,
    FINAL_CHALLENGER_FEATURES,
    SCREENING_FEATURE_SETS,
    FeatureEngineeringError,
    build_engineered_features,
    build_logistic_pipeline,
)

LOGGER = logging.getLogger("creditguard.feature_engineering_challenge")
RANDOM_SEED = 42
CV_FOLDS = 5
REGULARIZATION_C = 0.1
DEFAULT_BOOTSTRAP_RESAMPLES = 1_000


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Required sidecar is missing: {path}")
    return pd.read_csv(path)


def load_train_validation_sidecars(sidecar_dir: Path) -> dict[str, Any]:
    """Read, hash-check and align only the train/validation sidecars."""
    manifest_path = sidecar_dir / "validation_sidecar_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Sidecar manifest is required: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_schema = list(BASE_FEATURE_COLUMNS)
    schema = manifest.get("feature_schema", {})
    if schema.get("column_count") != 21 or schema.get("columns_in_order") != expected_schema:
        raise ValueError("Sidecar manifest does not match the canonical 21-feature contract.")
    if manifest.get("partitions", {}).get("train", {}).get("row_count") != 18_000:
        raise ValueError("Training sidecar manifest must declare exactly 18,000 rows.")
    if manifest.get("partitions", {}).get("validation", {}).get("row_count") != 6_000:
        raise ValueError("Validation sidecar manifest must declare exactly 6,000 rows.")

    def load_partition(name: str) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.DataFrame]:
        expected_names = {
            "features": f"{name}_features.csv",
            "labels": f"{name}_labels.csv",
            "groups": f"{name}_duplicate_groups.csv",
            "sensitive": f"{name}_sensitive_attributes.csv",
        }
        frames: dict[str, pd.DataFrame] = {}
        file_manifest = manifest.get("files", {})
        for key, filename in expected_names.items():
            path = sidecar_dir / filename
            expected_hash = file_manifest.get(filename, {}).get("sha256")
            if not expected_hash:
                raise ValueError(f"Manifest hash missing for {filename}.")
            observed_hash = sha256_file(path)
            if observed_hash != expected_hash:
                raise ValueError(f"SHA256 mismatch for {filename}.")
            frames[key] = _read_csv(path)

        feature_frame = frames["features"]
        if list(feature_frame.columns) != ["row_key", *expected_schema]:
            raise ValueError(f"{name} features do not match the exact 21-column order.")
        if list(frames["labels"].columns) != ["row_key", "target"]:
            raise ValueError(f"{name} labels must contain row_key,target.")
        if list(frames["groups"].columns) != ["row_key", "duplicate_group_id"]:
            raise ValueError(f"{name} duplicate groups have an invalid schema.")
        if list(frames["sensitive"].columns) != ["row_key", "SEX", "MARRIAGE"]:
            raise ValueError(f"{name} sensitive attributes have an invalid schema.")
        keys = feature_frame["row_key"]
        if keys.isna().any() or keys.duplicated().any():
            raise ValueError(f"{name} row keys must be present and unique.")
        aligned: dict[str, pd.DataFrame] = {}
        for key in ("labels", "groups", "sensitive"):
            frame = frames[key]
            if frame["row_key"].isna().any() or frame["row_key"].duplicated().any():
                raise ValueError(f"{name} {key} row keys must be present and unique.")
            if set(frame["row_key"]) != set(keys):
                raise ValueError(f"{name} {key} row-key membership differs from features.")
            aligned[key] = frame.set_index("row_key").reindex(keys).reset_index()
        X = feature_frame.drop(columns="row_key").copy()
        X.index = pd.Index(keys.astype(str), name="row_key")
        y = aligned["labels"].set_index("row_key").loc[X.index, "target"].astype(int)
        groups = aligned["groups"].set_index("row_key").loc[X.index, "duplicate_group_id"]
        sensitive = aligned["sensitive"].set_index("row_key").loc[X.index, ["SEX", "MARRIAGE"]]
        if y.isna().any() or set(y.unique()) != {0, 1}:
            raise ValueError(
                f"{name} labels must contain both binary classes without missing values."
            )
        if groups.isna().any() or groups.astype(str).str.strip().eq("").any():
            raise ValueError(f"{name} duplicate group IDs must be non-blank.")
        return X, y.rename("target"), groups.rename("duplicate_group_id"), sensitive

    train = load_partition("train")
    validation = load_partition("validation")
    if set(train[0].index).intersection(validation[0].index):
        raise ValueError("Train and validation row keys overlap.")
    if set(train[2]).intersection(validation[2]):
        raise ValueError("A duplicate-feature group crosses train and validation.")
    return {
        "X_train": train[0],
        "y_train": train[1],
        "groups_train": train[2],
        "sensitive_train": train[3],
        "X_validation": validation[0],
        "y_validation": validation[1],
        "groups_validation": validation[2],
        "sensitive_validation": validation[3],
        "source_dataset_sha256": manifest.get("source_dataset_sha256"),
        "train_source_index_sha256": manifest["partitions"]["train"].get(
            "source_index_membership_sha256"
        ),
        "validation_source_index_sha256": manifest["partitions"]["validation"].get(
            "source_index_membership_sha256"
        ),
        "train_row_key_sha256": manifest["partitions"]["train"].get("row_key_membership_sha256"),
        "validation_row_key_sha256": manifest["partitions"]["validation"].get(
            "row_key_membership_sha256"
        ),
        "sidecar_manifest_sha256": sha256_file(manifest_path),
        "train_duplicate_group_count": int(train[2].nunique()),
        "validation_duplicate_group_count": int(validation[2].nunique()),
    }


def calculate_metrics(y_true: np.ndarray | pd.Series, probability: np.ndarray) -> dict[str, float]:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probability, dtype=float)
    if p.ndim != 1 or len(p) != len(y) or not np.isfinite(p).all():
        raise ValueError("Predicted probabilities must be finite, one-dimensional and aligned.")
    if ((p < 0) | (p > 1)).any():
        raise ValueError("Predicted probabilities must lie in [0, 1].")
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier_score": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
    }


def run_grouped_cv(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    *,
    random_seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Screen fixed feature families using five duplicate-aware folds on train only."""
    splitter = StratifiedGroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=random_seed)
    folds = list(splitter.split(X, y, groups))
    fold_rows: list[dict[str, Any]] = []
    coefficient_rows: list[dict[str, Any]] = []
    for set_name, features in SCREENING_FEATURE_SETS.items():
        LOGGER.info("Training-only CV: %s", set_name)
        for fold_number, (train_positions, heldout_positions) in enumerate(folds, start=1):
            fold_train_groups = set(groups.iloc[train_positions])
            fold_heldout_groups = set(groups.iloc[heldout_positions])
            if fold_train_groups.intersection(fold_heldout_groups):
                raise RuntimeError("Duplicate group crossed a CV fold boundary.")
            estimator = build_logistic_pipeline(
                features,
                regularization_c=REGULARIZATION_C,
                random_seed=random_seed,
            )
            X_fold_train = X.iloc[train_positions]
            y_fold_train = y.iloc[train_positions]
            X_fold_heldout = X.iloc[heldout_positions]
            y_fold_heldout = y.iloc[heldout_positions]
            estimator.fit(X_fold_train, y_fold_train)
            heldout_probability = estimator.predict_proba(X_fold_heldout)[:, 1]
            train_probability = estimator.predict_proba(X_fold_train)[:, 1]
            heldout_metrics = calculate_metrics(y_fold_heldout, heldout_probability)
            train_metrics = calculate_metrics(y_fold_train, train_probability)
            fold_rows.append(
                {
                    "feature_set": set_name,
                    "fold": fold_number,
                    "training_rows": len(train_positions),
                    "heldout_rows": len(heldout_positions),
                    "training_groups": len(fold_train_groups),
                    "heldout_groups": len(fold_heldout_groups),
                    "group_overlap": False,
                    **{f"val_{key}": value for key, value in heldout_metrics.items()},
                    **{f"train_{key}": value for key, value in train_metrics.items()},
                    "roc_auc_generalisation_gap": (
                        train_metrics["roc_auc"] - heldout_metrics["roc_auc"]
                    ),
                    "log_loss_generalisation_gap": (
                        heldout_metrics["log_loss"] - train_metrics["log_loss"]
                    ),
                }
            )
            if set_name == "repayment_two_feature":
                names = list(estimator.named_steps["preprocessor"].get_feature_names_out())
                coefficients = estimator.named_steps["model"].coef_[0]
                for feature in features:
                    position = names.index(f"numeric__{feature}")
                    value = float(coefficients[position])
                    coefficient_rows.append(
                        {
                            "feature": feature,
                            "fold": fold_number,
                            "standardized_coefficient": value,
                            "absolute_standardized_coefficient": abs(value),
                        }
                    )
    return pd.DataFrame(fold_rows), pd.DataFrame(coefficient_rows)


def summarize_cv(fold_results: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "val_roc_auc",
        "val_pr_auc",
        "val_brier_score",
        "val_log_loss",
        "roc_auc_generalisation_gap",
        "log_loss_generalisation_gap",
    ]
    records: list[dict[str, Any]] = []
    for name, frame in fold_results.groupby("feature_set", sort=False):
        record: dict[str, Any] = {"feature_set": name}
        for metric in metrics:
            record[f"{metric}_mean"] = float(frame[metric].mean())
            record[f"{metric}_std"] = float(frame[metric].std(ddof=1))
        record["folds"] = int(frame["fold"].nunique())
        records.append(record)
    return pd.DataFrame(records)


def _rank_tie_groups(
    probability: np.ndarray,
    *,
    descending: bool,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return a stable score order and contiguous indices for tied scores."""
    score_key = -probability if descending else probability
    order = np.argsort(score_key, kind="mergesort")
    sorted_scores = score_key[order]
    group_start = np.r_[True, np.diff(sorted_scores) != 0]
    group_indices = np.cumsum(group_start, dtype=np.int64) - 1
    return order, group_indices, int(group_indices[-1] + 1)


def _weighted_roc_auc(
    y: np.ndarray,
    weights: np.ndarray,
    order: np.ndarray,
    tie_groups: np.ndarray,
    n_tie_groups: int,
) -> float:
    """Compute weighted Mann–Whitney AUC, averaging within tied scores."""
    ordered_y = y[order]
    ordered_weights = weights[order]
    positive_by_tie = np.bincount(
        tie_groups,
        weights=ordered_weights * ordered_y,
        minlength=n_tie_groups,
    )
    negative_by_tie = np.bincount(
        tie_groups,
        weights=ordered_weights * (1 - ordered_y),
        minlength=n_tie_groups,
    )
    negative_before = np.cumsum(negative_by_tie) - negative_by_tie
    positive_total = positive_by_tie.sum()
    negative_total = negative_by_tie.sum()
    if positive_total <= 0 or negative_total <= 0:
        raise ValueError("ROC-AUC requires positive and negative sample weight.")
    concordant = positive_by_tie * (negative_before + 0.5 * negative_by_tie)
    return float(concordant.sum() / (positive_total * negative_total))


def _weighted_average_precision(
    y: np.ndarray,
    weights: np.ndarray,
    order: np.ndarray,
    tie_groups: np.ndarray,
    n_tie_groups: int,
) -> float:
    """Compute weighted stepwise average precision, grouping tied scores."""
    ordered_y = y[order]
    ordered_weights = weights[order]
    positive_by_tie = np.bincount(
        tie_groups,
        weights=ordered_weights * ordered_y,
        minlength=n_tie_groups,
    )
    total_by_tie = np.bincount(
        tie_groups,
        weights=ordered_weights,
        minlength=n_tie_groups,
    )
    positive_total = positive_by_tie.sum()
    if positive_total <= 0:
        raise ValueError("Average precision requires positive sample weight.")
    true_positive = np.cumsum(positive_by_tie)
    cumulative_total = np.cumsum(total_by_tie)
    precision = np.divide(
        true_positive,
        cumulative_total,
        out=np.zeros_like(true_positive),
        where=cumulative_total > 0,
    )
    recall_increment = positive_by_tie / positive_total
    return float(np.dot(recall_increment, precision))


def paired_group_bootstrap(
    y: pd.Series,
    baseline_probability: np.ndarray,
    challenger_probability: np.ndarray,
    duplicate_groups: pd.Series,
    *,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    random_seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Estimate paired metric deltas with a duplicate-group cluster bootstrap.

    Sampling groups with replacement is equivalent to assigning each row the
    multiplicity of its containing group. Precomputed tied-score ranks avoid
    sorting the same probability vectors on every resample.
    """
    if n_resamples < 100:
        raise ValueError("At least 100 valid group-bootstrap resamples are required.")
    if not y.index.equals(duplicate_groups.index):
        raise ValueError("Validation labels and duplicate groups must be row-key aligned.")
    y_values = y.to_numpy(dtype=np.int8)
    baseline = np.asarray(baseline_probability, dtype=float)
    challenger = np.asarray(challenger_probability, dtype=float)
    group_values = duplicate_groups.astype(str).to_numpy()
    if len(y_values) != len(baseline) or len(y_values) != len(challenger):
        raise ValueError("Bootstrap probability vectors must align with validation labels.")
    for probability in (baseline, challenger):
        if probability.ndim != 1 or not np.isfinite(probability).all():
            raise ValueError("Bootstrap probabilities must be finite one-dimensional arrays.")
        if np.any((probability < 0) | (probability > 1)):
            raise ValueError("Bootstrap probabilities must lie in [0, 1].")

    unique_groups, inverse = np.unique(group_values, return_inverse=True)
    baseline_roc_order, baseline_roc_ties, baseline_roc_n = _rank_tie_groups(
        baseline, descending=False
    )
    challenger_roc_order, challenger_roc_ties, challenger_roc_n = _rank_tie_groups(
        challenger, descending=False
    )
    baseline_pr_order, baseline_pr_ties, baseline_pr_n = _rank_tie_groups(
        baseline, descending=True
    )
    challenger_pr_order, challenger_pr_ties, challenger_pr_n = _rank_tie_groups(
        challenger, descending=True
    )
    epsilon = np.finfo(float).eps

    def row_losses(probability: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        clipped = np.clip(probability, epsilon, 1.0 - epsilon)
        brier = (probability - y_values) ** 2
        logloss = -(
            y_values * np.log(clipped)
            + (1 - y_values) * np.log1p(-clipped)
        )
        return brier, logloss

    baseline_brier, baseline_logloss = row_losses(baseline)
    challenger_brier, challenger_logloss = row_losses(challenger)
    rng = np.random.default_rng(random_seed)
    metric_names = ("roc_auc", "pr_auc", "brier_score", "log_loss")
    differences: dict[str, list[float]] = {name: [] for name in metric_names}
    attempts = 0
    while len(differences["roc_auc"]) < n_resamples:
        attempts += 1
        if attempts > n_resamples * 50:
            raise RuntimeError("Unable to obtain the requested valid group-bootstrap draws.")
        selected = rng.integers(0, len(unique_groups), size=len(unique_groups))
        multiplicity = np.bincount(selected, minlength=len(unique_groups))
        weights = multiplicity[inverse].astype(float)
        total_weight = weights.sum()
        positive_weight = np.dot(weights, y_values)
        negative_weight = total_weight - positive_weight
        if positive_weight <= 0 or negative_weight <= 0:
            continue

        base_auc = _weighted_roc_auc(
            y_values, weights, baseline_roc_order, baseline_roc_ties, baseline_roc_n
        )
        challenger_auc = _weighted_roc_auc(
            y_values,
            weights,
            challenger_roc_order,
            challenger_roc_ties,
            challenger_roc_n,
        )
        base_ap = _weighted_average_precision(
            y_values, weights, baseline_pr_order, baseline_pr_ties, baseline_pr_n
        )
        challenger_ap = _weighted_average_precision(
            y_values, weights, challenger_pr_order, challenger_pr_ties, challenger_pr_n
        )
        differences["roc_auc"].append(challenger_auc - base_auc)
        differences["pr_auc"].append(challenger_ap - base_ap)
        differences["brier_score"].append(
            float(np.dot(weights, challenger_brier - baseline_brier) / total_weight)
        )
        differences["log_loss"].append(
            float(np.dot(weights, challenger_logloss - baseline_logloss) / total_weight)
        )

    point_base = calculate_metrics(y_values, baseline)
    point_challenger = calculate_metrics(y_values, challenger)
    summaries = {}
    for name, values in differences.items():
        array = np.asarray(values, dtype=float)
        summaries[name] = {
            "point_difference_challenger_minus_baseline": (
                point_challenger[name] - point_base[name]
            ),
            "bootstrap_mean_difference": float(array.mean()),
            "ci_2_5": float(np.quantile(array, 0.025)),
            "ci_97_5": float(np.quantile(array, 0.975)),
        }
    return {
        "sampling_unit": "duplicate_group_id",
        "implementation": "group multiplicity mapped to row sample weights",
        "n_validation_rows": int(len(y_values)),
        "n_validation_groups": int(len(unique_groups)),
        "valid_resamples": int(n_resamples),
        "attempts": int(attempts),
        "confidence_level": 0.95,
        "random_seed": int(random_seed),
        "differences": summaries,
    }

def subgroup_feature_summary(
    X: pd.DataFrame,
    sensitive: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate feature distributions by protected attributes; never fit on them."""
    engineered = build_engineered_features(X)
    values = pd.concat(
        [
            X[["AGE"]].rename(columns={"AGE": "age_years"}),
            engineered[[DELAY_COUNT, "maximum_documented_delay_code"]],
        ],
        axis=1,
    )
    aligned = pd.concat([values, sensitive.loc[X.index]], axis=1)
    aligned["AGE_BAND"] = pd.cut(
        aligned["age_years"],
        bins=[-np.inf, 29, 39, 49, 59, np.inf],
        labels=["18-29", "30-39", "40-49", "50-59", "60+"],
        right=True,
    )
    results: list[dict[str, Any]] = []
    for group_name in ("SEX", "MARRIAGE", "AGE_BAND"):
        for group_value, subset in aligned.groupby(group_name, observed=True):
            for feature in (DELAY_COUNT, "maximum_documented_delay_code"):
                results.append(
                    {
                        "grouping": group_name,
                        "group_value": str(group_value),
                        "feature": feature,
                        "row_count": int(len(subset)),
                        "mean": float(subset[feature].mean()),
                        "median": float(subset[feature].median()),
                        "q90": float(subset[feature].quantile(0.90)),
                    }
                )
    return pd.DataFrame(results)


def _write_cv_figure(summary: pd.DataFrame, path: Path) -> None:
    order = [
        "baseline_21",
        "delay_count_only",
        "maximum_severity_only",
        "repayment_two_feature",
        "repayment_three_feature",
        "utilisation_only",
        "payment_activity_only",
        "all_eight_candidate_summaries",
    ]
    chart = summary.set_index("feature_set").reindex(order).dropna(subset=["val_roc_auc_mean"])
    labels = [name.replace("_", "\n") for name in chart.index]
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.errorbar(
        np.arange(len(chart)),
        chart["val_roc_auc_mean"],
        yerr=chart["val_roc_auc_std"],
        fmt="o",
        capsize=4,
    )
    ax.set_xticks(np.arange(len(chart)), labels)
    ax.set_ylabel("Mean held-out ROC-AUC (5-fold grouped CV)")
    ax.set_title("Training-only feature-family screening")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _write_validation_figure(metrics: pd.DataFrame, path: Path) -> None:
    delta = metrics.set_index("metric")["challenger_minus_baseline"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(delta.index, delta.values)
    ax.axhline(0, linewidth=1)
    ax.set_ylabel("Challenger minus baseline")
    ax.set_title("Validation comparison — positive is better for ROC/PR-AUC")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run_challenge(
    sidecar_dir: Path,
    output_dir: Path,
    *,
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    random_seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    sidecars = load_train_validation_sidecars(sidecar_dir)
    X_train = sidecars["X_train"]
    y_train = sidecars["y_train"]
    groups_train = sidecars["groups_train"]
    X_validation = sidecars["X_validation"]
    y_validation = sidecars["y_validation"]
    groups_validation = sidecars["groups_validation"]

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "tables").mkdir(exist_ok=True)
    (output_dir / "figures").mkdir(exist_ok=True)
    fold_results, coefficient_results = run_grouped_cv(
        X_train, y_train, groups_train, random_seed=random_seed
    )
    cv_summary = summarize_cv(fold_results)
    fold_results.to_csv(output_dir / "tables" / "feature_screening_cv_folds.csv", index=False)
    cv_summary.to_csv(output_dir / "tables" / "feature_screening_cv_summary.csv", index=False)
    coefficient_results.to_csv(
        output_dir / "tables" / "final_feature_coefficients_by_fold.csv", index=False
    )

    # The feature set is fixed from training-only CV and the predeclared simplicity rule.
    # The validation partition is used once, solely for this baseline/challenger pair.
    baseline_model = build_logistic_pipeline(
        (),
        regularization_c=REGULARIZATION_C,
        random_seed=random_seed,
    )
    challenger_model = build_logistic_pipeline(
        FINAL_CHALLENGER_FEATURES,
        regularization_c=REGULARIZATION_C,
        random_seed=random_seed,
    )
    baseline_model.fit(X_train, y_train)
    challenger_model.fit(X_train, y_train)
    baseline_probability = baseline_model.predict_proba(X_validation)[:, 1]
    challenger_probability = challenger_model.predict_proba(X_validation)[:, 1]
    baseline_metrics = calculate_metrics(y_validation, baseline_probability)
    challenger_metrics = calculate_metrics(y_validation, challenger_probability)
    validation_metrics = pd.DataFrame(
        [
            {
                "metric": name,
                "baseline_21": baseline_metrics[name],
                "challenger_23": challenger_metrics[name],
                "challenger_minus_baseline": challenger_metrics[name] - baseline_metrics[name],
                "direction_of_improvement": "higher" if name in {"roc_auc", "pr_auc"} else "lower",
            }
            for name in baseline_metrics
        ]
    )
    validation_metrics.to_csv(
        output_dir / "tables" / "final_validation_comparison.csv", index=False
    )
    uncertainty = paired_group_bootstrap(
        y_validation,
        baseline_probability,
        challenger_probability,
        groups_validation,
        n_resamples=bootstrap_resamples,
        random_seed=random_seed,
    )
    (output_dir / "tables" / "paired_group_bootstrap.json").write_text(
        json.dumps(uncertainty, indent=2) + "\n", encoding="utf-8"
    )

    subgroup_summary = subgroup_feature_summary(X_train, sidecars["sensitive_train"])
    subgroup_summary.to_csv(
        output_dir / "tables" / "training_feature_summary_by_subgroup.csv", index=False
    )
    _write_cv_figure(cv_summary, output_dir / "figures" / "training_cv_roc_auc_screening.svg")
    _write_validation_figure(
        validation_metrics, output_dir / "figures" / "final_validation_metric_deltas.svg"
    )

    coefficient_summary = coefficient_results.groupby("feature").agg(
        mean_standardized_coefficient=("standardized_coefficient", "mean"),
        sd_standardized_coefficient=("standardized_coefficient", "std"),
        positive_fold_share=("standardized_coefficient", lambda values: float((values > 0).mean())),
    ).reset_index()
    coefficient_summary.to_csv(
        output_dir / "tables" / "final_feature_coefficient_stability.csv", index=False
    )
    engineered_train = build_engineered_features(X_train)
    engineered_correlations = engineered_train.loc[:, list(FINAL_CHALLENGER_FEATURES)].corr()

    results = {
        "experiment": {
            "training_rows": int(len(X_train)),
            "validation_rows": int(len(X_validation)),
            "training_duplicate_groups": int(groups_train.nunique()),
            "validation_duplicate_groups": int(groups_validation.nunique()),
            "cv": "StratifiedGroupKFold",
            "cv_folds": CV_FOLDS,
            "random_seed": int(random_seed),
            "regularization_c": REGULARIZATION_C,
            "estimator": "LogisticRegression(lbfgs, max_iter=2000)",
            "selection_partition": "training_only",
            "validation_used_for_selection": False,
            "test_data_accessed": False,
            "baseline_feature_count": 21,
            "challenger_feature_count": 23,
            "retained_engineered_features": list(FINAL_CHALLENGER_FEATURES),
            "candidate_feature_families": {
                "repayment": [
                    DELAY_COUNT,
                    "maximum_documented_delay_code",
                    "recent_minus_older_delay_month_count",
                ],
                "utilisation": [
                    "mean_statement_utilisation",
                    "peak_statement_utilisation",
                    "statement_utilisation_std",
                ],
                "payment_activity": [
                    "mean_signed_log_previous_payment",
                    "signed_log_previous_payment_std",
                ],
            },
            "sidecar_manifest_sha256": sidecars["sidecar_manifest_sha256"],
            "source_dataset_sha256": sidecars["source_dataset_sha256"],
            "train_source_index_sha256": sidecars["train_source_index_sha256"],
            "validation_source_index_sha256": sidecars["validation_source_index_sha256"],
        },
        "cross_validation_summary": cv_summary.to_dict(orient="records"),
        "validation_metrics": {
            "baseline_21": baseline_metrics,
            "challenger_23": challenger_metrics,
            "challenger_minus_baseline": {
                key: challenger_metrics[key] - baseline_metrics[key]
                for key in baseline_metrics
            },
        },
        "paired_group_bootstrap": uncertainty,
        "coefficient_stability": coefficient_summary.to_dict(orient="records"),
        "retained_feature_correlation": engineered_correlations.to_dict(),
        "test_data_accessed": False,
        "model_artifacts_overwritten": False,
        "core_training_pipeline_modified": False,
    }
    (output_dir / "feature_engineering_results.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    LOGGER.info("Feature-engineering challenge complete: %s", output_dir)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sidecar-dir", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "reports" / "feature_engineering_challenge",
    )
    parser.add_argument("--bootstrap-resamples", type=int, default=DEFAULT_BOOTSTRAP_RESAMPLES)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        run_challenge(
            args.sidecar_dir,
            args.output_dir,
            bootstrap_resamples=args.bootstrap_resamples,
            random_seed=args.seed,
        )
    except (FileNotFoundError, ValueError, FeatureEngineeringError) as error:
        LOGGER.error("Feature-engineering challenge failed closed: %s", error)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
