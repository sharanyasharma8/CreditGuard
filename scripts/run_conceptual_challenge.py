"""Run the independent CreditGuard conceptual-soundness challenge.

Only verified train/validation sidecars are read. No test files, validation
prediction Parquets, test rows, labels, predictions or outcomes are opened.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import zipfile
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
import statsmodels
import xgboost
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from validation.challenge import fit_statsmodels_logistic_challenger
from validation.explainability import (
    feature_group_ablation,
    grouped_permutation_importance,
    partial_dependence_ice_table,
    permutation_importance_table,
    repayment_delay_monotonicity,
    shap_attribution_tables,
)
from validation.sensitivity import (
    bounded_numeric_input_sensitivity,
    covariate_shift_weighted_metrics,
    hyperparameter_sensitivity,
    missingness_policy_scenarios,
    prior_shift_probability_scenarios,
    seed_stability,
)

FEATURES = [
    "LIMIT_BAL", "EDUCATION", "AGE", "PAY_1", "PAY_2", "PAY_3", "PAY_4",
    "PAY_5", "PAY_6", "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4",
    "BILL_AMT5", "BILL_AMT6", "PAY_AMT1", "PAY_AMT2", "PAY_AMT3",
    "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
]
MODELS = ("logistic_regression", "random_forest", "xgboost")
GROUPS = {
    "repayment_status": [f"PAY_{i}" for i in range(1, 7)],
    "statement_amounts": [f"BILL_AMT{i}" for i in range(1, 7)],
    "payment_amounts": [f"PAY_AMT{i}" for i in range(1, 7)],
    "credit_profile": ["LIMIT_BAL", "EDUCATION", "AGE"],
}
TRAIN_ARCHIVE_SHA = "8c55a6120edb20ba06135f20638a72c38d00097556d7d33601daa3e2d4074449"
DATA_ARCHIVE_SHA = "16d5becb2cd61f3465dab719b6f45b59d2d775a78df8a990660045aa615b33ca"
DATASET_SHA = "e0950b3b66ead082139f09b01deddf92900bcd0486562bfe01f06cf9a88162f2"
RAW_DATASET_SHA = "30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933"
AUDIT_SIDECAR_FILES = {"dq01_large_training_groups.csv", "dq01_training_group_summary.json"}


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def _json_safe(value: Any) -> Any:
    """Convert nested diagnostics to strict JSON; non-finite numbers become null."""
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(_json_safe(value), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_table(path: Path, frame: pd.DataFrame) -> None:
    frame.to_csv(path, index=False, float_format="%.12g", lineterminator="\n")


def verify_archive(path: Path, expected: str, label: str) -> str:
    """Verify pinned archive identity without decompressing unrelated members.

    A ZIP CRC scan would expand every archive member, including prediction
    artifacts outside this challenge. The pinned SHA256 authenticates the exact
    archive bytes; is_zipfile checks the ZIP container structure only.
    """
    observed = digest(path)
    if observed != expected:
        raise RuntimeError(f"{label} archive SHA256 mismatch: {observed}")
    if not zipfile.is_zipfile(path):
        raise RuntimeError(f"{label} artifact is not a valid ZIP archive.")
    return observed


def load_sidecars(
    directory: Path,
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray, dict]:
    manifest_path = directory / "validation_sidecar_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    boundary = manifest.get("security_boundary", {})
    if (
        boundary.get("test_data_exported") is not False
        or boundary.get("test_rows_written") is not False
        or boundary.get("test_features_written") is not False
        or boundary.get("test_labels_written") is not False
        or boundary.get("test_sensitive_attributes_written") is not False
        or boundary.get("test_duplicate_group_ids_written") is not False
        or boundary.get("exported_splits") != ["train", "validation"]
    ):
        raise RuntimeError("Sidecar manifest does not attest train/validation-only export.")
    if manifest.get("source_dataset_sha256") != DATASET_SHA:
        raise RuntimeError("Sidecar source-dataframe checksum differs from the controlled source.")
    if manifest.get("feature_schema", {}).get("columns_in_order") != FEATURES:
        raise RuntimeError("Sidecar feature schema differs from the canonical 21-feature order.")
    expected_files = {
        f"{split}_{kind}.csv"
        for split in ("train", "validation")
        for kind in ("features", "labels", "sensitive_attributes", "duplicate_groups")
    }
    if set(manifest.get("files", {})) != expected_files:
        raise RuntimeError("Unexpected sidecar file allowlist.")
    actual_files = {item.name for item in directory.iterdir() if item.is_file()}
    extras = actual_files - expected_files - {manifest_path.name}
    if not extras.issubset(AUDIT_SIDECAR_FILES):
        raise RuntimeError(
            "Unexpected sidecar directory contents: "
            f"{sorted(extras - AUDIT_SIDECAR_FILES)}"
        )

    def read(split: str) -> tuple[pd.DataFrame, np.ndarray, pd.Series]:
        features = pd.read_csv(directory / f"{split}_features.csv")
        labels = pd.read_csv(directory / f"{split}_labels.csv")
        groups = pd.read_csv(directory / f"{split}_duplicate_groups.csv")
        sensitive = pd.read_csv(
            directory / f"{split}_sensitive_attributes.csv",
            usecols=["row_key", "SEX", "MARRIAGE"],
        )
        frames = {
            "features": features,
            "labels": labels,
            "groups": groups,
            "sensitive": sensitive,
        }
        for name, frame in frames.items():
            if frame["row_key"].isna().any() or frame["row_key"].duplicated().any():
                raise RuntimeError(f"{split} {name} has missing or duplicated row keys.")
            frame["row_key"] = frame["row_key"].astype(str)
        if features.columns.tolist() != ["row_key", *FEATURES]:
            raise RuntimeError(
                f"{split} feature columns differ from the canonical 21-feature order."
            )
        keys = features["row_key"].tolist()
        for name, frame in frames.items():
            if set(frame["row_key"]) != set(keys):
                raise RuntimeError(f"{split} {name} row keys do not align.")
            frame.set_index("row_key", inplace=True)
        X = features.loc[keys, FEATURES].copy()
        raw_target = pd.to_numeric(labels.loc[keys, "target"], errors="coerce")
        raw_groups = groups.loc[keys, "duplicate_group_id"]
        if (
            raw_target.isna().any()
            or not np.isfinite(raw_target.to_numpy(dtype=float)).all()
            or not raw_target.isin([0, 1]).all()
            or raw_groups.isna().any()
            or raw_groups.astype(str).str.strip().eq("").any()
        ):
            raise RuntimeError(f"{split} labels/groups are invalid.")
        y = raw_target.to_numpy(dtype=int)
        group_ids = raw_groups.astype(str)
        if X.isna().any().any() or not np.isfinite(X.to_numpy(dtype=float)).all():
            raise RuntimeError(f"{split} features must be complete and finite.")
        if sensitive[["SEX", "MARRIAGE"]].isna().any().any():
            raise RuntimeError(f"{split} sensitive attributes contain missing values.")
        partition = manifest.get("partitions", {}).get(split, {})
        if (
            partition.get("row_count") != len(X)
            or partition.get("unique_row_key_count") != len(X)
            or partition.get("feature_columns") != FEATURES
        ):
            raise RuntimeError(f"{split} rows or feature schema do not match the sidecar manifest.")
        return X, y, group_ids, sensitive.loc[keys, ["SEX", "MARRIAGE"]].copy()

    X_train, y_train, group_train, sensitive_train = read("train")
    X_validation, y_validation, group_validation, sensitive_validation = read("validation")
    if set(X_train.index).intersection(X_validation.index):
        raise RuntimeError("Training and validation row keys overlap.")
    if set(group_train).intersection(group_validation):
        raise RuntimeError("A duplicate feature group crosses train and validation.")
    for filename, record in manifest["files"].items():
        if digest(directory / filename) != record["sha256"]:
            raise RuntimeError(f"Sidecar checksum mismatch: {filename}")
    return X_train, y_train, X_validation, y_validation, {
        "manifest": manifest,
        "files_sha256": {name: record["sha256"] for name, record in manifest["files"].items()},
        "train_groups": int(group_train.nunique()),
        "validation_groups": int(group_validation.nunique()),
        "_train_sensitive": sensitive_train,
        "_validation_sensitive": sensitive_validation,
    }


def load_models(directory: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load only the three frozen pipelines and their provenance files.

    Supports the real nested workflow-artifact layout and a flat test fixture.
    Other archive members are not enumerated or opened.
    """
    model_directory = directory / "models" if (directory / "models").is_dir() else directory
    provenance_path = (
        directory / "reports" / "training_run_provenance.json"
        if (directory / "reports" / "training_run_provenance.json").is_file()
        else directory / "training_run_provenance.json"
    )
    manifest_path = (
        directory / "data" / "raw" / "dataset_manifest.json"
        if (directory / "data" / "raw" / "dataset_manifest.json").is_file()
        else directory / "dataset_manifest.json"
    )
    expected = {
        f"{name}.{suffix}" for name in MODELS for suffix in ("joblib", "manifest.json")
    }
    actual = {path.name for path in model_directory.iterdir() if path.is_file()}
    if actual != expected:
        raise RuntimeError(
            f"Model directory differs from six-file model allowlist: {actual ^ expected}"
        )
    if not provenance_path.is_file() or not manifest_path.is_file():
        raise RuntimeError("Training provenance or raw dataset manifest is missing.")
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    training_dataset = provenance.get("dataset", {})
    if (
        manifest.get("dataset_sha256") != RAW_DATASET_SHA
        or training_dataset.get("raw_file_sha256") != RAW_DATASET_SHA
        or training_dataset.get("source_dataframe_sha256") != DATASET_SHA
    ):
        raise RuntimeError(
            "Raw workbook or canonical source-dataframe checksum differs from "
            "the controlled source."
        )
    provenance_models = {
        item.get("model_name"): item for item in provenance.get("models", [])
    }
    models = {}
    model_manifests = {}
    for name in MODELS:
        model_path = model_directory / f"{name}.joblib"
        detail_path = model_directory / f"{name}.manifest.json"
        detail = json.loads(detail_path.read_text(encoding="utf-8"))
        source_record = provenance_models.get(name, {})
        if source_record.get("artifact_sha256") != detail.get("artifact_sha256"):
            raise RuntimeError(f"{name} artifact hash differs from the training provenance record.")
        if digest(model_path) != detail.get("artifact_sha256"):
            raise RuntimeError(f"{name} serialized model SHA256 does not match manifest.")
        pipeline = joblib.load(model_path)
        if not hasattr(pipeline, "named_steps") or "preprocessor" not in pipeline.named_steps:
            raise RuntimeError(f"{name} artifact is not the expected fitted Pipeline.")
        preprocessor = pipeline.named_steps["preprocessor"]
        if not hasattr(preprocessor, "force_int_remainder_cols"):
            preprocessor.force_int_remainder_cols = True
        if list(detail.get("feature_names_and_order", [])) != FEATURES:
            raise RuntimeError(f"{name} feature order differs from the serving contract.")
        models[name] = pipeline
        model_manifests[name] = detail
    return models, {"training": provenance, "dataset": manifest, "models": model_manifests}


def attach_ablation_auc_impact(
    ablation: pd.DataFrame,
    baseline: pd.DataFrame,
) -> pd.DataFrame:
    """Attach frozen full-model AUC and signed impact to each refit ablation."""
    required_ablation = {"model", "ablation", "validation_auc"}
    required_baseline = {"model", "roc_auc"}
    if not required_ablation.issubset(ablation.columns):
        raise ValueError("Ablation table is missing required model/group/AUC columns.")
    if not required_baseline.issubset(baseline.columns):
        raise ValueError("Baseline table is missing required model/AUC columns.")
    if baseline["model"].duplicated().any():
        raise ValueError("Baseline must contain exactly one row per model.")
    if baseline.empty or ablation.empty:
        raise ValueError("Baseline and ablation tables must be non-empty.")
    base_auc = pd.to_numeric(baseline["roc_auc"], errors="coerce")
    ablated_auc = pd.to_numeric(ablation["validation_auc"], errors="coerce")
    if (
        not np.isfinite(base_auc.to_numpy(dtype=float)).all()
        or not np.isfinite(ablated_auc.to_numpy(dtype=float)).all()
        or not base_auc.between(0, 1).all()
        or not ablated_auc.between(0, 1).all()
    ):
        raise ValueError("AUC values must be finite and lie in [0, 1].")
    baseline_lookup = baseline[["model", "roc_auc"]].rename(
        columns={"roc_auc": "baseline_validation_auc"}
    )
    result = ablation.merge(
        baseline_lookup, on="model", how="left", validate="many_to_one"
    )
    if result["baseline_validation_auc"].isna().any():
        raise ValueError("An ablation references a model without a frozen baseline AUC.")
    result["auc_drop_vs_full_model"] = (
        result["baseline_validation_auc"] - result["validation_auc"]
    )
    result["auc_change_vs_full_model"] = (
        result["validation_auc"] - result["baseline_validation_auc"]
    )
    result["interpretation"] = (
        "Refit on training rows after group removal; scored on unchanged validation rows. "
        "Predictive association, not a causal effect."
    )
    return result


def high_vif_summary(
    vif: pd.DataFrame, threshold: float = 10.0
) -> dict[str, int | float] | None:
    """Return the count and true maximum of VIF values above a threshold."""
    if "vif" not in vif.columns:
        raise ValueError("VIF diagnostics must contain a 'vif' column.")
    values = pd.to_numeric(vif["vif"], errors="coerce")
    high_values = values.loc[values > threshold]
    if high_values.empty:
        return None
    return {
        "high_vif_terms": int(high_values.size),
        "maximum_vif": float(high_values.max()),
    }


def sensitive_feature_association_screen(
    X_train: pd.DataFrame,
    sensitive_train: pd.DataFrame,
) -> pd.DataFrame:
    """Screen train-only predictor association with separately held sensitive attributes.

    This is an exploratory proxy-risk diagnostic, not a fairness test or proof
    of proxy use, discrimination, or causal influence.
    """
    if not isinstance(X_train, pd.DataFrame) or not isinstance(sensitive_train, pd.DataFrame):
        raise TypeError("Predictors and sensitive attributes must be pandas DataFrames.")
    if not X_train.index.equals(sensitive_train.index):
        raise ValueError("Training predictors and sensitive attributes must align by index.")
    attributes = ("SEX", "MARRIAGE")
    if not set(attributes).issubset(sensitive_train.columns):
        raise ValueError("Sensitive attributes must include SEX and MARRIAGE.")
    if X_train.empty or X_train.isna().any().any():
        raise ValueError("Training predictors must be non-empty and complete.")
    if sensitive_train[list(attributes)].isna().any().any():
        raise ValueError("Sensitive attributes must be complete.")
    rows = []
    for attribute in attributes:
        groups = sensitive_train[attribute].astype(str)
        for feature in X_train.columns:
            values = pd.to_numeric(X_train[feature], errors="coerce")
            if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
                raise ValueError(
                    f"Feature {feature} must be finite numeric for this screen."
                )
            values = values.astype(float)
            if feature == "EDUCATION":
                contingency = pd.crosstab(groups, values)
                if min(contingency.shape) > 1:
                    chi_square = scipy.stats.chi2_contingency(
                        contingency, correction=False
                    )[0]
                    denominator = len(values) * min(
                        contingency.shape[0] - 1, contingency.shape[1] - 1
                    )
                    strength = (
                        float(np.sqrt(chi_square / denominator))
                        if denominator > 0 else 0.0
                    )
                else:
                    strength = 0.0
                measure = "cramers_v"
            else:
                overall_mean = float(values.mean())
                total_sum_squares = float(((values - overall_mean) ** 2).sum())
                between_sum_squares = 0.0
                for _, member_index in values.groupby(groups).groups.items():
                    group_values = values.loc[member_index]
                    between_sum_squares += len(group_values) * (
                        float(group_values.mean()) - overall_mean
                    ) ** 2
                strength = (
                    float(np.sqrt(between_sum_squares / total_sum_squares))
                    if total_sum_squares > 0 else 0.0
                )
                measure = "correlation_ratio_eta"
            rows.append({
                "partition": "train",
                "sensitive_attribute": attribute,
                "feature": str(feature),
                "association_measure": measure,
                "association_strength": strength,
                "observations": int(len(values)),
                "sensitive_groups": int(groups.nunique()),
                "interpretation": (
                    "Univariate association screen only; not proof of proxy use, "
                    "discrimination or causality."
                ),
            })
    return pd.DataFrame(rows).sort_values(
        "association_strength", ascending=False
    ).reset_index(drop=True)


def make_refit_factory(
    name: str,
    fitted: Pipeline,
    *,
    retained: list[str] | None = None,
    overrides: dict | None = None,
):
    columns = retained or FEATURES
    base_estimator = clone(fitted.named_steps["model"])
    if overrides:
        base_estimator.set_params(**overrides)
    if name == "logistic_regression":
        transformers = []
        numeric = [column for column in columns if column != "EDUCATION"]
        if numeric:
            transformers.append(("numeric", StandardScaler(), numeric))
        if "EDUCATION" in columns:
            transformers.append((
                "education",
                OneHotEncoder(handle_unknown="ignore"),
                ["EDUCATION"],
            ))
    else:
        transformers = [("inputs", "passthrough", columns)]
    preprocessor = ColumnTransformer(transformers, remainder="drop")
    return Pipeline([("preprocessor", preprocessor), ("model", base_estimator)])


def stratified_subset(
    X: pd.DataFrame,
    y: np.ndarray,
    rows: int,
    seed: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    from sklearn.model_selection import StratifiedShuffleSplit

    if rows >= len(X):
        return X.copy(), y.copy()
    splitter = StratifiedShuffleSplit(n_splits=1, train_size=rows, random_state=seed)
    positions, _ = next(splitter.split(X, y))
    return X.iloc[positions].copy(), y[positions].copy()


def run(args: argparse.Namespace) -> dict:
    os.environ.setdefault("MPLBACKEND", "Agg")
    import matplotlib.pyplot as plt

    input_mode = getattr(args, "input_mode", "pinned")
    if input_mode == "pinned":
        if args.training_archive is None or args.data_archive is None:
            raise RuntimeError("Pinned mode requires both training and sidecar archives.")
        train_sha = verify_archive(args.training_archive, TRAIN_ARCHIVE_SHA, "training")
        data_sha = verify_archive(args.data_archive, DATA_ARCHIVE_SHA, "sidecar")
    elif input_mode == "local":
        # Local mode consumes the current DVC outputs and verifies every model/
        # sidecar manifest and file hash in place; no workflow archive is required.
        train_sha = None
        data_sha = None
    else:
        raise RuntimeError(f"Unsupported input mode: {input_mode}")
    X_train, y_train, X_val, y_val, sidecar_provenance = load_sidecars(args.sidecar_dir)
    sensitive_train = sidecar_provenance.pop("_train_sensitive")
    sidecar_provenance.pop("_validation_sensitive")
    models, model_provenance = load_models(args.model_dir)
    output = args.output_dir
    tables = output / "tables"
    figures = output / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    baseline_rows = []
    probabilities = {}
    for name, model in models.items():
        probability = model.predict_proba(X_val)[:, 1]
        probabilities[name] = probability
        baseline_rows.append({
            "model": name,
            "validation_rows": int(len(y_val)),
            "validation_default_rate": float(y_val.mean()),
            "roc_auc": float(roc_auc_score(y_val, probability)),
            "average_precision": float(average_precision_score(y_val, probability)),
            "brier_score": float(brier_score_loss(y_val, probability)),
            "log_loss": float(log_loss(y_val, probability, labels=[0, 1])),
        })
    baseline = pd.DataFrame(baseline_rows)
    write_table(tables / "model_baseline_metrics.csv", baseline)

    feature_metadata = {
        "LIMIT_BAL": (
            "Credit limit, NT dollars", "April–September 2005 profile",
            "Continuous amount", "No operational as-of cutoff is available.",
        ),
        "EDUCATION": (
            "Education category", "Profile attribute; collection time unavailable",
            "Categorical code 1–4 in the verified model sidecars",
            "Sidecar source-to-model recoding lineage is not included in the training artifact.",
        ),
        "AGE": (
            "Age in years", "Profile attribute; collection time unavailable",
            "Integer years", "No monotonic age assumption is imposed.",
        ),
        "PAY_1": (
            "Latest repayment status; raw name PAY_0", "September 2005",
            "Ordinal repayment code", "UCI describes -1 and delay codes 1–9; -2/0 are undefined.",
        ),
        **{
            f"PAY_{i}": (
                "Repayment status", month, "Ordinal repayment code",
                "UCI describes -1 and delay codes 1–9; -2/0 are undefined.",
            )
            for i, month in zip(
                range(2, 7),
                ["August 2005", "July 2005", "June 2005", "May 2005", "April 2005"],
            )
        },
        **{
            f"BILL_AMT{i}": (
                "Statement amount, NT dollars", month, "Monthly amount",
                "Negative values retained; prediction-time availability is unverified.",
            )
            for i, month in zip(
                range(1, 7),
                [
                    "September 2005", "August 2005", "July 2005",
                    "June 2005", "May 2005", "April 2005",
                ],
            )
        },
        **{
            f"PAY_AMT{i}": (
                "Previous payment amount, NT dollars", month, "Monthly amount",
                "Payment timing is source-month based; operational cutoff is unavailable.",
            )
            for i, month in zip(
                range(1, 7),
                [
                    "September 2005", "August 2005", "July 2005",
                    "June 2005", "May 2005", "April 2005",
                ],
            )
        },
    }
    feature_review = pd.DataFrame([
        {
            "feature": feature,
            "definition": feature_metadata[feature][0],
            "source_period": feature_metadata[feature][1],
            "measurement": feature_metadata[feature][2],
            "prediction_time_availability": (
                "not independently verifiable; no decision timestamp/as-of cutoff"
            ),
            "model_treatment": feature_metadata[feature][3],
            "causal_interpretation": (
                "not established; associations and fitted-model responses only"
            ),
        }
        for feature in FEATURES
    ])
    write_table(tables / "feature_review.csv", feature_review)

    code_rows = []
    for split, frame in (("train", X_train), ("validation", X_val)):
        for feature in ["EDUCATION", "PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]:
            for code, count in frame[feature].value_counts(dropna=False).sort_index().items():
                code_rows.append({
                    "split": split,
                    "feature": feature,
                    "code": str(code),
                    "count": int(count),
                    "provenance": "verified train/validation sidecar",
                })
        marriage_values = pd.read_csv(
            args.sidecar_dir / f"{split}_sensitive_attributes.csv",
            usecols=["MARRIAGE"],
        )["MARRIAGE"]
        for code, count in marriage_values.value_counts(dropna=False).sort_index().items():
            code_rows.append({
                "split": split,
                "feature": "MARRIAGE",
                "code": str(code),
                "count": int(count),
                "provenance": "verified sensitive-attribute sidecar; not a model predictor",
            })
    write_table(tables / "feature_code_frequencies.csv", pd.DataFrame(code_rows))

    correlations = X_train.corr(numeric_only=True)
    correlation_rows = (
        correlations.where(np.triu(np.ones(correlations.shape), k=1).astype(bool))
        .stack().rename("pearson_correlation").reset_index()
    )
    correlation_rows.columns = ["feature_a", "feature_b", "pearson_correlation"]
    correlation_rows["absolute_correlation"] = correlation_rows["pearson_correlation"].abs()
    correlation_rows.sort_values("absolute_correlation", ascending=False, inplace=True)
    write_table(tables / "training_feature_correlations.csv", correlation_rows)
    high_correlations = correlation_rows.loc[
        correlation_rows["absolute_correlation"] >= 0.80
    ].copy()
    write_table(tables / "correlation_pairs_abs_ge_0_8.csv", high_correlations)

    proxy_associations = sensitive_feature_association_screen(
        X_train, sensitive_train
    )
    write_table(tables / "sensitive_feature_association_screen.csv", proxy_associations)

    fig, axis = plt.subplots(figsize=(12, 10))
    image = axis.imshow(correlations.to_numpy(), aspect="auto", vmin=-1, vmax=1, cmap="coolwarm")
    axis.set_xticks(range(len(FEATURES)), FEATURES, rotation=90, fontsize=7)
    axis.set_yticks(range(len(FEATURES)), FEATURES, fontsize=7)
    axis.set_title("Training-sidecar feature correlation matrix")
    fig.colorbar(image, ax=axis, shrink=0.8)
    fig.tight_layout()
    fig.savefig(figures / "training_feature_correlation.svg", format="svg", metadata={"Date": None})
    plt.close(fig)

    X_diag, y_diag = stratified_subset(X_val, y_val, 1200, args.seed)
    permutation_frames = []
    grouped_frames = []
    pdp_frames = []
    ice_frames = []
    direction_frames = []
    direction_seed_frames = []
    permutation_seed_frames = []
    grouped_seed_frames = []
    diagnostic_seeds = (args.seed, args.seed + 1, args.seed + 2)
    shap_status = {}
    for name, model in models.items():
        individual = permutation_importance_table(
            model, X_diag, y_diag, n_repeats=10, random_seed=args.seed
        )
        individual.insert(0, "model", name)
        permutation_frames.append(individual)
        individual_seed = individual.copy()
        individual_seed["seed"] = args.seed
        permutation_seed_frames.append(individual_seed)
        grouped = grouped_permutation_importance(
            model, X_diag, y_diag, GROUPS, n_repeats=10, random_seed=args.seed
        )
        grouped.insert(0, "model", name)
        grouped_frames.append(grouped)
        grouped_seed = grouped.copy()
        grouped_seed["seed"] = args.seed
        grouped_seed_frames.append(grouped_seed)
        for repeat_seed in diagnostic_seeds[1:]:
            repeated_individual = permutation_importance_table(
                model, X_diag, y_diag, n_repeats=10, random_seed=repeat_seed
            )
            repeated_individual.insert(0, "model", name)
            repeated_individual["seed"] = repeat_seed
            permutation_seed_frames.append(repeated_individual)
            repeated_grouped = grouped_permutation_importance(
                model, X_diag, y_diag, GROUPS,
                n_repeats=10, random_seed=repeat_seed,
            )
            repeated_grouped.insert(0, "model", name)
            repeated_grouped["seed"] = repeat_seed
            grouped_seed_frames.append(repeated_grouped)
        pdp, ice = partial_dependence_ice_table(
            model, X_diag, ["PAY_1", "LIMIT_BAL", "AGE"],
            grid_size=16, max_ice_rows=200, random_seed=args.seed,
        )
        pdp.insert(0, "model", name)
        ice.insert(0, "model", name)
        pdp_frames.append(pdp)
        ice_frames.append(ice)
        for feature in ("PAY_1", "LIMIT_BAL", "AGE"):
            pdp_feature = pdp.loc[pdp["feature"] == feature].sort_values("feature_value")
            ice_feature = ice.loc[ice["feature"] == feature]
            fig, axis = plt.subplots(figsize=(7, 4.5))
            if not ice_feature.empty:
                for _, curve in ice_feature.groupby("ice_sample_index"):
                    axis.plot(
                        curve["feature_value"], curve["predicted_probability"],
                        alpha=0.10, linewidth=0.55,
                    )
            axis.plot(
                pdp_feature["feature_value"],
                pdp_feature["mean_predicted_probability"],
                linewidth=2.2,
            )
            axis.fill_between(
                pdp_feature["feature_value"],
                pdp_feature["prediction_p05"],
                pdp_feature["prediction_p95"],
                alpha=0.15,
            )
            axis.set_xlabel(feature)
            axis.set_ylabel("Predicted default probability")
            axis.set_title(f"{name}: {feature} PDP/ICE (validation subset)")
            fig.tight_layout()
            fig.savefig(
                figures / f"pdp_ice_{name}_{feature}.svg",
                format="svg", metadata={"Date": None},
            )
            plt.close(fig)
        direction = repayment_delay_monotonicity(model, X_diag)
        direction.insert(0, "model", name)
        direction_frames.append(direction)
        for direction_seed in diagnostic_seeds:
            direction_X = (
                X_diag if direction_seed == args.seed
                else stratified_subset(X_val, y_val, 1200, direction_seed)[0]
            )
            repeated_direction = repayment_delay_monotonicity(model, direction_X)
            repeated_direction.insert(0, "model", name)
            repeated_direction["seed"] = direction_seed
            direction_seed_frames.append(repeated_direction)
        try:
            fitted_preprocessor = model.named_steps["preprocessor"]
            transformed = fitted_preprocessor.transform(X_diag.iloc[:100])
            shap_result = shap_attribution_tables(
                model.named_steps["model"],
                transformed,
                feature_names=[
                    str(feature_name).split("__", 1)[-1]
                    for feature_name in fitted_preprocessor.get_feature_names_out()
                ],
                model_name=name,
                output_dir=figures / "shap",
                max_rows=100,
                random_seed=args.seed,
                explainer_kind="linear" if name == "logistic_regression" else "tree",
            )
            write_table(tables / f"shap_summary_{name}.csv", shap_result["summary"])
            write_table(tables / f"shap_dependence_{name}.csv", shap_result["dependence"])
            shap_status[name] = {
                "status": "completed",
                "sample_rows": 100,
                "model_output_space": shap_result["model_output_space"],
            }
        except Exception as error:
            shap_status[name] = {
                "status": "blocked",
                "blocker": f"{type(error).__name__}: {error}",
                "alternative": (
                    "Use 10-repeat individual/grouped permutation and PDP/ICE; "
                    "no SHAP claim."
                ),
            }
    individual_all = pd.concat(permutation_frames, ignore_index=True)
    grouped_all = pd.concat(grouped_frames, ignore_index=True)
    pdp_all = pd.concat(pdp_frames, ignore_index=True)
    ice_all = pd.concat(ice_frames, ignore_index=True)
    direction_all = pd.concat(direction_frames, ignore_index=True)
    write_table(tables / "individual_permutation_importance.csv", individual_all)
    write_table(tables / "grouped_permutation_importance.csv", grouped_all)
    permutation_seed_runs = pd.concat(permutation_seed_frames, ignore_index=True)
    grouped_seed_runs = pd.concat(grouped_seed_frames, ignore_index=True)
    write_table(tables / "permutation_seed_runs.csv", permutation_seed_runs)
    write_table(tables / "grouped_permutation_seed_runs.csv", grouped_seed_runs)
    permutation_seed_summary = permutation_seed_runs.groupby(
        ["model", "feature"], as_index=False
    ).agg(
        importance_mean_across_seeds=("importance_mean", "mean"),
        between_seed_std=("importance_mean", "std"),
        minimum_seed_mean=("importance_mean", "min"),
        maximum_seed_mean=("importance_mean", "max"),
        mean_within_seed_repeat_std=("importance_std", "mean"),
        seed_count=("seed", "nunique"),
    )
    grouped_seed_summary = grouped_seed_runs.groupby(
        ["model", "feature_group"], as_index=False
    ).agg(
        importance_mean_across_seeds=("importance_mean", "mean"),
        between_seed_std=("importance_mean", "std"),
        minimum_seed_mean=("importance_mean", "min"),
        maximum_seed_mean=("importance_mean", "max"),
        mean_within_seed_repeat_std=("importance_std", "mean"),
        seed_count=("seed", "nunique"),
    )
    write_table(tables / "permutation_seed_stability.csv", permutation_seed_summary)
    write_table(tables / "grouped_permutation_seed_stability.csv", grouped_seed_summary)
    write_table(tables / "partial_dependence.csv", pdp_all)
    write_table(tables / "ice_values.csv.gz", ice_all)
    direction_positive = direction_all.loc[
        direction_all["lower_delay_code"].between(1, 8)
        & direction_all["higher_delay_code"].between(2, 9)
    ].copy()
    write_table(tables / "repayment_delay_monotonicity.csv", direction_all)
    direction_summary = direction_positive.groupby("model", as_index=False).agg(
        tested_comparisons=("directional_violation", "size"),
        directional_violations=("directional_violation", "sum"),
        minimum_risk_change=("risk_change", "min"),
    )
    write_table(tables / "repayment_direction_summary.csv", direction_summary)
    direction_seed_runs = pd.concat(direction_seed_frames, ignore_index=True)
    write_table(tables / "repayment_direction_seed_runs.csv", direction_seed_runs)
    direction_seed_summary = direction_seed_runs.groupby(
        ["model", "feature"], as_index=False
    ).agg(
        tested_comparisons=("directional_violation", "size"),
        directional_violations=("directional_violation", "sum"),
        violation_rate=("directional_violation", "mean"),
        mean_risk_change=("risk_change", "mean"),
        minimum_risk_change=("risk_change", "min"),
        maximum_risk_change=("risk_change", "max"),
        seed_count=("seed", "nunique"),
    )
    write_table(tables / "repayment_direction_seed_stability.csv", direction_seed_summary)

    stats = fit_statsmodels_logistic_challenger(X_train, y_train, X_val, y_val)
    developer_lr = probabilities["logistic_regression"]
    difference = np.abs(stats["validation_probability"] - developer_lr)
    replication = pd.DataFrame({
        "validation_row_index": np.arange(len(X_val)),
        "developer_probability": developer_lr,
        "statsmodels_probability": stats["validation_probability"],
        "absolute_difference": difference,
    })
    write_table(tables / "logistic_replication_predictions.csv.gz", replication)
    write_table(tables / "logistic_replication_comparison_summary.csv", pd.DataFrame([{
        "mean_absolute_probability_difference": float(difference.mean()),
        "maximum_absolute_probability_difference": float(difference.max()),
        "validation_rows": int(len(X_val)),
        "statsmodels_validation_auc": stats["metrics"]["validation_roc_auc"],
        "statsmodels_validation_brier": stats["metrics"]["validation_brier_score"],
        "statsmodels_fit_converged": stats["metrics"]["fit_converged"],
        "unpenalized_vs_developer_l2_C_0_1": True,
    }]))
    write_table(tables / "statsmodels_coefficients.csv", stats["coefficients"])
    write_table(tables / "statsmodels_vif.csv", stats["vif"])

    factories = {
        name: (
            lambda seed, n=name, m=model: make_refit_factory(
                n, m, overrides={"random_state": seed}
            )
        )
        for name, model in models.items()
    }
    stability = seed_stability(
        factories, X_train, y_train, X_val, y_val, seeds=tuple(range(args.seed, args.seed + 10))
    )
    write_table(tables / "seed_stability.csv", stability)

    ablation_rows = []
    for name, model in models.items():
        result = feature_group_ablation(
            X_train, y_train, X_val, y_val, GROUPS,
            estimator_factory=lambda retained, n=name, m=model: make_refit_factory(
                n, m, retained=list(retained)
            ),
        )
        result.insert(0, "model", name)
        ablation_rows.append(result)
    ablation = pd.concat(ablation_rows, ignore_index=True)
    ablation = attach_ablation_auc_impact(ablation, baseline)
    write_table(tables / "feature_ablation_summary.csv", ablation)

    noise_rows = []
    monetary = [
        column for column in FEATURES
        if column == "LIMIT_BAL" or column.startswith("BILL_AMT")
        or column.startswith("PAY_AMT")
    ]
    for name, model in models.items():
        result = bounded_numeric_input_sensitivity(
            model, X_diag, y_diag,
            continuous_columns=monetary,
            integer_columns=["AGE"],
            integer_bounds={"AGE": (18, 100)},
            noise_levels=(0.05, 0.10),
            n_repeats=10,
            random_seed=args.seed,
        )
        result.insert(0, "model", name)
        noise_rows.append(result)
    noise = pd.concat(noise_rows, ignore_index=True)
    write_table(tables / "numeric_input_perturbation.csv", noise)

    train_limit_q75 = float(X_train["LIMIT_BAL"].quantile(0.75))
    weights = {
        "limit_bal_upper_quartile_weight_2x": np.where(
            X_val["LIMIT_BAL"] >= train_limit_q75, 2.0, 1.0
        ),
        "age_40_49_weight_1_5x": np.where(X_val["AGE"].between(40, 49), 1.5, 1.0),
        "age_50_plus_weight_3x": np.where(X_val["AGE"] >= 50, 3.0, 1.0),
    }
    shift_rows = []
    for name, model in models.items():
        result = covariate_shift_weighted_metrics(y_val, probabilities[name], X_val, weights)
        result.insert(0, "model", name)
        shift_rows.append(result)
    covariate = pd.concat(shift_rows, ignore_index=True)
    write_table(tables / "covariate_shift_weighted_metrics.csv", covariate)

    prior_rows = []
    for name in MODELS:
        result = prior_shift_probability_scenarios(y_val, probabilities[name], (0.15, 0.22, 0.30))
        result.insert(0, "model", name)
        prior_rows.append(result)
    prior = pd.concat(prior_rows, ignore_index=True)
    write_table(tables / "prior_shift_scenarios.csv", prior)

    from serving.schemas import PredictionRequest
    missing = missingness_policy_scenarios(
        X_val, PredictionRequest,
        missing_rates=(0.05, 0.10), sample_rows=1000, random_seed=args.seed,
    )
    write_table(tables / "missingness_serving_policy.csv", missing)

    # Two fitted/search parameters per candidate are varied independently; no selection is made.
    hp_rows = []
    parameter_candidates = {
        "logistic_regression": ("C", "max_iter"),
        "random_forest": ("max_depth", "min_samples_leaf"),
        "xgboost": ("max_depth", "learning_rate"),
    }
    for name, model in models.items():
        base_parameters = model.named_steps["model"].get_params()
        for parameter in parameter_candidates[name]:
            current = base_parameters.get(parameter)
            if current is None:
                continue
            if parameter == "C":
                values = [max(0.01, float(current) * 0.5), float(current) * 2.0]
            elif parameter == "learning_rate":
                values = [max(0.01, float(current) * 0.8), min(0.5, float(current) * 1.2)]
            elif parameter == "max_iter":
                values = [max(500, int(current) - 500), int(current) + 500]
            elif parameter == "min_samples_leaf":
                values = [max(1, int(current) - 1), int(current) + 1]
            else:
                values = [max(2, int(current) - 1), int(current) + 1]
            result = hyperparameter_sensitivity(
                lambda params, n=name, m=model: make_refit_factory(n, m, overrides=params),
                [{parameter: value} for value in values],
                X_train, y_train, X_val, y_val,
            )
            result.insert(0, "model", name)
            result.insert(1, "parameter", parameter)
            hp_rows.append(result)
    hyper = pd.concat(hp_rows, ignore_index=True) if hp_rows else pd.DataFrame()
    write_table(tables / "hyperparameter_sensitivity.csv", hyper)

    findings = []
    findings.append({
        "finding_id": "CS-01", "area": "intended_use", "severity": "Medium",
        "finding": (
            "The model card does not define intended operational purpose, target "
            "population or decision context; the educational-only restriction is explicit."
        ),
        "evidence_reference": "docs/model_card.md",
        "recommendation": "Obtain an approved intended-use statement before formal reliance.",
        "status": "Open",
    })
    findings.append({
        "finding_id": "CS-02", "area": "prediction_time_availability", "severity": "Medium",
        "finding": (
            "The 2005 monthly records have no operational scoring timestamp/as-of cutoff, "
            "so feature availability and look-ahead exclusion cannot be independently verified."
        ),
        "evidence_reference": "data/data_dictionary.md; tables/feature_review.csv",
        "recommendation": (
            "Document the scoring timestamp and prove input availability at that time."
        ),
        "status": "Open",
    })
    findings.append({
        "finding_id": "CS-03", "area": "undocumented_codes", "severity": "Medium",
        "finding": (
            "UCI does not define PAY -2/0 codes; both occur in train/validation. "
            "Raw EDUCATION 0/5/6 and MARRIAGE 0 codes are undocumented, and "
            "raw-to-sidecar transformation lineage is not evidenced."
        ),
        "evidence_reference": "data/data_dictionary.md; tables/feature_code_frequencies.csv",
        "recommendation": (
            "Obtain source mapping/transform provenance; do not infer code meaning "
            "from observed risk."
        ),
        "status": "Open",
    })
    for row in direction_summary.itertuples(index=False):
        if row.directional_violations:
            findings.append({
                "finding_id": f"CS-04-{row.model}",
                "area": "repayment_direction",
                "severity": "Medium" if row.model == "xgboost" else "Low",
                "finding": (
                    f"{row.model} has {int(row.directional_violations)} of "
                    f"{int(row.tested_comparisons)} adjacent positive-code comparisons "
                    "where increasing delay reduced mean predicted risk on the "
                    "stratified validation diagnostic subset."
                ),
                "evidence_reference": "tables/repayment_delay_monotonicity.csv",
                "recommendation": (
                    "Review the affected one-feature response patterns; do not impose "
                    "monotonic constraints without owner approval."
                ),
                "status": "Open",
            })
    vif_challenge = high_vif_summary(stats["vif"])
    if vif_challenge is not None:
        findings.append({
            "finding_id": "CS-05",
            "area": "independent_logistic_multicollinearity",
            "severity": "Medium",
            "finding": (
                f"{vif_challenge['high_vif_terms']} independent Logit terms have VIF > 10; "
                f"largest VIF is {vif_challenge['maximum_vif']:.2f}."
            ),
            "evidence_reference": "tables/statsmodels_vif.csv",
            "recommendation": (
                "Interpret individual bill coefficients cautiously; assess correlated "
                "monthly blocks jointly."
            ),
            "status": "Open",
        })
    # Controlled training provenance and grouped-CV generalization gap are explicit challenges.
    training_integration = model_provenance["training"].get("integration", {})
    if (
        training_integration.get("integration_was_local_only") is True
        or training_integration.get("pull_request_merged") is False
    ):
        findings.append({
            "finding_id": "CS-06",
            "area": "training_source_provenance",
            "severity": "Medium",
            "finding": (
                "Controlled training provenance records a local-only/unmerged source revision "
                "at artifact creation; artifact hashes are verified, but training source is "
                "not tied to a reviewed merged release revision."
            ),
            "evidence_reference": "provenance.json#/training/integration",
            "recommendation": (
                "Reproduce training from the reviewed integrated source revision and bind "
                "fresh artifacts to that commit before formal reliance."
            ),
            "status": "Open",
        })
    rf_record = model_provenance["training"].get("models", [])
    rf_record = next((item for item in rf_record if item.get("model_name") == "random_forest"), {})
    cv_metrics = rf_record.get("cross_validation_metrics", {})
    train_auc = cv_metrics.get("cv_train_roc_auc_mean")
    valid_auc = cv_metrics.get("cv_roc_auc_mean")
    if (
        train_auc is not None and valid_auc is not None
        and float(train_auc) - float(valid_auc) > 0.10
    ):
        findings.append({
            "finding_id": "CS-07",
            "area": "random_forest_generalization_gap",
            "severity": "Medium",
            "finding": (
                f"Random Forest training-fold ROC-AUC {float(train_auc):.4f} exceeds "
                f"validation-fold ROC-AUC {float(valid_auc):.4f} by "
                f"{float(train_auc) - float(valid_auc):.4f}."
            ),
            "evidence_reference": (
                "training_run_provenance.json#/models/random_forest/"
                "cross_validation_metrics"
            ),
            "recommendation": (
                "Review model complexity and grouped-CV gap in the next development cycle; "
                "do not select a candidate using final-test data."
            ),
            "status": "Open",
        })
    findings_frame = pd.DataFrame(findings)
    findings_frame["severity_rationale"] = findings_frame["severity"].map({
        "Medium": (
            "Material methodology or evidence weakness that can limit interpretation or "
            "independent reproducibility; this does not establish a realised decision impact."
        ),
        "Low": (
            "Bounded diagnostic observation requiring review; no threshold-based or "
            "customer-level impact is inferred from this analysis."
        ),
        "High": (
            "A confirmed control or evidence failure that blocks the affected assessment; "
            "no production approval is implied."
        ),
    })
    findings_frame["limitations"] = (
        "Severity is an assessment rationale, not an automatic policy gate. Results are "
        "limited to approved train/validation evidence and do not establish causality."
    )
    findings_frame["owner"] = "Model Validation"
    write_table(tables / "findings_register.csv", findings_frame)

    # Concise SVG summary figure; detailed PDP/ICE/SHAP SVGs are produced by the helpers.
    fig, axis = plt.subplots(figsize=(8, 4))
    axis.bar(baseline["model"], baseline["roc_auc"])
    axis.set_ylim(0.5, 1.0)
    axis.set_ylabel("Validation ROC-AUC")
    axis.set_title("Frozen candidate baseline — validation only")
    fig.tight_layout()
    fig.savefig(figures / "baseline_validation_auc.svg", format="svg", metadata={"Date": None})
    plt.close(fig)

    figure_caption_rows = []
    for figure_path in sorted(figures.rglob("*.svg")):
        relative = str(figure_path.relative_to(output))
        name = figure_path.name
        if name == "training_feature_correlation.svg":
            caption = "Training-sidecar Pearson correlation matrix; descriptive dependence screen."
            caveat = (
                "Pairwise correlations do not capture all nonlinear dependence "
                "or prove proxy use."
            )
        elif name == "baseline_validation_auc.svg":
            caption = "Frozen candidate ROC-AUC on the approved validation split."
            caveat = "Descriptive discrimination only; not candidate selection or approval."
        elif name.startswith("pdp_ice_"):
            caption = (
                "Partial dependence and sampled ICE response for "
                f"{name.removeprefix('pdp_ice_').replace('_', ' / ')}."
            )
            caveat = (
                "Marginal feature replacement can create off-manifold combinations "
                "when predictors are correlated."
            )
        elif name.startswith("shap_summary_"):
            caption = (
                "SHAP attribution summary for "
                f"{name.removeprefix('shap_summary_').removesuffix('.svg')}."
            )
            caveat = (
                "Model-output attribution only; correlated features can share "
                "or redistribute attribution."
            )
        elif name.startswith("shap_dependence_"):
            caption = (
                "SHAP dependence diagnostic for "
                f"{name.removeprefix('shap_dependence_').removesuffix('.svg').replace('_', ' / ')}."
            )
            caveat = "Association within the fitted model; not an individual causal effect."
        else:
            caption = name
            caveat = "Descriptive diagnostic; review alongside its machine-readable source table."
        figure_caption_rows.append({
            "figure_path": relative,
            "caption": caption,
            "scope": (
                (
                    "training reference or approved validation diagnostic "
                    "as indicated by the figure"
                )
            ),
            "interpretation_limit": caveat,
        })
    figure_captions = pd.DataFrame(figure_caption_rows)
    write_table(tables / "figure_captions.csv", figure_captions)

    (output / "conceptual_challenge.md").write_text(
        "# Conceptual soundness and effective challenge\n\n"
        "All fitted-model interpretations are descriptive, not causal. "
        "Raw UCI PAY_0 is standardized to PAY_1. "
        "Higher positive delay codes are challenged as an ordinal expectation; "
        "-2 and 0 are excluded from that directional ordering because source "
        "documentation does not define them. The report uses a deterministic "
        "1,200-row stratified validation subset for permutation/PDP/ICE/direction/"
        "numeric perturbation. Baseline metrics, challenger scoring, prior/covariate "
        "sensitivity and refits use the full validation split. The actual serving "
        "request schema rejects missing required inputs; no imputation or predictive "
        "missingness claim is made. Correlated-feature and sensitive-feature "
        "association screens are descriptive; marginal PDP/ICE may be off-manifold "
        "and neither SHAP nor direction probes are causal explanations. See "
        "summary.json, provenance.json, evidence_manifest.json and the indexed "
        "tables for machine-readable evidence.\n",
        encoding="utf-8",
    )
    output_files = sorted(
        str(path.relative_to(output))
        for path in output.rglob("*")
        if path.is_file() and path.name not in {"summary.json", "provenance.json"}
        and path.suffix.lower() in {".csv", ".gz", ".svg", ".png", ".md"}
    )
    summary = {
        "schema_version": 1,
        "status": "completed_with_limitations",
        "source_revision": args.source_revision or os.environ.get("CREDITGUARD_SOURCE_REVISION"),
        "baseline_validation_metrics": baseline.to_dict(orient="records"),
        "repayment_direction_summary": direction_summary.to_dict(orient="records"),
        "statsmodels_logistic_challenger": {
            **stats["metrics"],
            "mean_absolute_probability_difference": float(difference.mean()),
            "maximum_absolute_probability_difference": float(difference.max()),
        },
        "seed_stability": stability.to_dict(orient="records"),
        "feature_ablation": ablation.to_dict(orient="records"),
        "repayment_direction_seed_stability": direction_seed_summary.to_dict(orient="records"),
        "permutation_seed_stability": permutation_seed_summary.to_dict(orient="records"),
        "grouped_permutation_seed_stability": grouped_seed_summary.to_dict(orient="records"),
        "sensitive_feature_association_screen_top": (
            proxy_associations.head(10).to_dict(orient="records")
        ),
        "correlated_feature_pairs_abs_ge_0_8": high_correlations.to_dict(orient="records"),
        "figure_captions": figure_captions.to_dict(orient="records"),
        "numeric_input_perturbation": noise.to_dict(orient="records"),
        "covariate_shift_weighted": covariate.to_dict(orient="records"),
        "prior_shift": prior.to_dict(orient="records"),
        "missingness_policy": missing.to_dict(orient="records"),
        "hyperparameter_sensitivity": hyper.to_dict(orient="records"),
        "shap": shap_status,
        "finding_ids": [row["finding_id"] for row in findings],
        "test_data_used": False,
        "development_code_imported": False,
        "fairness_or_candidate_selection_logic_run": False,
        "output_files": output_files,
        "limitations": [
            (
                "Permutation, PDP/ICE, repayment-direction and numeric perturbation use "
                "a deterministic stratified 1,200-row validation subset."
            ),
            "SHAP uses 100 validation rows per supported model.",
            (
                "Local runtime versions may differ from the serialized training environment; "
                "reproduce under the recorded environment before formal reliance."
            ),
            "Prior/covariate shift are assumptions, not observed new-population outcomes.",
            (
                "Missing input cases are rejected by serving schema; no imputation or "
                "predictions are produced."
            ),
            (
                "PDP and ICE replace one feature while holding others fixed; correlated "
                "predictors can create off-manifold combinations."
            ),
            (
                "Individual permutation and SHAP attributions can be redistributed across "
                "correlated/proxy features; grouped permutation is reported alongside "
                "individual importance."
            ),
            (
                "The sensitive-feature screen is univariate and descriptive; it is not a "
                "fairness assessment, proxy certification or causal analysis."
            ),
            (
                "Direction checks vary one repayment-status feature at a time and do not "
                "establish causal effects."
            ),
            (
                "Archive SHA256 is verified without decompressing unrelated members; only "
                "allowlisted model assets and train/validation sidecar files are opened."
            ),
            "No final-test data was opened.",
        ],
    }
    write_json(output / "summary.json", summary)
    evidence_files = sorted(
        path for path in output.rglob("*")
        if path.is_file()
        and path.name not in {"summary.json", "provenance.json", "evidence_manifest.json"}
    )
    evidence_manifest = {
        "schema_version": 1,
        "files": {
            str(path.relative_to(output)): {
                "sha256": digest(path),
                "size_bytes": path.stat().st_size,
            }
            for path in evidence_files
        },
    }
    write_json(output / "evidence_manifest.json", evidence_manifest)
    training_provenance_path = (
        args.model_dir / "reports" / "training_run_provenance.json"
        if (
            args.model_dir.is_dir()
            and (args.model_dir / "reports" / "training_run_provenance.json").is_file()
        )
        else args.model_dir / "training_run_provenance.json"
    )
    dataset_manifest_path = (
        args.model_dir / "data" / "raw" / "dataset_manifest.json"
        if (
            args.model_dir.is_dir()
            and (args.model_dir / "data" / "raw" / "dataset_manifest.json").is_file()
        )
        else args.model_dir / "dataset_manifest.json"
    )
    local_inputs = None
    if input_mode == "local":
        local_inputs = {
            "training_run_provenance_sha256": digest(training_provenance_path),
            "raw_dataset_manifest_sha256": digest(dataset_manifest_path),
            "sidecar_manifest_sha256": digest(
                args.sidecar_dir / "validation_sidecar_manifest.json"
            ),
            "sidecar_file_sha256": sidecar_provenance["files_sha256"],
            "model_artifacts": {
                name: detail["artifact_sha256"]
                for name, detail in model_provenance["models"].items()
            },
        }
    provenance = {
        "schema_version": 1,
        "input_mode": input_mode,
        "training_archive": (
            {
                "run_id": args.training_run_id,
                "artifact_id": args.training_artifact_id,
                "sha256": train_sha,
            } if input_mode == "pinned" else None
        ),
        "sidecar_archive": (
            {
                "run_id": args.data_run_id,
                "artifact_id": args.data_artifact_id,
                "sha256": data_sha,
            } if input_mode == "pinned" else None
        ),
        "local_inputs": local_inputs,
        "dataset_sha256": DATASET_SHA,
        "sidecars": sidecar_provenance,
        "models": model_provenance["models"],
        "source_revision": args.source_revision or os.environ.get("CREDITGUARD_SOURCE_REVISION"),
        "dataset_identity": {
            "raw_workbook_sha256": RAW_DATASET_SHA,
            "canonical_source_dataframe_sha256": DATASET_SHA,
        },
        "evidence_hashing": {
            "method": "SHA256 over each generated output file",
            "manifest_file": "evidence_manifest.json",
            "manifest_excludes": ["summary.json", "provenance.json", "evidence_manifest.json"],
        },
        "runtime": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "statsmodels": statsmodels.__version__,
            "xgboost": xgboost.__version__,
            "joblib": joblib.__version__,
        },
        "execution_boundary": {
            "training_only_refits": True,
            "validation_only_predictive_scoring": True,
            "test_data_opened": False,
            "test_labels_opened": False,
            "test_predictions_opened": False,
            "validation_prediction_parquet_opened": False,
            "development_imports": False,
        },
        "limitations": summary["limitations"],
        "evidence_manifest_sha256": digest(output / "evidence_manifest.json"),
        "evidence_file_count": len(evidence_manifest["files"]),
    }
    summary["evidence_manifest_sha256"] = digest(output / "evidence_manifest.json")
    summary["evidence_file_count"] = len(evidence_manifest["files"])
    summary["output_files"].append("evidence_manifest.json")
    write_json(output / "summary.json", summary)
    write_json(output / "provenance.json", provenance)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--sidecar-dir", type=Path, required=True)
    parser.add_argument("--training-archive", type=Path, default=None)
    parser.add_argument("--data-archive", type=Path, default=None)
    parser.add_argument(
        "--input-mode",
        choices=("pinned", "local"),
        default="pinned",
        help="Use checksum-pinned workflow archives or current local DVC outputs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/validation/conceptual_challenge"),
    )
    parser.add_argument("--training-run-id", type=int, default=46134589735)
    parser.add_argument("--training-artifact-id", type=int, default=15260620104)
    parser.add_argument("--data-run-id", type=int, default=46147611839)
    parser.add_argument("--data-artifact-id", type=int, default=15264840781)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--source-revision", default=None)
    args = parser.parse_args()
    if args.input_mode == "pinned" and (
        args.training_archive is None or args.data_archive is None
    ):
        parser.error("--training-archive and --data-archive are required in pinned mode.")
    if args.input_mode == "local" and (
        args.training_archive is not None or args.data_archive is not None
    ):
        parser.error("Local mode must not be combined with workflow archive arguments.")
    result = run(args)
    print(json.dumps({"status": result["status"], "output_files": len(result["output_files"])}))


if __name__ == "__main__":
    main()
