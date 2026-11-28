"""Run the independent CreditGuard conceptual-soundness challenge.

Only verified train/validation sidecars are read. No test files, validation
prediction Parquets, test rows, labels, predictions or outcomes are opened.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import zipfile
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
import statsmodels
import xgboost
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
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


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_table(path: Path, frame: pd.DataFrame) -> None:
    frame.to_csv(path, index=False, float_format="%.12g", lineterminator="\n")


def verify_archive(path: Path, expected: str, label: str) -> str:
    observed = digest(path)
    if observed != expected:
        raise RuntimeError(f"{label} archive SHA256 mismatch: {observed}")
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise RuntimeError(f"{label} archive failed CRC validation.")
    return observed


def load_sidecars(directory: Path) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray, dict]:
    manifest_path = directory / "validation_sidecar_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    boundary = manifest.get("security_boundary", {})
    if (
        boundary.get("test_data_exported") is not False
        or boundary.get("test_rows_written") is not False
        or boundary.get("exported_splits") != ["train", "validation"]
    ):
        raise RuntimeError("Sidecar manifest does not attest train/validation-only export.")
    expected_files = {
        f"{split}_{kind}.csv"
        for split in ("train", "validation")
        for kind in ("features", "labels", "sensitive_attributes", "duplicate_groups")
    }
    if set(manifest.get("files", {})) != expected_files:
        raise RuntimeError("Unexpected sidecar file allowlist.")
    actual_files = {item.name for item in directory.iterdir() if item.is_file()}
    if actual_files != expected_files | {manifest_path.name}:
        raise RuntimeError(f"Unexpected sidecar directory contents: {actual_files - expected_files}")

    def read(split: str) -> tuple[pd.DataFrame, np.ndarray, pd.Series]:
        features = pd.read_csv(directory / f"{split}_features.csv")
        labels = pd.read_csv(directory / f"{split}_labels.csv")
        groups = pd.read_csv(directory / f"{split}_duplicate_groups.csv")
        sensitive = pd.read_csv(
            directory / f"{split}_sensitive_attributes.csv",
            usecols=["row_key", "MARRIAGE"],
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
            raise RuntimeError(f"{split} feature columns differ from the canonical 21-feature order.")
        keys = features["row_key"].tolist()
        for name, frame in frames.items():
            if set(frame["row_key"]) != set(keys):
                raise RuntimeError(f"{split} {name} row keys do not align.")
            frame.set_index("row_key", inplace=True)
        X = features.loc[keys, FEATURES].copy()
        y = labels.loc[keys, "target"].to_numpy(dtype=int)
        group_ids = groups.loc[keys, "duplicate_group_id"].astype(str)
        if X.isna().any().any() or not np.isfinite(X.to_numpy(dtype=float)).all():
            raise RuntimeError(f"{split} features must be complete and finite.")
        if set(np.unique(y)) != {0, 1} or group_ids.isna().any():
            raise RuntimeError(f"{split} labels/groups are invalid.")
        return X, y, group_ids

    X_train, y_train, group_train = read("train")
    X_validation, y_validation, group_validation = read("validation")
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
    }


def load_models(directory: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    expected = {
        "training_run_provenance.json", "dataset_manifest.json",
        *[f"{name}.{suffix}" for name in MODELS for suffix in ("joblib", "manifest.json")],
    }
    actual = {path.name for path in directory.iterdir() if path.is_file()}
    if actual != expected:
        raise RuntimeError(f"Model directory differs from six-file model allowlist: {actual ^ expected}")
    provenance = json.loads((directory / "training_run_provenance.json").read_text())
    manifest = json.loads((directory / "dataset_manifest.json").read_text())
    if manifest.get("dataset_sha256") != DATASET_SHA:
        raise RuntimeError("Dataset manifest checksum differs from the controlled source.")
    models = {}
    model_manifests = {}
    for name in MODELS:
        model_path = directory / f"{name}.joblib"
        detail_path = directory / f"{name}.manifest.json"
        detail = json.loads(detail_path.read_text())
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


def make_refit_factory(name: str, fitted: Pipeline, *, retained: list[str] | None = None, overrides: dict | None = None):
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


def stratified_subset(X: pd.DataFrame, y: np.ndarray, rows: int, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    from sklearn.model_selection import StratifiedShuffleSplit

    if rows >= len(X):
        return X.copy(), y.copy()
    splitter = StratifiedShuffleSplit(n_splits=1, train_size=rows, random_state=seed)
    positions, _ = next(splitter.split(X, y))
    return X.iloc[positions].copy(), y[positions].copy()


def run(args: argparse.Namespace) -> dict:
    train_sha = verify_archive(args.training_archive, TRAIN_ARCHIVE_SHA, "training")
    data_sha = verify_archive(args.data_archive, DATA_ARCHIVE_SHA, "sidecar")
    X_train, y_train, X_val, y_val, sidecar_provenance = load_sidecars(args.sidecar_dir)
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
        "LIMIT_BAL": ("Credit limit, NT dollars", "April–September 2005 profile", "Continuous amount", "No operational as-of cutoff is available."),
        "EDUCATION": ("Education category", "Profile attribute; collection time unavailable", "Categorical code 1–4 in sidecars", "Raw workbook also had undocumented 0/5/6 codes; sidecar transformation lineage is incomplete."),
        "AGE": ("Age in years", "Profile attribute; collection time unavailable", "Integer years", "No monotonic age assumption is imposed."),
        "PAY_1": ("Latest repayment status; raw name PAY_0", "September 2005", "Ordinal repayment code", "UCI describes -1 and delay codes 1–9; -2/0 are undefined."),
        **{f"PAY_{i}": ("Repayment status", month, "Ordinal repayment code", "UCI describes -1 and delay codes 1–9; -2/0 are undefined.") for i, month in zip(range(2, 7), ["August 2005", "July 2005", "June 2005", "May 2005", "April 2005"])},
        **{f"BILL_AMT{i}": ("Statement amount, NT dollars", month, "Monthly amount", "Negative values retained; prediction-time availability is unverified.") for i, month in zip(range(1, 7), ["September 2005", "August 2005", "July 2005", "June 2005", "May 2005", "April 2005"])},
        **{f"PAY_AMT{i}": ("Previous payment amount, NT dollars", month, "Monthly amount", "Payment timing is source-month based; operational cutoff is unavailable.") for i, month in zip(range(1, 7), ["September 2005", "August 2005", "July 2005", "June 2005", "May 2005", "April 2005"])},
    }
    feature_review = pd.DataFrame([
        {
            "feature": feature,
            "definition": feature_metadata[feature][0],
            "source_period": feature_metadata[feature][1],
            "measurement": feature_metadata[feature][2],
            "prediction_time_availability": "not independently verifiable; no decision timestamp/as-of cutoff",
            "model_treatment": feature_metadata[feature][3],
            "causal_interpretation": "not established; associations and fitted-model responses only",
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
    for feature, raw_counts in {
        "EDUCATION": {"0": 14, "5": 280, "6": 51},
        "MARRIAGE": {"0": 54},
    }.items():
        for code, count in raw_counts.items():
            code_rows.append({
                "split": "raw_workbook_audit",
                "feature": feature,
                "code": code,
                "count": count,
                "provenance": "previously checksum-verified raw-workbook audit; not fitted sidecar rows",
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
    shap_status = {}
    for name, model in models.items():
        individual = permutation_importance_table(
            model, X_diag, y_diag, n_repeats=10, random_seed=args.seed
        )
        individual.insert(0, "model", name)
        permutation_frames.append(individual)
        grouped = grouped_permutation_importance(
            model, X_diag, y_diag, GROUPS, n_repeats=10, random_seed=args.seed
        )
        grouped.insert(0, "model", name)
        grouped_frames.append(grouped)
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
                    axis.plot(curve["feature_value"], curve["predicted_probability"], alpha=0.10, linewidth=0.55)
            axis.plot(pdp_feature["feature_value"], pdp_feature["mean_predicted_probability"], linewidth=2.2)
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
            fig.savefig(figures / f"pdp_ice_{name}_{feature}.svg", format="svg", metadata={"Date": None})
            plt.close(fig)
        direction = repayment_delay_monotonicity(model, X_diag)
        direction.insert(0, "model", name)
        direction_frames.append(direction)
        try:
            fitted_preprocessor = model.named_steps["preprocessor"]
            transformed = fitted_preprocessor.transform(X_diag.iloc[:100])
            shap_result = shap_attribution_tables(
                model.named_steps["model"],
                transformed,
                feature_names=[str(name).split("__", 1)[-1] for name in fitted_preprocessor.get_feature_names_out()],
                model_name=name,
                output_dir=figures / "shap",
                max_rows=100,
                random_seed=args.seed,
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
                "alternative": "Use 10-repeat individual/grouped permutation and PDP/ICE; no SHAP claim.",
            }
    individual_all = pd.concat(permutation_frames, ignore_index=True)
    grouped_all = pd.concat(grouped_frames, ignore_index=True)
    pdp_all = pd.concat(pdp_frames, ignore_index=True)
    ice_all = pd.concat(ice_frames, ignore_index=True)
    direction_all = pd.concat(direction_frames, ignore_index=True)
    write_table(tables / "individual_permutation_importance.csv", individual_all)
    write_table(tables / "grouped_permutation_importance.csv", grouped_all)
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
        name: (lambda seed, n=name, m=model: make_refit_factory(n, m, overrides={"random_state": seed}))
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
    write_table(tables / "feature_ablation_summary.csv", ablation)

    noise_rows = []
    monetary = [column for column in FEATURES if column == "LIMIT_BAL" or column.startswith("BILL_AMT") or column.startswith("PAY_AMT")]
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
        "limit_bal_upper_quartile_weight_2x": np.where(X_val["LIMIT_BAL"] >= train_limit_q75, 2.0, 1.0),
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
        X_val, PredictionRequest, missing_rates=(0.05, 0.10), sample_rows=1000, random_seed=args.seed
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
        "finding": "The model card does not define intended operational purpose, target population or decision context; the educational-only restriction is explicit.",
        "evidence_reference": "docs/model_card.md",
        "recommendation": "Obtain an approved intended-use statement before formal reliance.",
        "status": "Open",
    })
    findings.append({
        "finding_id": "CS-02", "area": "prediction_time_availability", "severity": "Medium",
        "finding": "The 2005 monthly records have no operational scoring timestamp/as-of cutoff, so feature availability and look-ahead exclusion cannot be independently verified.",
        "evidence_reference": "data/data_dictionary.md; tables/feature_review.csv",
        "recommendation": "Document the scoring timestamp and prove input availability at that time.",
        "status": "Open",
    })
    findings.append({
        "finding_id": "CS-03", "area": "undocumented_codes", "severity": "Medium",
        "finding": "UCI does not define PAY -2/0 codes; both occur in train/validation. Raw EDUCATION 0/5/6 and MARRIAGE 0 codes are undocumented, and raw-to-sidecar transformation lineage is not evidenced.",
        "evidence_reference": "data/data_dictionary.md; tables/feature_code_frequencies.csv",
        "recommendation": "Obtain source mapping/transform provenance; do not infer code meaning from observed risk.",
        "status": "Open",
    })
    for row in direction_summary.itertuples(index=False):
        if row.directional_violations:
            findings.append({
                "finding_id": f"CS-04-{row.model}",
                "area": "repayment_direction",
                "severity": "Medium" if row.model == "xgboost" else "Low",
                "finding": f"{row.model} has {int(row.directional_violations)} of {int(row.tested_comparisons)} adjacent positive-code comparisons where increasing delay reduced mean predicted risk on the stratified validation diagnostic subset.",
                "evidence_reference": "tables/repayment_delay_monotonicity.csv",
                "recommendation": "Review the affected one-feature response patterns; do not impose monotonic constraints without owner approval.",
                "status": "Open",
            })
    high_vif = stats["vif"].loc[stats["vif"]["vif"] > 10]
    if not high_vif.empty:
        findings.append({
            "finding_id": "CS-05", "area": "independent_logistic_multicollinearity", "severity": "Medium",
            "finding": f"{len(high_vif)} independent Logit terms have VIF > 10; largest VIF is {high_vif.iloc[0]['vif']:.2f}.",
            "evidence_reference": "tables/statsmodels_vif.csv",
            "recommendation": "Interpret individual bill coefficients cautiously; assess correlated monthly blocks jointly.",
            "status": "Open",
        })
    # Controlled training provenance and grouped-CV generalization gap are explicit challenges.
    training_integration = model_provenance["training"].get("integration", {})
    if training_integration.get("integration_was_local_only") is True or training_integration.get("pull_request_merged") is False:
        findings.append({
            "finding_id": "CS-06",
            "area": "training_source_provenance",
            "severity": "Medium",
            "finding": "Controlled training provenance records a local-only/unmerged source revision at artifact creation; artifact hashes are verified, but training source is not tied to a reviewed merged release revision.",
            "evidence_reference": "provenance.json#/training/integration",
            "recommendation": "Reproduce training from the reviewed integrated source revision and bind fresh artifacts to that commit before formal reliance.",
            "status": "Open",
        })
    rf_record = model_provenance["training"].get("models", [])
    rf_record = next((item for item in rf_record if item.get("model_name") == "random_forest"), {})
    cv_metrics = rf_record.get("cross_validation_metrics", {})
    train_auc = cv_metrics.get("cv_train_roc_auc_mean")
    valid_auc = cv_metrics.get("cv_roc_auc_mean")
    if train_auc is not None and valid_auc is not None and float(train_auc) - float(valid_auc) > 0.10:
        findings.append({
            "finding_id": "CS-07",
            "area": "random_forest_generalization_gap",
            "severity": "Medium",
            "finding": f"Random Forest training-fold ROC-AUC {float(train_auc):.4f} exceeds validation-fold ROC-AUC {float(valid_auc):.4f} by {float(train_auc)-float(valid_auc):.4f}.",
            "evidence_reference": "training_run_provenance.json#/models/random_forest/cross_validation_metrics",
            "recommendation": "Review model complexity and grouped-CV gap in the next development cycle; do not select a candidate using final-test data.",
            "status": "Open",
        })
    write_table(tables / "findings_register.csv", pd.DataFrame(findings))

    # Concise SVG summary figure; detailed PDP/ICE/SHAP SVGs are produced by the helpers.
    fig, axis = plt.subplots(figsize=(8, 4))
    axis.bar(baseline["model"], baseline["roc_auc"])
    axis.set_ylim(0.5, 1.0)
    axis.set_ylabel("Validation ROC-AUC")
    axis.set_title("Frozen candidate baseline — validation only")
    fig.tight_layout()
    fig.savefig(figures / "baseline_validation_auc.svg", format="svg", metadata={"Date": None})
    plt.close(fig)

    output_files = sorted(
        str(path.relative_to(output))
        for path in output.rglob("*")
        if path.is_file() and path.name not in {"summary.json", "provenance.json"}
        and path.suffix.lower() in {".csv", ".gz", ".svg", ".md"}
    )
    summary = {
        "schema_version": 1,
        "status": "completed_with_limitations",
        "baseline_validation_metrics": baseline.to_dict(orient="records"),
        "repayment_direction_summary": direction_summary.to_dict(orient="records"),
        "statsmodels_logistic_challenger": {
            **stats["metrics"],
            "mean_absolute_probability_difference": float(difference.mean()),
            "maximum_absolute_probability_difference": float(difference.max()),
        },
        "seed_stability": stability.to_dict(orient="records"),
        "feature_ablation": ablation.to_dict(orient="records"),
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
            "Permutation, PDP/ICE, repayment-direction and numeric perturbation use a deterministic stratified 1,200-row validation subset.",
            "SHAP uses 100 validation rows per tree model.",
            "Local runtime versions may differ from the serialized training environment; reproduce under the recorded environment before formal reliance.",
            "Prior/covariate shift are assumptions, not observed new-population outcomes.",
            "Missing input cases are rejected by serving schema; no imputation or predictions are produced.",
            "No final-test data was opened.",
        ],
    }
    write_json(output / "summary.json", summary)
    provenance = {
        "schema_version": 1,
        "training_archive": {"run_id": args.training_run_id, "artifact_id": args.training_artifact_id, "sha256": train_sha},
        "sidecar_archive": {"run_id": args.data_run_id, "artifact_id": args.data_artifact_id, "sha256": data_sha},
        "dataset_sha256": DATASET_SHA,
        "sidecars": sidecar_provenance,
        "models": model_provenance["models"],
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
    }
    write_json(output / "provenance.json", provenance)
    (output / "conceptual_challenge.md").write_text(
        "# Conceptual soundness and effective challenge\n\n"
        "All fitted-model interpretations are descriptive, not causal. Raw UCI PAY_0 is standardized to PAY_1. "
        "Higher positive delay codes are challenged as an ordinal expectation; -2 and 0 are excluded from that "
        "directional ordering because source documentation does not define them. The report uses a deterministic "
        "1,200-row stratified validation subset for permutation/PDP/ICE/direction/numeric perturbation. Baseline "
        "metrics, challenger scoring, prior/covariate sensitivity and refits use the full validation split. "
        "The actual serving request schema rejects missing required inputs; no imputation or predictive missingness "
        "claim is made. See summary.json, provenance.json and the indexed tables for machine-readable evidence.\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--sidecar-dir", type=Path, required=True)
    parser.add_argument("--training-archive", type=Path, required=True)
    parser.add_argument("--data-archive", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/validation/conceptual_challenge"))
    parser.add_argument("--training-run-id", type=int, default=46134589735)
    parser.add_argument("--training-artifact-id", type=int, default=15260620104)
    parser.add_argument("--data-run-id", type=int, default=46147611839)
    parser.add_argument("--data-artifact-id", type=int, default=15264840781)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = run(args)
    print(json.dumps({"status": result["status"], "output_files": len(result["output_files"])}))


if __name__ == "__main__":
    main()
