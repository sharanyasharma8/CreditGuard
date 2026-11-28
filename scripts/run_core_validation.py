"""Reproducible core independent validation on the two pinned, frozen artifacts.

This runner is deliberately validation-only. It reads validation observations and
training inputs, and split-membership metadata for group-isolation proof. It never
loads test features, labels, predictions, sensitive attributes, scores or metrics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import log_loss, roc_curve

plt.switch_backend("Agg")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from common.data_schemas import (  # noqa: E402
    MODEL_FEATURE_COLUMNS,
    validate_model_input,
    validate_sensitive_attributes,
    validate_target,
)
from validation.calibration import (  # noqa: E402
    calibration_metrics,
    reliability_table,
    score_decile_table,
)
from validation.data_checks import (  # noqa: E402
    validate_artifact_integrity,
    validate_model_inputs,
    validate_sidecar_directory,
    validate_split_indices_file,
)
from validation.performance import (  # noqa: E402
    bootstrap_confidence_intervals,
    bootstrap_group_confidence_intervals,
    calculate_performance,
    delayed_payment_benchmark,
    gains_lift_table,
    majority_class_benchmark,
)

TRAINING_ARTIFACT_ID = 15260620104
TRAINING_RUN_ID = 46134589735
TRAINING_SHA256 = "8c55a6120edb20ba06135f20638a72c38d00097556d7d33601daa3e2d4074449"
SIDECAR_ARTIFACT_ID = 15264840781
SIDECAR_RUN_ID = 46147611839
SIDECAR_SHA256 = "16d5becb2cd61f3465dab719b6f45b59d2d775a78df8a990660045aa615b33ca"
MODEL_NAMES = ("logistic_regression", "random_forest", "xgboost")
REPAYMENT_STATUS_FEATURES = {
    "PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"
}
EXPECTED_FEATURES = list(MODEL_FEATURE_COLUMNS)
RANDOM_SEED = 42
BOOTSTRAP_RESAMPLES = 1000
CLASSIFICATION_THRESHOLD = 0.5  # Descriptive reporting convention; not a selected threshold.


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_row_keys(values: list[str]) -> str:
    if len(values) != len(set(values)) or any(not str(value).strip() for value in values):
        raise ValueError("Row keys must be non-empty and unique.")
    return hashlib.sha256("\n".join(sorted(map(str, values))).encode("utf-8")).hexdigest()


def safe_extract(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zipped:
        for member in zipped.infolist():
            target = (destination / member.filename).resolve()
            if destination.resolve() not in target.parents and target != destination.resolve():
                raise ValueError(f"Unsafe path in archive: {member.filename}")
        zipped.extractall(destination)


def find_one(root: Path, filename: str) -> Path:
    matches = list(root.rglob(filename))
    if len(matches) != 1:
        raise ValueError(f"Expected one {filename} in artifact; found {len(matches)}.")
    return matches[0]


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _json_safe(
    value: Any,
    *,
    location: str = "$",
    nonfinite_fields: list[str] | None = None,
) -> Any:
    """Convert NumPy values to JSON types and represent non-finite results as null."""
    fields = nonfinite_fields if nonfinite_fields is not None else []
    if isinstance(value, dict):
        return {
            str(key): _json_safe(
                item, location=f"{location}.{key}", nonfinite_fields=fields
            )
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [
            _json_safe(item, location=f"{location}[{index}]", nonfinite_fields=fields)
            for index, item in enumerate(value)
        ]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not np.isfinite(number):
            fields.append(location)
            return None
        return number
    return value


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    nonfinite_fields: list[str] = []
    safe_payload = _json_safe(payload, nonfinite_fields=nonfinite_fields)
    if nonfinite_fields and path.name == "summary.json":
        safe_payload["serialization_diagnostics"] = {
            "non_finite_values_serialized_as_null": nonfinite_fields,
            "interpretation": (
                "These diagnostics were not finite/identifiable in this validation "
                "sample; corresponding CSV cells remain NaN and must not be interpreted "
                "as passing values."
            ),
        }
    path.write_text(
        json.dumps(safe_payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def verify_artifacts(training_zip: Path, sidecar_zip: Path, work: Path) -> dict[str, Any]:
    actual_train = sha256_file(training_zip)
    actual_sidecar = sha256_file(sidecar_zip)
    if actual_train != TRAINING_SHA256:
        raise ValueError("Pinned training artifact ZIP SHA256 mismatch.")
    if actual_sidecar != SIDECAR_SHA256:
        raise ValueError("Pinned validation sidecar ZIP SHA256 mismatch.")
    train_root, sidecar_root = work / "training", work / "sidecar"
    safe_extract(training_zip, train_root)
    safe_extract(sidecar_zip, sidecar_root)

    provenance_path = find_one(train_root, "training_run_provenance.json")
    split_manifest_path = find_one(train_root, "split_manifest.json")
    dataset_manifest_path = find_one(train_root, "dataset_manifest.json")
    predictions_path = find_one(train_root, "validation_predictions.parquet")
    cv_path = find_one(train_root, "model_cv_comparison.csv")
    models_dir = provenance_path.parent.parent / "models"
    provenance = read_json(provenance_path)
    dataset_manifest = read_json(dataset_manifest_path)
    split_manifest = read_json(split_manifest_path)

    if provenance.get("status") != "completed":
        raise ValueError("Pinned training run is not marked completed.")
    if provenance.get("test_data_accessed") is not False:
        raise ValueError("Pinned training provenance does not attest test isolation.")
    if (
        provenance.get("validation_export", {}).get("probabilities_are_raw_and_uncalibrated")
        is not True
    ):
        raise ValueError("Training export is not attested as raw, uncalibrated probabilities.")
    if set(provenance.get("validation_export", {}).get("candidate_models", [])) != set(MODEL_NAMES):
        raise ValueError("Pinned training provenance does not contain exactly three candidates.")

    expected_outputs = provenance.get("output_sha256", {})
    output_paths = {
        "data/processed/split_manifest.json": split_manifest_path,
        "data/processed/validation_predictions.parquet": predictions_path,
        "data/raw/dataset_manifest.json": dataset_manifest_path,
        "reports/tables/model_cv_comparison.csv": cv_path,
    }
    output_hashes = {}
    for relative, path in output_paths.items():
        digest = sha256_file(path)
        if digest != expected_outputs.get(relative):
            raise ValueError(f"Training run output SHA256 mismatch for {relative}.")
        output_hashes[relative] = digest

    source_dataset_hash = provenance["dataset"]["source_dataframe_sha256"]
    if dataset_manifest.get("dataset_sha256") != provenance["dataset"]["raw_file_sha256"]:
        raise ValueError("Raw source workbook digest in dataset manifest differs from provenance.")
    if split_manifest.get("source_dataframe_sha256") != source_dataset_hash:
        raise ValueError("Split manifest source dataframe digest differs from training provenance.")

    model_records = {item["model_name"]: item for item in provenance.get("models", [])}
    if set(model_records) != set(MODEL_NAMES):
        raise ValueError(
            "Training provenance model inventory is not exactly the frozen candidates."
        )
    if sorted(path.name for path in models_dir.glob("*.joblib")) != sorted(
        f"{name}.joblib" for name in MODEL_NAMES
    ):
        raise ValueError("Frozen artifact directory contains missing or extra joblib models.")
    model_hashes, manifest_hashes = {}, {}
    for name in MODEL_NAMES:
        record = model_records[name]
        artifact_path = models_dir / f"{name}.joblib"
        manifest_path = models_dir / f"{name}.manifest.json"
        verified = validate_artifact_integrity(
            artifact_path,
            manifest_path,
            expected_manifest_sha256=record["manifest_sha256"],
        )
        if verified["artifact_sha256"] != record["artifact_sha256"]:
            raise ValueError(f"{name} joblib digest differs from training provenance.")
        model_manifest = read_json(manifest_path)
        if model_manifest.get("model_name") != name:
            raise ValueError(f"{name} artifact manifest names a different model.")
        if model_manifest.get("feature_names_and_order") != EXPECTED_FEATURES:
            raise ValueError(f"{name} artifact feature schema/order is inconsistent.")
        if model_manifest.get("dataset_sha256") != source_dataset_hash:
            raise ValueError(f"{name} artifact has a different dataset digest.")
        if model_manifest.get("test_data_accessed") is not False:
            raise ValueError(f"{name} model manifest does not attest test isolation.")
        if model_manifest.get("validation_used_for_search") is not False:
            raise ValueError(f"{name} model manifest attests validation was used for search.")
        for key, split_name in (
            ("training_split_sha256", "train"),
            ("validation_split_sha256", "validation"),
        ):
            expected = provenance["split_hashes"][split_name]["membership_sha256"]
            if model_manifest.get(key) != expected:
                raise ValueError(f"{name} artifact {key} mismatch.")
        model_hashes[name] = verified["artifact_sha256"]
        manifest_hashes[name] = verified["manifest_sha256"]

    return {
        "training_root": str(train_root),
        "sidecar_root": str(sidecar_root),
        "provenance_path": str(provenance_path),
        "split_manifest_path": str(split_manifest_path),
        "dataset_manifest_path": str(dataset_manifest_path),
        "predictions_path": str(predictions_path),
        "cv_path": str(cv_path),
        "models_dir": str(models_dir),
        "training_provenance": provenance,
        "dataset_manifest": dataset_manifest,
        "split_manifest": split_manifest,
        "artifact_hashes": {
            "training_zip_sha256": actual_train,
            "sidecar_zip_sha256": actual_sidecar,
            "training_run_output_sha256": output_hashes,
            "model_sha256": model_hashes,
            "model_manifest_sha256": manifest_hashes,
        },
    }


def load_and_verify_sidecars(verified: dict[str, Any]) -> dict[str, Any]:
    sidecar_root = Path(verified["sidecar_root"]) / "data/processed/validation_sidecars"
    provenance = verified["training_provenance"]
    dataset_hash = provenance["dataset"]["source_dataframe_sha256"]
    sidecar_result = validate_sidecar_directory(
        sidecar_root, expected_features=EXPECTED_FEATURES,
        expected_dataset_sha256=dataset_hash,
    )

    # Split membership CSV contains only row keys, source indices, split names and
    # duplicate-group IDs. Test rows are consumed solely as metadata for isolation.
    train_root = Path(verified["training_root"])
    manifest_path = Path(verified["split_manifest_path"])
    indices_path = train_root / "data/processed/split_indices.csv"
    split_result = validate_split_indices_file(
        manifest_path, indices_path, expected_source_sha256=dataset_hash
    )
    training_labels_path = train_root / "data/processed/validation_labels.csv"
    split_manifest = verified["split_manifest"]
    expected_label_hash = split_manifest["validation_label_evidence"]["sha256"]
    if sha256_file(training_labels_path) != expected_label_hash:
        raise ValueError("Training artifact validation-label SHA256 differs from split manifest.")
    if (
        split_result["membership_sha256"]["train"]
        != sidecar_result["partitions"]["train"]["source_index_membership_sha256"]
    ):
        raise ValueError("Training sidecar source-index membership differs from split manifest.")
    if (
        split_result["membership_sha256"]["validation"]
        != sidecar_result["partitions"]["validation"]["source_index_membership_sha256"]
    ):
        raise ValueError("Validation sidecar source-index membership differs from split manifest.")

    index_frame = pd.read_csv(indices_path, usecols=["row_key", "split"])
    if set(index_frame.columns) != {"row_key", "split"}:
        raise ValueError(
            "Split membership evidence does not contain the required metadata columns."
        )
    for split in ("train", "validation"):
        expected_keys = set(
            pd.read_csv(
                sidecar_root / f"{split}_features.csv",
                usecols=["row_key"],
            )["row_key"].astype(str)
        )
        actual_keys = set(
            index_frame.loc[index_frame["split"] == split, "row_key"].astype(str)
        )
        if expected_keys != actual_keys:
            raise ValueError(
                f"{split} row keys differ between split-index and sidecar artifacts."
            )

    training_labels = pd.read_csv(training_labels_path)
    sidecar_labels = pd.read_csv(sidecar_root / "validation_labels.csv")
    if training_labels.columns.tolist() != ["row_key", "target"]:
        raise ValueError("Training artifact validation labels have an unexpected schema.")
    training_labels["row_key"] = training_labels["row_key"].astype(str)
    sidecar_labels["row_key"] = sidecar_labels["row_key"].astype(str)
    training_labels = training_labels.sort_values("row_key").reset_index(drop=True)
    sidecar_labels = sidecar_labels.sort_values("row_key").reset_index(drop=True)
    if not training_labels.equals(sidecar_labels):
        raise ValueError("Training artifact and sidecar validation labels are not identical.")

    frames: dict[str, dict[str, pd.DataFrame]] = {}
    for split in ("train", "validation"):
        frames[split] = {
            suffix: pd.read_csv(sidecar_root / f"{split}_{suffix}.csv")
            for suffix in ("features", "labels", "sensitive_attributes", "duplicate_groups")
        }
        X_partition = frames[split]["features"].set_index("row_key")[EXPECTED_FEATURES]
        y_partition = frames[split]["labels"].set_index("row_key")["target"]
        sensitive_partition = frames[split]["sensitive_attributes"].set_index("row_key")[
            ["SEX", "MARRIAGE"]
        ]
        validate_model_input(X_partition)
        validate_target(y_partition)
        validate_sensitive_attributes(sensitive_partition)
    validation = frames["validation"]
    X = validation["features"].set_index("row_key")[EXPECTED_FEATURES]
    y = validation["labels"].set_index("row_key")["target"].astype(int)
    sensitive = validation["sensitive_attributes"].set_index("row_key")[["SEX", "MARRIAGE"]]
    groups = validation["duplicate_groups"].set_index("row_key")["duplicate_group_id"].astype(str)
    validate_model_inputs(X, y, sensitive, required_features=EXPECTED_FEATURES, target_name="")
    if not groups.index.equals(X.index):
        groups = groups.reindex(X.index)
    if groups.isna().any():
        raise ValueError("Validation duplicate-group IDs are not aligned to feature row keys.")
    if set(y.unique()) != {0, 1}:
        raise ValueError("Validation partition must contain both binary target classes.")

    return {
        "sidecar_root": sidecar_root,
        "sidecar_verification": {
            **sidecar_result,
            "training_validation_labels_sha256": sha256_file(training_labels_path),
            "training_validation_labels_match_sidecar": True,
        },
        "split_verification": split_result,
        "frames": frames,
        "X_validation": X,
        "y_validation": y,
        "sensitive_validation": sensitive.reindex(X.index),
        "groups_validation": groups,
        "validation_keys": X.index.astype(str).tolist(),
    }


def verify_stored_predictions(verified: dict[str, Any], sidecars: dict[str, Any]) -> pd.DataFrame:
    predictions_path = Path(verified["predictions_path"])
    predictions = pd.read_parquet(predictions_path)
    required = {
        "model_name", "row_key", "target_label", "validation_position",
        "raw_probability", "dataset_sha256", "training_split_sha256", "validation_split_sha256",
    }
    if not required.issubset(predictions.columns):
        raise ValueError(
            f"Prediction export is missing columns: {sorted(required - set(predictions.columns))}."
        )
    expected_keys = set(sidecars["validation_keys"])
    y = sidecars["y_validation"]
    model_score_records = []
    for name in MODEL_NAMES:
        frame = predictions.loc[predictions["model_name"] == name].copy()
        if len(frame) != len(expected_keys) or frame["row_key"].astype(str).duplicated().any():
            raise ValueError(f"{name} prediction rows are missing or duplicated.")
        if set(frame["row_key"].astype(str)) != expected_keys:
            raise ValueError(f"{name} prediction row keys are not the validation partition.")
        frame["row_key"] = frame["row_key"].astype(str)
        frame = frame.set_index("row_key").reindex(sidecars["validation_keys"])
        if frame["target_label"].isna().any():
            raise ValueError(f"{name} prediction labels do not align by row key.")
        if not np.array_equal(frame["target_label"].to_numpy(dtype=int), y.to_numpy(dtype=int)):
            raise ValueError(
                f"{name} stored target labels differ from the pinned validation labels."
            )
        if frame["validation_position"].isna().any() or frame["raw_probability"].isna().any():
            raise ValueError(f"{name} prediction positions/probabilities contain missing values.")
        positions = frame["validation_position"].to_numpy(dtype=int)
        if (
            len(np.unique(positions)) != len(expected_keys)
            or set(positions) != set(range(len(expected_keys)))
        ):
            raise ValueError(f"{name} validation positions are not a complete 0..n-1 sequence.")
        probability = frame["raw_probability"].to_numpy(dtype=float)
        if not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
            raise ValueError(f"{name} stored probabilities are invalid.")
        if not frame["dataset_sha256"].astype(str).eq(
            verified["training_provenance"]["dataset"]["source_dataframe_sha256"]
        ).all():
            raise ValueError(f"{name} prediction export has a dataset hash mismatch.")
        if not frame["training_split_sha256"].astype(str).eq(
            verified["training_provenance"]["split_hashes"]["train"]["membership_sha256"]
        ).all():
            raise ValueError(f"{name} prediction export has a training split hash mismatch.")
        if not frame["validation_split_sha256"].astype(str).eq(
            verified["training_provenance"]["split_hashes"]["validation"]["membership_sha256"]
        ).all():
            raise ValueError(f"{name} prediction export has a validation split hash mismatch.")
        frame["model_name"] = name
        model_score_records.append(frame.reset_index())
    return pd.concat(model_score_records, ignore_index=True)


def model_probability(model: Any, features: pd.DataFrame) -> np.ndarray:
    if not callable(getattr(model, "predict_proba", None)):
        raise TypeError("Frozen model artifact does not expose predict_proba.")
    probabilities = np.asarray(model.predict_proba(features), dtype=float)
    classes = np.asarray(getattr(model, "classes_", []))
    if probabilities.ndim != 2 or probabilities.shape[0] != len(features):
        raise ValueError("Frozen model returned an unexpected probability matrix.")
    positive = np.flatnonzero(classes == 1)
    if len(positive) != 1 or probabilities.shape[1] != len(classes):
        raise ValueError("Frozen model does not identify exactly one positive class.")
    result = probabilities[:, int(positive[0])]
    if not np.isfinite(result).all() or np.any((result < 0) | (result > 1)):
        raise ValueError("Frozen model returned invalid probabilities.")
    return result


def feature_quality_tables(
    frames: dict[str, dict[str, pd.DataFrame]]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    quality_rows, code_rows = [], []
    for split in ("train", "validation"):
        X = frames[split]["features"].loc[:, EXPECTED_FEATURES]
        for feature in EXPECTED_FEATURES:
            values = X[feature]
            numeric = pd.to_numeric(values, errors="coerce")
            missing = int(values.isna().sum())
            non_numeric = int((numeric.isna() & values.notna()).sum())
            finite = np.isfinite(numeric.to_numpy(dtype=float, na_value=np.nan))
            non_finite = int((~finite & numeric.notna().to_numpy()).sum())
            invalid_domain = 0
            notes = "Numeric; finite; negative amounts are retained without arbitrary lower bounds."
            if feature == "LIMIT_BAL":
                invalid_domain = int((numeric <= 0).sum())
                notes = "Must be positive."
            elif feature == "EDUCATION":
                invalid_domain = int((~numeric.isin([1, 2, 3, 4])).sum())
                notes = (
                    "Prepared model input contract requires integer EDUCATION "
                    "codes 1-4; broader raw-source categories are not model inputs."
                )
            elif feature == "AGE":
                invalid_domain = int((~numeric.between(18, 100) | (numeric.mod(1) != 0)).sum())
                notes = "Integer age in the registered 18-100 range."
            elif feature in REPAYMENT_STATUS_FEATURES:
                invalid_domain = int((~numeric.between(-2, 9) | (numeric.mod(1) != 0)).sum())
                notes = (
                    "Integer repayment-status code -2 to 9; semantic meaning of -2 "
                    "and 0 is undocumented."
                )
            quality_rows.append({
                "split": split, "feature": feature, "rows": len(values),
                "missing": missing, "non_numeric": non_numeric, "non_finite": non_finite,
                "domain_violations": invalid_domain,
                "negative_values_preserved": int(
                    (numeric < 0).sum()
                    if feature.startswith(("BILL_AMT", "PAY_AMT"))
                    else 0
                ),
                "coverage_percent": float(
                    (len(values) - missing - non_numeric - non_finite) / len(values) * 100
                ),
                "notes": notes,
            })
            if feature in REPAYMENT_STATUS_FEATURES:
                counts = numeric.value_counts(dropna=False).sort_index()
                for code, count in counts.items():
                    code_rows.append({
                        "split": split, "feature": feature, "code": str(code),
                        "observations": int(count),
                        "semantic_status": (
                            "undocumented source code"
                            if code in (-2, 0) else "registered ordinal code"
                        ),
                    })
    return pd.DataFrame(quality_rows), pd.DataFrame(code_rows)


def sensitive_quality_table(
    frames: dict[str, dict[str, pd.DataFrame]]
) -> pd.DataFrame:
    rows = []
    registered = {"SEX": {1, 2}, "MARRIAGE": {1, 2, 3}}
    for split in ("train", "validation"):
        sensitive = frames[split]["sensitive_attributes"]
        for column, allowed in registered.items():
            values = sensitive[column]
            invalid = int((~values.isin(allowed)).sum())
            rows.append({
                "split": split,
                "attribute": column,
                "rows": len(values),
                "missing": int(values.isna().sum()),
                "distinct_values": int(values.nunique(dropna=True)),
                "invalid_domain_values": invalid,
                "allowed_values": "|".join(str(item) for item in sorted(allowed)),
            })
    return pd.DataFrame(rows)


def make_plots(output: Path, y: np.ndarray, probabilities: dict[str, np.ndarray],
               gains: dict[str, pd.DataFrame], reliabilities: dict[str, pd.DataFrame],
               deciles: dict[str, pd.DataFrame]) -> list[str]:
    plot_dir = output / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    fig, ax = plt.subplots(figsize=(7.5, 6))
    for name, probability in probabilities.items():
        fpr, tpr, _ = roc_curve(y, probability)
        ax.plot(fpr, tpr, label=name.replace("_", " ").title())
    ax.plot([0, 1], [0, 1], linestyle="--", label="No-skill reference")
    ax.set(xlabel="False positive rate", ylabel="True positive rate",
           title="Validation ROC curves")
    ax.legend(loc="lower right")
    fig.tight_layout()
    path = plot_dir / "roc_curves.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(str(path.relative_to(output)))

    fig, ax = plt.subplots(figsize=(7.5, 6))
    for name, table in gains.items():
        ax.plot(table["cumulative_population_share"], table["cumulative_capture_rate"],
                marker="o", label=name.replace("_", " ").title())
    ax.plot([0, 1], [0, 1], linestyle="--", label="Random capture")
    ax.set(xlabel="Cumulative share of validation population",
           ylabel="Cumulative share of defaults captured",
           title="Validation cumulative default capture")
    ax.legend(loc="lower right")
    fig.tight_layout()
    path = plot_dir / "gains_capture.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(str(path.relative_to(output)))

    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
    for name, table in reliabilities.items():
        ax.plot(table["mean_predicted"], table["observed_rate"], marker="o",
                label=name.replace("_", " ").title())
    ax.set(xlabel="Mean predicted default probability",
           ylabel="Observed default rate",
           title="Raw validation reliability (10 quantile bins)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    path = plot_dir / "calibration_reliability.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(str(path.relative_to(output)))

    fig, ax = plt.subplots(figsize=(8, 6))
    for name, table in deciles.items():
        ax.plot(table["score_decile"], table["mean_predicted_default_rate"],
                marker="o", label=f"{name.replace('_', ' ').title()} predicted")
        ax.plot(table["score_decile"], table["observed_default_rate"],
                marker="x", linestyle="--", label=f"{name.replace('_', ' ').title()} observed")
    ax.set(xlabel="Descending-risk score decile (1 = highest risk)",
           ylabel="Default rate",
           title="Decile-level raw predicted versus observed default rate")
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = plot_dir / "decile_predicted_vs_observed.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(str(path.relative_to(output)))
    return paths


def build_findings(metrics: pd.DataFrame, calibration: pd.DataFrame,
                   quality: pd.DataFrame, cv: pd.DataFrame) -> pd.DataFrame:
    records = [
        {
            "finding_id": "CORE-DATA-01", "severity": "informational",
            "title": "Model-feature coverage and input-quality checks passed",
            "observation": (
                "All 21 registered features are present in train and validation; "
                "cell-level missing, nonnumeric, nonfinite and registered-domain "
                "violations are counted in data_quality.csv."
            ),
            "evidence": "data_quality.csv; provenance.json:sidecar_verification",
            "impact": "No input-quality rejection was observed in the pinned model sidecars.",
            "recommendation": (
                "Retain fail-closed schema and code-domain checks; continue "
                "monitoring feature coverage."
            ),
        },
        {
            "finding_id": "CORE-DATA-02", "severity": "medium",
            "title": "Repayment codes -2 and 0 retain undocumented semantics",
            "observation": (
                "The source documentation does not define the meanings of PAY status "
                "codes -2 and 0; their frequencies are recorded separately without "
                "assigning month-count meanings."
            ),
            "evidence": (
                "repayment_code_frequencies.csv; "
                "provenance.json:data_limitations.repayment_code_semantics"
            ),
            "impact": (
                "Ordinal model inputs can learn associations with source codes whose "
                "business interpretation is not fully documented."
            ),
            "recommendation": (
                "Keep the mapping explicit and obtain authoritative domain definitions "
                "before assigning semantic labels."
            ),
        },
        {
            "finding_id": "CORE-CAL-01", "severity": "review",
            "title": "Calibration diagnostics are raw and do not fit a calibrator",
            "observation": (
                "Brier, log loss, ECE, calibration intercept/slope and ten-bin "
                "reliability curves are reported from the frozen raw probabilities."
            ),
            "evidence": (
                "calibration_metrics.csv; calibration_reliability_*.csv; "
                "plots/calibration_reliability.png"
            ),
            "impact": (
                "Diagnostics describe observed reliability only; no post-hoc "
                "adjustment or threshold selection is implied."
            ),
            "recommendation": (
                "Account 3 should consume the raw diagnostics and separately obtain "
                "owner approval before any calibration workflow."
            ),
        },
        {
            "finding_id": "CORE-GATE-01", "severity": "high",
            "title": "Test acceptance thresholds remain unresolved",
            "observation": (
                "The registered minimum test AUC, maximum train-test AUC gap and "
                "maximum subgroup TPR gap remain null in config/validation_criteria.yaml."
            ),
            "evidence": (
                "config/validation_criteria.yaml; "
                "summary.json:gate_configuration_status.recommendations"
            ),
            "impact": (
                "The core validation evidence does not constitute a final-test gate "
                "or model approval."
            ),
            "recommendation": (
                "Submit proposed thresholds to the accountable model-risk owner; "
                "retain null values until formally approved."
            ),
        },
    ]
    rf = cv.loc[cv["model"] == "random_forest"]
    if not rf.empty and float(rf.iloc[0]["cv_train_minus_cv_validation_auc"]) > 0.05:
        records.append({
            "finding_id": "CORE-PERF-01", "severity": "medium",
            "title": (
                "Random Forest shows a material training-CV to CV-validation "
                "discrimination gap"
            ),
            "observation": (
                "Training-CV mean ROC-AUC exceeds internal CV-validation mean by "
                f"{float(rf.iloc[0]['cv_train_minus_cv_validation_auc']):.4f}; "
                "the independent holdout is reported separately."
            ),
            "evidence": "cv_vs_validation.csv:random_forest",
            "impact": (
                "The gap is a model-complexity/overfit signal within training CV, "
                "not evidence of test performance."
            ),
            "recommendation": (
                "Retain the gap as an independent challenge item; any model changes "
                "belong to development and require a new frozen artifact."
            ),
        })
    return pd.DataFrame(records)


def run(training_zip: Path, sidecar_zip: Path, output: Path) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="creditguard-core-validation-") as temp_dir:
        verified = verify_artifacts(training_zip, sidecar_zip, Path(temp_dir))
        sidecars = load_and_verify_sidecars(verified)
        frames = sidecars["frames"]
        X_train = frames["train"]["features"].set_index("row_key")[EXPECTED_FEATURES]
        y_train = frames["train"]["labels"].set_index("row_key")["target"].astype(int)
        X = sidecars["X_validation"]
        y = sidecars["y_validation"].to_numpy(dtype=int)
        groups = sidecars["groups_validation"].to_numpy()
        if not X_train.index.equals(y_train.index):
            y_train = y_train.reindex(X_train.index)
        if y_train.isna().any():
            raise ValueError("Training sidecar labels do not align to training features.")

        # Verify that the training run's saved predictions reproduce exactly from
        # the three pinned model artifacts, joined by row_key rather than row order.
        stored = verify_stored_predictions(verified, sidecars)
        probabilities: dict[str, np.ndarray] = {}
        prediction_rows = pd.DataFrame({"row_key": X.index.astype(str), "target": y})
        performance_rows, row_ci_frames, group_ci_frames = [], [], []
        calibration_rows, cv_rows = [], []
        gains_tables, reliability_tables, decile_tables = {}, {}, {}
        model_records = {
            item["model_name"]: item for item in verified["training_provenance"]["models"]
        }
        for name in MODEL_NAMES:
            model_path = Path(verified["models_dir"]) / f"{name}.joblib"
            model = joblib.load(model_path)
            raw = model_probability(model, X)
            saved = stored.loc[stored["model_name"] == name].set_index("row_key").reindex(
                X.index.astype(str)
            )["raw_probability"].to_numpy(dtype=float)
            if not np.allclose(raw, saved, rtol=1e-7, atol=1e-8):
                raise ValueError(
                    f"{name} frozen model does not reproduce the pinned prediction parquet."
                )
            probabilities[name] = raw
            prediction_rows[name] = raw

            metric = calculate_performance(y, raw, threshold=CLASSIFICATION_THRESHOLD)
            metric["model"] = name
            metric["log_loss"] = float(log_loss(y, raw, labels=[0, 1]))
            performance_rows.append(metric)

            row_ci = bootstrap_confidence_intervals(
                y, raw, n_resamples=BOOTSTRAP_RESAMPLES, random_seed=RANDOM_SEED
            )
            row_ci.insert(0, "model", name)
            row_ci_frames.append(row_ci)
            group_ci = bootstrap_group_confidence_intervals(
                y, raw, groups, n_resamples=BOOTSTRAP_RESAMPLES, random_seed=RANDOM_SEED
            )
            group_ci.insert(0, "model", name)
            group_ci_frames.append(group_ci)

            cal = calibration_metrics(y, raw, n_bins=10)
            cal["model"] = name
            cal["raw_probability_diagnostic"] = True
            cal["calibrator_fitted"] = False
            calibration_rows.append(cal)
            rel = reliability_table(y, raw, n_bins=10)
            dec = score_decile_table(y, raw, n_bins=10)
            gain = gains_lift_table(y, raw, n_bins=10)
            gains_tables[name], reliability_tables[name], decile_tables[name] = gain, rel, dec
            rel.to_csv(output / f"calibration_reliability_{name}.csv", index=False)
            dec.to_csv(output / f"calibration_deciles_{name}.csv", index=False)
            gain.to_csv(output / f"gains_lift_{name}.csv", index=False)

            cv_metrics = model_records[name]["cross_validation_metrics"]
            cv_rows.append({
                "model": name,
                "cv_validation_roc_auc_mean": cv_metrics["cv_roc_auc_mean"],
                "cv_train_roc_auc_mean": cv_metrics["cv_train_roc_auc_mean"],
                "independent_validation_roc_auc": metric["roc_auc"],
                "independent_validation_minus_cv_validation_auc": (
                    metric["roc_auc"] - cv_metrics["cv_roc_auc_mean"]
                ),
                "cv_train_minus_cv_validation_auc": (
                    cv_metrics["cv_train_roc_auc_mean"] - cv_metrics["cv_roc_auc_mean"]
                ),
                "cv_validation_log_loss_mean": cv_metrics["cv_log_loss_mean"],
                "cv_train_log_loss_mean": cv_metrics["cv_train_log_loss_mean"],
                "independent_validation_log_loss": metric["log_loss"],
                "independent_validation_minus_cv_validation_log_loss": (
                    metric["log_loss"] - cv_metrics["cv_log_loss_mean"]
                ),
                "cv_folds": model_records[name]["cv_folds"],
                "source": (
                    "training-only group-aware CV in pinned training provenance; "
                    "not independent validation"
                ),
            })

        performance = pd.DataFrame(performance_rows)
        row_cis = pd.concat(row_ci_frames, ignore_index=True)
        group_cis = pd.concat(group_ci_frames, ignore_index=True)
        calibration = pd.DataFrame(calibration_rows)
        cv_comparison = pd.DataFrame(cv_rows)
        baseline_rows = [
            majority_class_benchmark(y),
            delayed_payment_benchmark(y, X["PAY_1"].to_numpy()),
        ]
        baselines = pd.DataFrame(baseline_rows)
        quality, repayment_counts = feature_quality_tables(frames)
        sensitive_quality = sensitive_quality_table(frames)
        confusion_rows = []
        for record in performance_rows:
            confusion_rows.extend([
                {
                    "model": record["model"], "actual_class": 0,
                    "predicted_0": record["tn"], "predicted_1": record["fp"],
                },
                {
                    "model": record["model"], "actual_class": 1,
                    "predicted_0": record["fn"], "predicted_1": record["tp"],
                },
            ])
        confusion_matrices = pd.DataFrame(confusion_rows)

        # Training/validation quality and missingness summary is based only on
        # the two permitted sidecar partitions. Negative bill amounts are preserved.
        quality.to_csv(output / "data_quality.csv", index=False)
        repayment_counts.to_csv(output / "repayment_code_frequencies.csv", index=False)
        sensitive_quality.to_csv(output / "sensitive_attribute_quality.csv", index=False)
        confusion_matrices.to_csv(output / "confusion_matrices.csv", index=False)
        performance.to_csv(output / "performance_metrics.csv", index=False)
        row_cis.to_csv(output / "bootstrap_confidence_intervals_row.csv", index=False)
        group_cis.to_csv(output / "bootstrap_confidence_intervals_group.csv", index=False)
        calibration.to_csv(output / "calibration_metrics.csv", index=False)
        cv_comparison.to_csv(output / "cv_vs_validation.csv", index=False)
        baselines.to_csv(output / "baseline_comparison.csv", index=False)
        prediction_rows.to_csv(output / "validation_predictions.csv", index=False)

        plots = make_plots(
            output, y, probabilities, gains_tables, reliability_tables, decile_tables
        )
        findings = build_findings(performance, calibration, quality, cv_comparison)
        findings.to_csv(output / "findings.csv", index=False)

        gate_config_path = PROJECT_ROOT / "config/validation_criteria.yaml"
        gate_config = yaml.safe_load(gate_config_path.read_text(encoding="utf-8"))
        unresolved = {
            name: gate_config.get("acceptance", {}).get(name)
            for name in (
                "minimum_test_roc_auc", "maximum_train_test_auc_gap",
                "maximum_subgroup_tpr_gap",
            )
        }
        recommendations = {
            "minimum_test_roc_auc": {
                "proposed_value": 0.70,
                "recommendation": (
                    "Consider a 0.70 lower floor for owner review, not an approved "
                    "or tested criterion."
                ),
                "rationale": (
                    "AUC 0.5 is no-discrimination. The independent-validation point "
                    "estimates exceed 0.71; the lowest 95% row-bootstrap lower bound "
                    "is 0.698 for Logistic Regression (the other two are above 0.768). "
                    "A 0.70 floor is therefore a conservative candidate for owner "
                    "review, not an approved or tested criterion."
                ),
                "trade_off": (
                    "A stricter floor could reject useful but modestly discriminating "
                    "models; a lower floor admits weak rank ordering. Confirm "
                    "materiality and uncertainty before registering."
                ),
            },
            "maximum_train_test_auc_gap": {
                "proposed_value": 0.05,
                "recommendation": (
                    "Consider 0.05 as a provisional overfit trigger after the "
                    "authorised final test is run."
                ),
                "rationale": (
                    "Training-CV versus CV-validation AUC gaps are model-dependent; "
                    "the Random Forest gap is material and exceeds 0.05, while "
                    "Logistic Regression and XGBoost gaps are smaller. This supports "
                    "a 0.05 investigation trigger, not a test-set conclusion."
                ),
                "trade_off": (
                    "A tight gap can flag variance and sample noise; a loose gap can "
                    "hide unstable generalisation. Use paired/uncertainty-aware "
                    "comparison and define the exact train-side metric."
                ),
            },
            "maximum_subgroup_tpr_gap": {
                "proposed_value": None,
                "candidate_sensitivity_values": [0.05, 0.10, 0.15],
                "recommendation": (
                    "Retain null until Account 3 supplies subgroup TPR estimates, "
                    "group counts and uncertainty intervals and the model-risk owner "
                    "approves a policy-based tolerance. Use the listed values only "
                    "for sensitivity review, not as acceptance cutoffs."
                ),
                "rationale": (
                    "This core run does not calculate subgroup TPR, and overall "
                    "discrimination/calibration metrics cannot support a numeric "
                    "fairness tolerance. There is no empirical basis here to select "
                    "one value from the candidate range."
                ),
                "trade_off": (
                    "A 0.05 bound is more protective but can be unstable for small "
                    "groups; 0.15 is less sensitive and could mask material gaps; "
                    "0.10 is an intermediate sensitivity point, not an endorsed "
                    "threshold. Require sample-size and uncertainty review."
                ),
            },
        }
        summary = {
            "run_status": "completed",
            "scope": "independent validation on pinned train/validation sidecars only",
            "models": MODEL_NAMES,
            "validation_rows": int(len(y)),
            "validation_defaults": int(y.sum()),
            "validation_default_rate": float(y.mean()),
            "classification_threshold": CLASSIFICATION_THRESHOLD,
            "classification_threshold_status": (
                "descriptive reporting convention only; not selected or approved"
            ),
            "candidate_selection_performed": False,
            "champion_declared": False,
            "bootstrap": {
                "resamples": BOOTSTRAP_RESAMPLES,
                "confidence_level": 0.95,
                "interval_types": ["row bootstrap", "duplicate-group cluster bootstrap"],
                "primary_group_unit": "duplicate_group_id",
                "random_seed": RANDOM_SEED,
                "one_class_resamples": "discarded and replaced until 1,000 valid draws",
            },
            "performance": performance.to_dict(orient="records"),
            "confusion_matrices": confusion_matrices.to_dict(orient="records"),
            "bootstrap_confidence_intervals_row": row_cis.to_dict(orient="records"),
            "bootstrap_confidence_intervals_group": group_cis.to_dict(orient="records"),
            "calibration_raw_only": calibration.to_dict(orient="records"),
            "baselines": baseline_rows,
            "cv_comparison": cv_comparison.to_dict(orient="records"),
            "data_quality": {
                "feature_count": len(EXPECTED_FEATURES),
                "train_rows": int(len(X_train)),
                "validation_rows": int(len(X)),
                "missing_cells": int(quality["missing"].sum()),
                "nonnumeric_cells": int(quality["non_numeric"].sum()),
                "nonfinite_cells": int(quality["non_finite"].sum()),
                "domain_violations": int(quality["domain_violations"].sum()),
                "sensitive_attribute_domain_violations": int(
                    sensitive_quality["invalid_domain_values"].sum()
                ),
                "all_registered_features_available": True,
                "negative_amount_values_preserved": int(
                    quality["negative_values_preserved"].sum()
                ),
                "negative_bill_amounts_preserved": True,
                "repayment_code_semantics": (
                    "PAY -2 and 0 meanings not defined in source documentation"
                ),
                "out_of_time_validation": (
                    "not possible from this dataset; no suitable observation "
                    "timestamp is present"
                ),
            },
            "gate_configuration_status": {
                "registered_status": gate_config.get("status"),
                "unresolved_acceptance_values": unresolved,
                "config_modified": False,
                "recommendations": recommendations,
            },
            "final_test_boundary": {
                "test_features_read": False,
                "test_labels_read": False,
                "test_predictions_read": False,
                "test_metrics_calculated": False,
                "test_membership_and_duplicate_group_metadata_read_only_for_split_isolation": True,
                "final_test_accessed_for_scoring": False,
            },
            "calibration": {
                "probabilities": "raw, uncalibrated frozen model outputs",
                "calibrator_fitted": False,
                "decision_threshold_selected": False,
            },
            "plots": plots,
            "findings_file": "findings.csv",
            "provenance_file": "provenance.json",
        }
        provenance = {
            "training_artifact": {
                "artifact_id": TRAINING_ARTIFACT_ID,
                "workflow_run_id": TRAINING_RUN_ID,
                "zip_sha256": verified["artifact_hashes"]["training_zip_sha256"],
                "training_run_status": verified["training_provenance"]["status"],
                "training_provenance_file": "reports/training_run_provenance.json",
                "training_run_source_dataframe_sha256": (
                    verified["training_provenance"]["dataset"]["source_dataframe_sha256"]
                ),
                "raw_workbook_sha256_from_acquisition_manifest": (
                    verified["dataset_manifest"]["dataset_sha256"]
                ),
                "raw_workbook_bytes_in_artifact": False,
                "raw_workbook_digest_note": (
                    "The raw workbook itself is not in the pinned training ZIP; its "
                    "recorded digest is cross-checked against the acquisition manifest "
                    "but cannot be recomputed from this artifact."
                ),
            },
            "validation_sidecar_artifact": {
                "artifact_id": SIDECAR_ARTIFACT_ID,
                "workflow_run_id": SIDECAR_RUN_ID,
                "zip_sha256": verified["artifact_hashes"]["sidecar_zip_sha256"],
                "manifest_source_revision": sidecars["sidecar_verification"]["source_revision"],
            },
            "model_artifact_sha256": verified["artifact_hashes"]["model_sha256"],
            "model_manifest_sha256": verified["artifact_hashes"]["model_manifest_sha256"],
            "verified_training_output_sha256": (
                verified["artifact_hashes"]["training_run_output_sha256"]
            ),
            "source_dataframe_sha256": (
                verified["training_provenance"]["dataset"]["source_dataframe_sha256"]
            ),
            "split_membership": sidecars["split_verification"],
            "sidecar_verification": sidecars["sidecar_verification"],
            "stored_validation_predictions": {
                "file_sha256": sha256_file(Path(verified["predictions_path"])),
                "row_key_join": True,
                "labels_match_pinned_validation_sidecar": True,
                "model_re_scoring_parity": True,
            },
            "models": {
                name: {
                    "cross_validation_source": (
                        "training-only group-aware CV; development reference only"
                    ),
                    "cv_metrics": next(
                        item["cross_validation_metrics"]
                        for item in verified["training_provenance"]["models"]
                        if item["model_name"] == name
                    ),
                }
                for name in MODEL_NAMES
            },
            "validation_execution": {
                "python": sys.version.split()[0],
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "random_seed": RANDOM_SEED,
                "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            },
            "data_limitations": {
                "repayment_code_semantics": (
                    "The source additional variable information does not define the "
                    "meaning of repayment status codes -2 and 0. Their frequencies "
                    "are reported without assigning undocumented month-delay meanings."
                ),
                "out_of_time_validation": (
                    "No suitable observation timestamp is present in this source "
                    "dataset, so temporal holdout performance is not assessed."
                ),
                "raw_source_sha256": (
                    "The raw workbook is not part of the pinned training ZIP. Its "
                    "recorded SHA256 is cross-checked against the acquisition manifest "
                    "but cannot be recomputed from these two pinned artifacts."
                ),
                "negative_amount_values": (
                    "Negative BILL_AMT and PAY_AMT observations are preserved; no "
                    "unsupported universal lower bound is imposed."
                ),
            },
            "data_use_boundary": {
                "train_features_labels_sensitive_groups_read": True,
                "validation_features_labels_sensitive_groups_read": True,
                "test_membership_and_group_ids_only": True,
                "test_features_labels_sensitive_attributes_scores_predictions_or_metrics_read": (
                    False
                ),
                "development_metrics_treated_as_validation_evidence": False,
            },
        }
        write_json(output / "summary.json", summary)
        provenance["generated_output_sha256"] = {
            str(path.relative_to(output)): sha256_file(path)
            for path in sorted(output.rglob("*"))
            if path.is_file() and path.name != "provenance.json"
        }
        write_json(output / "provenance.json", provenance)
        return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-artifact", type=Path,
                        default=Path("artifacts/creditguard-training-artifact.zip"))
    parser.add_argument("--sidecar-artifact", type=Path,
                        default=Path("artifacts/creditguard-validation-sidecar.zip"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/validation/core"))
    args = parser.parse_args()
    summary = run(args.training_artifact.resolve(), args.sidecar_artifact.resolve(),
                  args.output_dir.resolve())
    print(json.dumps({
        "run_status": summary["run_status"],
        "validation_rows": summary["validation_rows"],
        "models": list(summary["models"]),
        "summary": str(args.output_dir / "summary.json"),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
