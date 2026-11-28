"""Run follow-on independent validation using verified train/validation sidecars only.

The completed first-pass raw validation report is not recalculated. This runner
adds threshold-free subgroup diagnostics, a train-only Logistic Regression
challenger and validation-feature explainability for the checksummed fitted
pipelines. It never reads test-sidecar rows or imports src/development.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import logging
import sys
from importlib.abc import MetaPathFinder
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATH = str(PROJECT_ROOT / "src")
if SOURCE_PATH not in sys.path:
    sys.path.insert(0, SOURCE_PATH)

from validation.challenge import fit_independent_logistic_challenger  # noqa: E402
from validation.explainability import (  # noqa: E402
    grouped_permutation_importance,
    partial_dependence_table,
    repayment_direction_checks,
)
from validation.fairness import subgroup_probability_metrics  # noqa: E402
from validation.sidecars import (  # noqa: E402
    MODEL_FEATURE_COLUMNS,
    validate_split_sidecars,
    verify_sidecar_artifact_hashes,
)

LOGGER = logging.getLogger(__name__)
TRAINING_RUN_ID = 46069817208
TRAINING_ARTIFACT_ID = 15234114129
DATA_RUN_ID = 46137103698
DATA_ARTIFACT_ID = 15260436543
EXPECTED_DATA_REVISION = "59030e946ec74b5ddda1934f07c44ea5c15f1b41"
EXPECTED_TRAINING_INTEGRATION_REVISION = "b0d55431132db1c44df850b09fd6191943c5d370"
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


class _BlockDevelopmentImports(MetaPathFinder):
    """Fail closed if deserialization or analysis tries to import development code."""

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        if fullname.split(".", maxsplit=1)[0] == "development":
            raise ImportError(
                "Independent validation must not import src/development."
            )
        return None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _row_key_hash(row_keys: list[str]) -> str:
    payload = "\n".join(sorted(row_keys)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _read_json(path: Path, name: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required {name} file is missing: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{name} must contain a JSON object.")
    return value


def _validate_training_provenance(
    training_artifact_dir: Path,
) -> tuple[dict[str, Any], dict[str, str]]:
    provenance_path = training_artifact_dir / "reports/training_run_provenance.json"
    provenance = _read_json(provenance_path, "training run provenance")
    if provenance.get("status") != "completed":
        raise ValueError("Training provenance does not record a completed run.")
    if provenance.get("test_data_accessed") is not False:
        raise ValueError("Training provenance does not attest to the test-data boundary.")
    if provenance.get("integration", {}).get("local_integration_commit") != (
        EXPECTED_TRAINING_INTEGRATION_REVISION
    ):
        raise ValueError("Training integration revision does not match the frozen run.")
    source_hash = provenance["dataset"]["source_dataframe_sha256"]
    split_hashes = provenance["split_hashes"]
    expected = {
        "dataset_sha256": source_hash,
        "training_split_sha256": split_hashes["train"]["membership_sha256"],
        "validation_split_sha256": split_hashes["validation"]["membership_sha256"],
    }
    for name, value in expected.items():
        if (
            not isinstance(value, str)
            or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
        ):
            raise ValueError(f"Training provenance has an invalid {name}.")
    required_packages = ("numpy", "pandas", "scikit-learn", "joblib", "xgboost")
    recorded_versions = provenance["environment"]["dependencies"]
    for package in required_packages:
        installed = importlib.metadata.version(package)
        if installed != recorded_versions.get(package):
            raise RuntimeError(
                f"Environment mismatch for {package}: expected "
                f"{recorded_versions.get(package)}, found {installed}."
            )
    return provenance, expected


def _validate_sidecars(
    training_provenance: dict[str, Any],
    expected_provenance: dict[str, str],
    data_artifact_dir: Path,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    sidecar_dir = data_artifact_dir / "data/processed/validation_sidecars"
    sidecar_manifest_path = sidecar_dir / "validation_sidecar_manifest.json"
    sidecar_manifest = _read_json(sidecar_manifest_path, "sidecar manifest")
    if sidecar_manifest.get("source_revision") != EXPECTED_DATA_REVISION:
        raise ValueError("Sidecar source revision does not match the approved data branch head.")
    if sidecar_manifest.get("source_dataset_sha256") != expected_provenance["dataset_sha256"]:
        raise ValueError("Sidecar dataset SHA256 differs from frozen training provenance.")
    if sidecar_manifest.get("security_boundary", {}).get("exported_splits") != [
        "train", "validation"
    ]:
        raise ValueError("Sidecar manifest does not declare train/validation-only export.")
    if sidecar_manifest.get("security_boundary", {}).get("test_data_exported") is not False:
        raise ValueError("Sidecar manifest does not attest that test data were excluded.")
    if any(name.startswith("test_") for name in sidecar_manifest.get("files", {})):
        raise ValueError("Sidecar manifest unexpectedly contains a test artifact.")

    split_manifest = _read_json(
        data_artifact_dir / "data/processed/split_manifest.json",
        "split manifest",
    )
    if split_manifest.get("source_dataframe_sha256") != expected_provenance["dataset_sha256"]:
        raise ValueError("Split manifest source hash differs from training provenance.")
    if (
        split_manifest.get("all_rows_assigned_once") is not True
        or split_manifest.get("split_overlap") is not False
    ):
        raise ValueError("Split manifest does not confirm complete non-overlapping partitions.")

    aligned: dict[str, dict[str, Any]] = {}
    for partition in ("train", "validation"):
        records = sidecar_manifest["files"]
        artifact_records = {
            "features": records[f"{partition}_features.csv"],
            "labels": records[f"{partition}_labels.csv"],
            "sensitive": records[f"{partition}_sensitive_attributes.csv"],
            "duplicate_groups": records[f"{partition}_duplicate_groups.csv"],
        }
        verified_paths = verify_sidecar_artifact_hashes(sidecar_dir, artifact_records)
        frames = {
            "features": pd.read_csv(verified_paths["features"]),
            "labels": pd.read_csv(verified_paths["labels"]),
            "sensitive": pd.read_csv(verified_paths["sensitive"]),
            "duplicate_groups": pd.read_csv(verified_paths["duplicate_groups"]),
        }
        split_record = split_manifest["splits"][partition]
        partition_record = sidecar_manifest["partitions"][partition]
        if partition_record["row_count"] != split_record["row_count"]:
            raise ValueError(f"{partition} sidecar count does not match split manifest.")
        if (
            partition_record["source_index_membership_sha256"]
            != split_record["membership_sha256"]
        ):
            raise ValueError(f"{partition} source-index membership hash mismatch.")
        expected_keys = [str(value) for value in split_record["row_keys"]]
        if _row_key_hash(expected_keys) != partition_record["row_key_membership_sha256"]:
            raise ValueError(f"{partition} row-key membership hash mismatch.")
        supplied_provenance = {
            "dataset_sha256": sidecar_manifest["source_dataset_sha256"],
            "training_split_sha256": (
                sidecar_manifest["partitions"]["train"]["source_index_membership_sha256"]
            ),
            "validation_split_sha256": (
                sidecar_manifest["partitions"]["validation"]["source_index_membership_sha256"]
            ),
        }
        validated = validate_split_sidecars(
            frames["features"],
            frames["labels"],
            frames["sensitive"],
            frames["duplicate_groups"],
            expected_row_keys=expected_keys,
            provenance=supplied_provenance,
            expected_provenance=expected_provenance,
        )
        if validated["row_count"] != split_record["row_count"]:
            raise ValueError(f"{partition} aligned sidecar row count mismatch.")
        if validated["feature_columns"] != list(MODEL_FEATURE_COLUMNS):
            raise ValueError(f"{partition} feature order differs from the registered schema.")
        aligned[partition] = validated

    training_keys = set(aligned["train"]["row_keys"])
    validation_keys = set(aligned["validation"]["row_keys"])
    if training_keys.intersection(validation_keys):
        raise ValueError("Training and validation sidecar row keys overlap.")

    canonical_labels_path = data_artifact_dir / "data/processed/validation_labels.csv"
    canonical_labels = pd.read_csv(canonical_labels_path)
    if canonical_labels.columns.tolist() != ["row_key", "target"]:
        raise ValueError("Canonical validation labels must contain exactly row_key,target.")
    canonical_labels["row_key"] = canonical_labels["row_key"].astype(str)
    sidecar_labels = aligned["validation"]["y"]
    sidecar_truth = pd.DataFrame({
        "row_key": sidecar_labels.index.astype(str),
        "target_sidecar": sidecar_labels.to_numpy(),
    })
    joined = canonical_labels.merge(
        sidecar_truth, on="row_key", how="outer", validate="one_to_one", indicator=True
    )
    if (
        len(joined) != len(sidecar_truth)
        or not joined["_merge"].eq("both").all()
        or not np.array_equal(joined["target"].to_numpy(), joined["target_sidecar"].to_numpy())
    ):
        raise ValueError("Validation sidecar labels differ from canonical validation truth.")
    return sidecar_manifest, aligned


def _validate_predictions(
    training_artifact_dir: Path,
    training_provenance: dict[str, Any],
    expected_provenance: dict[str, str],
    validation: dict[str, Any],
) -> dict[str, pd.DataFrame]:
    path = training_artifact_dir / "data/processed/validation_predictions.parquet"
    expected_hash = training_provenance["output_sha256"]["data/processed/validation_predictions.parquet"]
    if sha256_file(path) != expected_hash:
        raise ValueError("Validation prediction Parquet hash differs from training provenance.")
    predictions = pd.read_parquet(path)
    if predictions.columns.tolist() != PREDICTION_COLUMNS:
        raise ValueError("Validation prediction Parquet schema does not match the frozen contract.")
    if set(predictions["model_name"].astype(str)) != set(EXPECTED_MODELS):
        raise ValueError("Prediction Parquet must contain exactly the three trained candidates.")
    labels = validation["y"]
    row_keys = validation["row_keys"]
    labels_by_key = pd.Series(labels.to_numpy(), index=labels.index.astype(str))
    candidates: dict[str, pd.DataFrame] = {}
    for model_name in EXPECTED_MODELS:
        frame = predictions.loc[predictions["model_name"] == model_name].copy()
        if len(frame) != len(row_keys) or frame["row_key"].duplicated().any():
            raise ValueError(f"{model_name} predictions do not contain each validation key once.")
        frame["row_key"] = frame["row_key"].astype(str)
        frame = frame.sort_values("validation_position", kind="stable")
        if frame["row_key"].tolist() != row_keys:
            raise ValueError(f"{model_name} prediction row keys/positions do not align.")
        if frame["validation_position"].tolist() != list(range(len(row_keys))):
            raise ValueError(f"{model_name} validation positions are not consecutive.")
        if not np.array_equal(
            frame["target_label"].to_numpy(),
            labels_by_key.reindex(frame["row_key"]).to_numpy(),
        ):
            raise ValueError(f"{model_name} embedded labels differ from canonical truth.")
        for field, expected in expected_provenance.items():
            observed = frame[field].astype(str).unique().tolist()
            if observed != [expected]:
                raise ValueError(f"{model_name} {field} metadata is inconsistent.")
        probability = frame["raw_probability"].to_numpy(dtype=float)
        if not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
            raise ValueError(f"{model_name} raw probabilities are invalid.")
        candidates[model_name] = frame
    return candidates


def _load_fitted_models(
    training_artifact_dir: Path,
    training_provenance: dict[str, Any],
    expected_provenance: dict[str, str],
) -> dict[str, Pipeline]:
    """Load only verified portable estimator pipelines, without development imports."""
    model_records = {item["model_name"]: item for item in training_provenance["models"]}
    if set(model_records) != set(EXPECTED_MODELS):
        raise ValueError("Training provenance does not contain all three candidate models.")
    models: dict[str, Pipeline] = {}
    sys.meta_path.insert(0, _BlockDevelopmentImports())
    for model_name in EXPECTED_MODELS:
        record = model_records[model_name]
        artifact_path = training_artifact_dir / record["artifact_path"]
        manifest_path = training_artifact_dir / record["manifest_path"]
        if sha256_file(artifact_path) != record["artifact_sha256"]:
            raise ValueError(f"{model_name} model artifact checksum mismatch.")
        if sha256_file(manifest_path) != record["manifest_sha256"]:
            raise ValueError(f"{model_name} model manifest checksum mismatch.")
        manifest = _read_json(manifest_path, f"{model_name} model manifest")
        expected_fields = {
            "model_name": model_name,
            "artifact_sha256": record["artifact_sha256"],
            "dataset_sha256": expected_provenance["dataset_sha256"],
            "training_split_sha256": expected_provenance["training_split_sha256"],
            "validation_split_sha256": expected_provenance["validation_split_sha256"],
            "source_git_commit": EXPECTED_TRAINING_INTEGRATION_REVISION,
            "mlflow_run_id": record["mlflow_run_id"],
            "test_data_accessed": False,
        }
        for field, expected in expected_fields.items():
            if manifest.get(field) != expected:
                raise ValueError(f"{model_name} manifest mismatch for {field}.")
        if manifest.get("feature_names_and_order") != list(MODEL_FEATURE_COLUMNS):
            raise ValueError(f"{model_name} model feature order differs from sidecars.")
        model = joblib.load(artifact_path)
        if not isinstance(model, Pipeline):
            raise TypeError(f"{model_name} artifact is not a portable sklearn Pipeline.")
        if list(getattr(model, "feature_names_in_", [])) != list(MODEL_FEATURE_COLUMNS):
            raise ValueError(f"{model_name} fitted feature names differ from the sidecar schema.")
        if not callable(getattr(model, "predict_proba", None)):
            raise TypeError(f"{model_name} fitted pipeline has no predict_proba method.")
        models[model_name] = model
    if any(name == "development" or name.startswith("development.") for name in sys.modules):
        raise ImportError("A development module was imported during independent validation.")
    return models


def run_assessment(
    training_artifact_dir: Path,
    data_artifact_dir: Path,
    output_dir: Path,
    *,
    permutation_repeats: int = 5,
    random_seed: int = 42,
) -> dict[str, Path]:
    """Run supported subgroup, independent-challenger and feature-challenge analyses."""
    training_provenance, expected_provenance = _validate_training_provenance(
        training_artifact_dir
    )
    sidecar_manifest, partitions = _validate_sidecars(
        training_provenance,
        expected_provenance,
        data_artifact_dir,
    )
    validation = partitions["validation"]
    training = partitions["train"]
    predictions = _validate_predictions(
        training_artifact_dir,
        training_provenance,
        expected_provenance,
        validation,
    )

    from validation.challenge import fit_independent_logistic_challenger

    challenger = fit_independent_logistic_challenger(
        training["X"],
        training["y"].to_numpy(),
        validation["X"],
        validation["y"].to_numpy(),
    )
    challenger_metrics = dict(challenger["metrics"])
    challenger_metrics.update({
        "sidecar_data_source_revision": sidecar_manifest["source_revision"],
        "training_run_id": TRAINING_RUN_ID,
        "validation_rows": int(len(validation["row_keys"])),
        "training_feature_rows": int(len(training["row_keys"])),
        "validation_used_for_fit": False,
        "test_rows_read": False,
    })

    sensitive = validation["sensitive"].copy()
    sensitive["AGE"] = validation["X"]["AGE"].to_numpy()
    subgroup_frames = []
    for model_name in EXPECTED_MODELS:
        probability = predictions[model_name]["raw_probability"].to_numpy(dtype=float)
        metrics = subgroup_probability_metrics(
            validation["y"].to_numpy(dtype=int),
            probability,
            sensitive,
            minimum_group_size=100,
        )
        metrics.insert(0, "candidate", model_name)
        subgroup_frames.append(metrics)
    subgroup_metrics = pd.concat(subgroup_frames, ignore_index=True)

    fitted_models = _load_fitted_models(
        training_artifact_dir,
        training_provenance,
        expected_provenance,
    )
    feature_groups = {
        "repayment_status": [f"PAY_{number}" for number in range(1, 7)],
        "bill_amounts": [f"BILL_AMT{number}" for number in range(1, 7)],
        "payment_amounts": [f"PAY_AMT{number}" for number in range(1, 7)],
        "credit_profile": ["LIMIT_BAL", "EDUCATION", "AGE"],
    }
    permutation_frames = []
    partial_frames = []
    repayment_frames = []
    for model_name, estimator in fitted_models.items():
        importance = grouped_permutation_importance(
            estimator,
            validation["X"],
            validation["y"].to_numpy(dtype=int),
            feature_groups,
            n_repeats=permutation_repeats,
            random_seed=random_seed,
        )
        importance.insert(0, "candidate", model_name)
        permutation_frames.append(importance)

        partial = partial_dependence_table(
            estimator,
            validation["X"],
            features=("LIMIT_BAL", "AGE", "PAY_1"),
            grid_size=10,
        )
        partial.insert(0, "candidate", model_name)
        partial_frames.append(partial)

        repayment = repayment_direction_checks(
            estimator,
            validation["X"],
            repayment_columns=[f"PAY_{number}" for number in range(1, 7)],
        )
        repayment.insert(0, "candidate", model_name)
        repayment_frames.append(repayment)

    permutation = pd.concat(permutation_frames, ignore_index=True)
    partial_dependence = pd.concat(partial_frames, ignore_index=True)
    repayment_checks = pd.concat(repayment_frames, ignore_index=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "subgroup_probability_metrics": output_dir / "real_data_validation_subgroup_probability_metrics.csv",
        "independent_challenger_coefficients": output_dir / "real_data_validation_independent_logistic_coefficients.csv",
        "independent_challenger_vif": output_dir / "real_data_validation_independent_logistic_vif.csv",
        "grouped_permutation_importance": output_dir / "real_data_validation_grouped_permutation_importance.csv",
        "partial_dependence": output_dir / "real_data_validation_partial_dependence.csv",
        "repayment_direction_challenges": output_dir / "real_data_validation_repayment_direction_challenges.csv",
        "independent_challenger_metrics": output_dir / "real_data_validation_independent_logistic_challenger.json",
        "feature_challenge_metadata": output_dir / "real_data_validation_feature_challenge.json",
    }
    subgroup_metrics.to_csv(outputs["subgroup_probability_metrics"], index=False)
    challenger["coefficients"].to_csv(outputs["independent_challenger_coefficients"], index=False)
    challenger["vif"].to_csv(outputs["independent_challenger_vif"], index=False)
    permutation.to_csv(outputs["grouped_permutation_importance"], index=False)
    partial_dependence.to_csv(outputs["partial_dependence"], index=False)
    repayment_checks.to_csv(outputs["repayment_direction_challenges"], index=False)
    outputs["independent_challenger_metrics"].write_text(
        json.dumps(challenger_metrics, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    feature_metadata = {
        "status": "completed",
        "training_run_id": TRAINING_RUN_ID,
        "training_artifact_id": TRAINING_ARTIFACT_ID,
        "data_engineering_run_id": DATA_RUN_ID,
        "data_engineering_artifact_id": DATA_ARTIFACT_ID,
        "sidecar_source_revision": sidecar_manifest["source_revision"],
        "dataset_sha256": expected_provenance["dataset_sha256"],
        "training_split_sha256": expected_provenance["training_split_sha256"],
        "validation_split_sha256": expected_provenance["validation_split_sha256"],
        "validation_rows": int(len(validation["row_keys"])),
        "training_rows": int(len(training["row_keys"])),
        "candidate_models_explained": list(fitted_models),
        "feature_groups": feature_groups,
        "permutation_repeats": int(permutation_repeats),
        "random_seed": int(random_seed),
        "partial_dependence_features": ["LIMIT_BAL", "AGE", "PAY_1"],
        "repayment_direction_features": [f"PAY_{number}" for number in range(1, 7)],
        "interpretation_limitations": [
            "Grouped permutation measures validation discrimination sensitivity, not causal feature effects.",
            "Partial dependence averages model predictions after replacing one feature; correlated features can make these synthetic combinations less representative.",
            "Repayment-direction checks probe ordinal codes only and do not interpret them as literal month counts.",
            "Small or unusual feature combinations may be under-represented; these outputs are challenge signals for review, not automatic rejection rules.",
        ],
        "training_features_and_labels_used_only_for_independent_logistic_fit": True,
        "validation_features_used_for_feature_explainability": True,
        "validation_labels_used_only_for_diagnostics": True,
        "test_features_labels_predictions_or_metrics_read": False,
        "development_package_imported": False,
        "calibration_or_threshold_analysis_performed": False,
        "champion_selected": False,
    }
    outputs["feature_challenge_metadata"].write_text(
        json.dumps(feature_metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return outputs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-artifact-dir", type=Path, required=True)
    parser.add_argument("--data-artifact-dir", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/independent_validation_extension"),
    )
    parser.add_argument("--permutation-repeats", type=int, default=5)
    parser.add_argument("--random-seed", type=int, default=42)
    args = parser.parse_args()
    outputs = run_assessment(
        args.training_artifact_dir,
        args.data_artifact_dir,
        args.output_dir,
        permutation_repeats=args.permutation_repeats,
        random_seed=args.random_seed,
    )
    for name, path in outputs.items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    raise SystemExit(main())
