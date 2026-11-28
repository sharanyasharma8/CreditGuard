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

from validation.explainability import (  # noqa: E402
    grouped_permutation_importance,
    partial_dependence_table,
    repayment_direction_checks,
)
from validation.fairness import subgroup_probability_metrics  # noqa: E402
from validation.sensitivity import bounded_monetary_noise_sensitivity  # noqa: E402
from validation.sidecars import (  # noqa: E402
    MODEL_FEATURE_COLUMNS,
    read_validation_sidecar_manifest,
)

LOGGER = logging.getLogger(__name__)
TRAINING_RUN_ID = 46134589735
TRAINING_ARTIFACT_ID = 15260620104
TRAINING_SOURCE_REVISION = "db0e12a2dc0d18d7a3befe2028992bbcc001ecd5"
DATA_RUN_ID = 46137103698
DATA_ARTIFACT_ID = 15260436543
EXPECTED_DATA_REVISION = "59030e946ec74b5ddda1934f07c44ea5c15f1b41"
EXPECTED_TRAINING_INTEGRATION_REVISION = "c79791388979f8f40d2722ea1ceb697cca012278"
EXPECTED_SPLIT_MANIFEST_SHA256 = "da8600ee1cb741323e342bc4ec47f5662c86ee6435de642e2f08742f85969d2e"
EXPECTED_SPLIT_INDICES_SHA256 = "c91211d7418dd19a5e54c0161a89abf3913035fb960a51b47142f4fb33a2e103"
EXPECTED_VALIDATION_LABELS_SHA256 = (
    "94ee8fb84cf206e60328a52b206863ad4146d4736b4ea05adeff0ef2a5dd5552"
)
EXPECTED_PREDICTIONS_SHA256 = "793af16d422e81891cfd3ac7ec9c85a12f26bb9a2b6cfd36f170fb7857a0c1d8"
VERIFICATION_RUN_ID = 46135028121
VERIFICATION_ARTIFACT_ID = 15260038480
VERIFICATION_ARCHIVE_SHA256 = "0a85e55c22e656149c997f83fb572b0d88a5d3ec374316d1b7704cebe9c5d52e"
VERIFICATION_JSON_SHA256 = "114932edc72c17dfad21bf6269e4eeb90e9bc2b487b7ee889752d7dd68824255"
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
    integration = provenance.get("integration", {})
    if integration.get("model_branch_sha") != TRAINING_SOURCE_REVISION:
        raise ValueError("Training source revision does not match the corrected training run.")
    if integration.get("local_integration_commit") != EXPECTED_TRAINING_INTEGRATION_REVISION:
        raise ValueError("Training local integration revision does not match the corrected run.")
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


def _validate_clean_environment_verification(
    verification_artifact_dir: Path,
    training_provenance: dict[str, Any],
    expected_provenance: dict[str, str],
) -> dict[str, Any]:
    """Bind the corrected model run to its separately executed clean-load audit."""
    verification_path = (
        verification_artifact_dir / "clean_environment_artifact_verification.json"
    )
    if not verification_path.is_file():
        raise FileNotFoundError("Clean-environment verification JSON is missing.")
    if sha256_file(verification_path) != VERIFICATION_JSON_SHA256:
        raise ValueError("Clean-environment verification JSON SHA256 mismatch.")
    evidence = _read_json(verification_path, "clean-environment verification")
    expected_fields = {
        "status": "verified",
        "training_workflow_run_id": TRAINING_RUN_ID,
        "training_artifact_id": TRAINING_ARTIFACT_ID,
        "training_source_revision": TRAINING_SOURCE_REVISION,
        "training_model_branch_sha": TRAINING_SOURCE_REVISION,
        "prepared_dataframe_sha256": expected_provenance["dataset_sha256"],
        "training_split_sha256": expected_provenance["training_split_sha256"],
        "validation_split_sha256": expected_provenance["validation_split_sha256"],
        "validation_rows": 6000,
        "all_artifacts_loaded_in_clean_processes": True,
        "all_validation_predictions_reproduced": True,
        "development_package_imported_during_scoring": False,
        "test_labels_or_metrics_accessed": False,
        "calibration_performed": False,
        "champion_selected": False,
        "canonical_feature_names_and_order": list(MODEL_FEATURE_COLUMNS),
    }
    for field, expected in expected_fields.items():
        if evidence.get(field) != expected:
            raise ValueError(
                f"Clean-environment verification mismatch for {field}."
            )

    models = evidence.get("models")
    provenance_models = {
        record["model_name"]: record for record in training_provenance.get("models", [])
    }
    if not isinstance(models, list) or len(models) != len(EXPECTED_MODELS):
        raise ValueError("Clean-environment verification candidate list is incomplete.")
    if set(item.get("model_name") for item in models) != set(EXPECTED_MODELS):
        raise ValueError("Clean-environment verification candidate set is incorrect.")
    for item in models:
        model_name = item["model_name"]
        record = provenance_models.get(model_name)
        if record is None:
            raise ValueError(
                f"Training provenance omits {model_name} for clean-load comparison."
            )
        if (
            item.get("artifact_sha256") != record.get("artifact_sha256")
            or item.get("manifest_sha256") != record.get("manifest_sha256")
            or item.get("prediction_parity_rows") != 6000
            or item.get("development_import_blocked") is not True
        ):
            raise ValueError(
                f"Clean-environment verification differs for candidate {model_name}."
            )

    return {
        "status": "verified",
        "workflow_run_id": VERIFICATION_RUN_ID,
        "artifact_id": VERIFICATION_ARTIFACT_ID,
        "archive_sha256": VERIFICATION_ARCHIVE_SHA256,
        "verification_json_sha256": VERIFICATION_JSON_SHA256,
        "training_run_id": TRAINING_RUN_ID,
        "training_artifact_id": TRAINING_ARTIFACT_ID,
        "training_source_revision": TRAINING_SOURCE_REVISION,
        "all_artifacts_loaded_in_clean_processes": True,
        "all_validation_predictions_reproduced": True,
        "no_development_import_during_scoring": True,
        "test_labels_or_metrics_accessed": False,
        "calibration_performed": False,
        "champion_selected": False,
        "candidate_artifact_hashes_match_training_provenance": True,
    }


def _validate_sidecars(
    training_provenance: dict[str, Any],
    expected_provenance: dict[str, str],
    data_artifact_dir: Path,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Verify the top-level sidecar manifest before reading any sidecar CSV."""
    sidecar_dir = data_artifact_dir / "data/processed/validation_sidecars"
    split_manifest_path = data_artifact_dir / "data/processed/split_manifest.json"
    split_indices_path = data_artifact_dir / "data/processed/split_indices.csv"
    sidecar_manifest, partitions = read_validation_sidecar_manifest(
        sidecar_dir,
        split_manifest_path,
        split_indices_path,
        expected_source_revision=EXPECTED_DATA_REVISION,
        expected_dataset_sha256=expected_provenance["dataset_sha256"],
        expected_training_split_sha256=expected_provenance["training_split_sha256"],
        expected_validation_split_sha256=expected_provenance["validation_split_sha256"],
        expected_split_manifest_sha256=EXPECTED_SPLIT_MANIFEST_SHA256,
        expected_split_indices_sha256=EXPECTED_SPLIT_INDICES_SHA256,
    )

    canonical_labels_path = data_artifact_dir / "data/processed/validation_labels.csv"
    if sha256_file(canonical_labels_path) != EXPECTED_VALIDATION_LABELS_SHA256:
        raise ValueError("Canonical validation-label SHA256 mismatch.")
    canonical_labels = pd.read_csv(canonical_labels_path)
    if canonical_labels.columns.tolist() != ["row_key", "target"]:
        raise ValueError("Canonical validation labels must contain exactly row_key,target.")
    if (
        canonical_labels["row_key"].isna().any()
        or canonical_labels["row_key"].duplicated().any()
    ):
        raise ValueError("Canonical validation labels contain missing or duplicate row keys.")
    canonical_labels["row_key"] = canonical_labels["row_key"].astype(str)
    sidecar_labels = partitions["validation"]["y"]
    sidecar_truth = pd.DataFrame(
        {
            "row_key": sidecar_labels.index.astype(str),
            "target_sidecar": sidecar_labels.to_numpy(),
        }
    )
    joined = canonical_labels.merge(
        sidecar_truth,
        on="row_key",
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    if (
        len(joined) != len(sidecar_truth)
        or not joined["_merge"].eq("both").all()
        or not np.array_equal(
            joined["target"].to_numpy(),
            joined["target_sidecar"].to_numpy(),
        )
    ):
        raise ValueError("Validation sidecar labels differ from canonical validation truth.")
    return sidecar_manifest, partitions

def _validate_predictions(
    training_artifact_dir: Path,
    training_provenance: dict[str, Any],
    expected_provenance: dict[str, str],
    validation: dict[str, Any],
) -> dict[str, pd.DataFrame]:
    path = training_artifact_dir / "data/processed/validation_predictions.parquet"
    expected_hash = training_provenance["output_sha256"][
        "data/processed/validation_predictions.parquet"
    ]
    if sha256_file(path) != expected_hash or expected_hash != EXPECTED_PREDICTIONS_SHA256:
        raise ValueError(
            "Validation prediction Parquet SHA256 differs from the corrected frozen artifact."
        )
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
    verification_artifact_dir: Path,
    output_dir: Path,
    *,
    permutation_repeats: int = 5,
    random_seed: int = 42,
) -> dict[str, Path]:
    """Run supported subgroup, independent-challenger and feature-challenge analyses."""
    training_provenance, expected_provenance = _validate_training_provenance(
        training_artifact_dir
    )
    clean_verification = _validate_clean_environment_verification(
        verification_artifact_dir,
        training_provenance,
        expected_provenance,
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
        training["duplicate_group_ids"],
        n_splits=5,
        random_seed=random_seed,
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
            n_resamples=1000,
            random_seed=random_seed,
            confidence=0.95,
        )
        metrics.insert(0, "candidate", model_name)
        subgroup_frames.append(metrics)
    subgroup_metrics = pd.concat(subgroup_frames, ignore_index=True)

    fitted_models = _load_fitted_models(
        training_artifact_dir,
        training_provenance,
        expected_provenance,
    )
    # Independently re-score the frozen inputs and require prediction parity.
    for model_name, estimator in fitted_models.items():
        frozen = predictions[model_name]["raw_probability"].to_numpy(dtype=float)
        reproduced = estimator.predict_proba(validation["X"])[:, 1]
        if not np.allclose(reproduced, frozen, rtol=0, atol=1e-12):
            raise ValueError(
                f"{model_name} predictions do not reproduce the corrected frozen artifact."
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

    monetary_columns = [
        "LIMIT_BAL",
        *[f"BILL_AMT{number}" for number in range(1, 7)],
        *[f"PAY_AMT{number}" for number in range(1, 7)],
    ]
    sensitivity_frames = []
    for model_name, estimator in fitted_models.items():
        stress = bounded_monetary_noise_sensitivity(
            estimator,
            validation["X"],
            validation["y"].to_numpy(dtype=int),
            monetary_columns=monetary_columns,
            noise_levels=(0.05, 0.10),
            n_repeats=5,
            random_seed=random_seed,
        )
        stress.insert(0, "candidate", model_name)
        sensitivity_frames.append(stress)
    monetary_sensitivity = pd.concat(sensitivity_frames, ignore_index=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "subgroup_probability_metrics": (
            output_dir / "real_data_validation_subgroup_probability_metrics.csv"
        ),
        "independent_challenger_coefficients": (
            output_dir / "real_data_validation_independent_logistic_coefficients.csv"
        ),
        "independent_challenger_cv_folds": (
            output_dir / "real_data_validation_independent_logistic_grouped_cv_folds.csv"
        ),
        "grouped_permutation_importance": (
            output_dir / "real_data_validation_grouped_permutation_importance.csv"
        ),
        "partial_dependence": output_dir / "real_data_validation_partial_dependence.csv",
        "repayment_direction_challenges": (
            output_dir / "real_data_validation_repayment_direction_challenges.csv"
        ),
        "monetary_input_sensitivity": (
            output_dir / "real_data_validation_monetary_input_sensitivity.csv"
        ),
        "independent_challenger_metrics": (
            output_dir / "real_data_validation_independent_logistic_challenger.json"
        ),
        "feature_challenge_metadata": output_dir / "real_data_validation_feature_challenge.json",
    }
    subgroup_metrics.to_csv(outputs["subgroup_probability_metrics"], index=False)
    challenger["coefficients"].to_csv(outputs["independent_challenger_coefficients"], index=False)
    challenger["cv_folds"].to_csv(outputs["independent_challenger_cv_folds"], index=False)
    permutation.to_csv(outputs["grouped_permutation_importance"], index=False)
    partial_dependence.to_csv(outputs["partial_dependence"], index=False)
    repayment_checks.to_csv(outputs["repayment_direction_challenges"], index=False)
    monetary_sensitivity.to_csv(outputs["monetary_input_sensitivity"], index=False)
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
        "training_source_revision": TRAINING_SOURCE_REVISION,
        "training_integration_revision": EXPECTED_TRAINING_INTEGRATION_REVISION,
        "clean_environment_verification": clean_verification,
        "prediction_parity_verified_for_all_candidates": True,
        "diagnostics": {
            "sidecar_ingestion": "completed",
            "raw_review_repeated": False,
            "group_aware_logistic_challenger": {
                "status": "completed",
                "method": "five-fold StratifiedGroupKFold on training duplicate_group_id",
                "validation_labels_used_for_fit": False,
            },
            "fairness": {
                "status": "completed",
                "methods": [
                    "SEX subgroup performance",
                    "MARRIAGE subgroup performance",
                    "AGE bands: under_30, 30_39, 40_49, 50_plus",
                ],
                "confidence": 0.95,
                "bootstrap_resamples": 1000,
                "small_group_warning_n": 100,
                "decision_threshold_metrics": "not_run",
            },
            "sensitivity": {
                "status": "completed_for_monetary_noise_only",
                "missingness": {
                    "status": "blocked",
                    "reason": "Serving missing-value policy is not established.",
                },
            },
            "explainability": {
                "status": "completed",
                "methods": [
                    "grouped permutation importance",
                    "one-way partial dependence",
                    "ordinal repayment-code direction probes",
                ],
            },
            "calibration": "not_run",
            "threshold_sweeps_or_selection": "not_run",
            "champion_selection": "not_run",
            "test_data_or_performance": "not_run",
            "serving_approval": "not_run",
        },
        "missingness_stress_test_run": False,
        "partial_dependence_features": ["LIMIT_BAL", "AGE", "PAY_1"],
        "repayment_direction_features": [f"PAY_{number}" for number in range(1, 7)],
        "interpretation_limitations": [
            (
                "Grouped permutation measures validation discrimination sensitivity, "
                "not causal feature effects."
            ),
            (
                "Partial dependence averages predictions after replacing one feature; "
                "correlated features can make the resulting combinations less representative."
            ),
            (
                "Repayment-direction checks probe ordinal codes only; they do not "
                "interpret them as literal month counts."
            ),
            (
                "Small or unusual feature combinations may be under-represented; "
                "these outputs are challenge signals, not automatic rejection rules."
            ),
        ],
        "training_features_and_labels_used_only_for_independent_logistic_fit": True,
        "validation_features_used_for_feature_explainability": True,
        "validation_labels_used_only_for_diagnostics": True,
        "test_features_labels_predictions_or_metrics_read": False,
        "development_package_imported": False,
        "calibration_fitting_performed": False,
        "threshold_sweeps_or_selection_performed": False,
        "champion_selected": False,
        "serving_approved": False,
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
    parser.add_argument("--verification-artifact-dir", type=Path, required=True)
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
        args.verification_artifact_dir,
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
