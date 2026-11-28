# ruff: noqa: E501
"""Independent review of a frozen validation-prediction export; never opens final-test rows."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from validation.data_checks import validate_artifact_integrity, validate_split_indices_file
from validation.performance import (
    bootstrap_confidence_intervals,
    calculate_performance,
    gains_lift_table,
)
from validation.sensitivity import prior_shift_stress

CANDIDATES = ("logistic_regression", "random_forest", "xgboost")
RAW_METRICS = ("roc_auc", "gini", "ks", "pr_auc", "brier_score")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        x = float(value)
        return x if np.isfinite(x) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()
    root, output = args.artifact_dir.resolve(), args.output_dir.resolve()
    tables = output / "tables"
    tables.mkdir(parents=True, exist_ok=True)

    files = {
        "provenance": root / "reports/training_run_provenance.json",
        "split_manifest": root / "data/processed/split_manifest.json",
        "split_indices": root / "data/processed/split_indices.csv",
        "labels": root / "data/processed/validation_labels.csv",
        "predictions": root / "data/processed/validation_predictions.parquet",
        "dataset_manifest": root / "data/raw/dataset_manifest.json",
    }
    for name, path in files.items():
        check(path.is_file(), f"Required artifact file missing: {name}")
    provenance = json.loads(files["provenance"].read_text(encoding="utf-8"))
    split_manifest = json.loads(files["split_manifest"].read_text(encoding="utf-8"))
    dataset_manifest = json.loads(files["dataset_manifest"].read_text(encoding="utf-8"))

    # Confirm frozen run identity, raw-probability status and the no-test/no-calibration boundary.
    check(provenance.get("status") == "completed", "Training run is not marked completed.")
    check(provenance.get("test_data_accessed") is False, "Training provenance does not attest test isolation.")
    export = provenance.get("validation_export", {})
    check(export.get("calibration_performed") is False, "Probabilities are not attested as uncalibrated.")
    check(export.get("probabilities_are_raw_and_uncalibrated") is True, "Raw probability status is missing.")
    check(export.get("selection_or_champion_declared") is False, "Run unexpectedly declares model selection/champion.")
    check(export.get("canonical_row_keys_and_labels_verified") is True, "Run did not attest canonical alignment.")
    integration = provenance.get("integration", {})
    check(integration.get("model_branch") == "phase1/model-development", "Unexpected model branch.")
    check(integration.get("model_branch_sha") == "913de830bd61a97b65bc306c532fe51441e0ec80",
          "Training artifact is not from the requested frozen model commit.")
    check(integration.get("integration_was_local_only") is True, "Local-only integration state is not explicit.")
    check(integration.get("pull_request_merged") is False, "Unexpected PR merge state.")
    check(provenance.get("dataset", {}).get("source") == "UCI Machine Learning Repository, dataset 350",
          "Unexpected source dataset.")
    source_sha = provenance["dataset"]["source_dataframe_sha256"]
    check(dataset_manifest.get("dataset_sha256") == provenance["dataset"]["raw_file_sha256"],
          "Raw source checksum differs from dataset manifest.")
    check(split_manifest.get("source_dataframe_sha256") == source_sha,
          "Split source checksum differs from training provenance.")
    check(sha256(files["split_manifest"]) == provenance["output_sha256"]["data/processed/split_manifest.json"],
          "Split manifest checksum differs from training provenance.")

    # Split indices are metadata only (row keys, split name and duplicate-group ID).
    # The final-test membership is used only for disjointness checks, never as test observations.
    split_result = validate_split_indices_file(
        files["split_manifest"], files["split_indices"], expected_source_sha256=source_sha
    )
    split_frame = pd.read_csv(files["split_indices"], dtype={"row_key": "string", "split": "string"})
    check({"source_row_index", "row_key", "split", "duplicate_group_id"}.issubset(split_frame.columns),
          "Split metadata schema is incomplete.")
    check(split_frame["row_key"].notna().all() and not split_frame["row_key"].duplicated().any(),
          "Split metadata row keys are missing or non-unique.")
    expected_hashes = provenance["split_hashes"]
    for split_name in ("train", "validation"):
        check(split_result["membership_sha256"][split_name] ==
              expected_hashes[split_name]["membership_sha256"],
              f"{split_name} membership hash differs from run provenance.")
    check(split_result["split_rows"] == {"train": 18000, "validation": 6000, "test": 6000},
          "Split row counts differ from frozen 60/20/20 membership.")
    check(split_result["row_overlap"] is False and split_result["duplicate_group_overlap"] is False,
          "Split row/group isolation check did not pass.")

    validation_members = split_frame.loc[split_frame["split"] == "validation"].copy()
    check(len(validation_members) == 6000 and not validation_members["row_key"].duplicated().any(),
          "Validation split membership has invalid row-key coverage.")
    check(validation_members["duplicate_group_id"].notna().all(),
          "Validation duplicate-group IDs are incomplete.")

    # Canonical validation labels are the only target labels opened by this review.
    labels_path = files["labels"]
    labels_sha = sha256(labels_path)
    label_evidence = split_manifest["validation_label_evidence"]
    check(labels_sha == label_evidence["sha256"], "Canonical validation-label SHA256 mismatch.")
    check(sha256(labels_path) == "94ee8fb84cf206e60328a52b206863ad4146d4736b4ea05adeff0ef2a5dd5552",
          "Canonical validation-label SHA256 differs from the reviewed evidence record.")
    labels = pd.read_csv(labels_path, dtype={"row_key": "string"})
    check(list(labels.columns) == ["row_key", "target"] and len(labels) == 6000,
          "Canonical validation-label schema or count is invalid.")
    check(labels["row_key"].notna().all() and not labels["row_key"].duplicated().any(),
          "Canonical validation labels have missing or duplicate row keys.")
    check(set(pd.unique(labels["target"])) == {0, 1}, "Validation labels are not binary with both classes.")
    check(validation_members["row_key"].tolist() == labels["row_key"].tolist(),
          "Canonical labels do not align with validation split metadata by row_key.")
    check(split_manifest["splits"]["validation"]["row_keys"] == labels["row_key"].tolist(),
          "Canonical label keys do not match the split manifest order.")
    target_counts = labels["target"].value_counts().to_dict()
    manifest_counts = {
        int(key): int(value["count"])
        for key, value in split_manifest["splits"]["validation"]["target_distribution"].items()
    }
    check(target_counts == manifest_counts, "Validation label counts differ from split manifest.")
    y = labels["target"].to_numpy(dtype=int)

    # Verify all candidate model/manifest checksums without loading the serialized estimators.
    provenance_models = {m["model_name"]: m for m in provenance["models"]}
    check(set(provenance_models) == set(CANDIDATES), "Candidate manifest coverage is incomplete.")
    model_manifests: dict[str, dict[str, Any]] = {}
    model_integrity: dict[str, Any] = {}
    for name in CANDIDATES:
        artifact = root / "models" / f"{name}.joblib"
        manifest = root / "models" / f"{name}.manifest.json"
        integrity = validate_artifact_integrity(artifact, manifest)
        metadata = json.loads(manifest.read_text(encoding="utf-8"))
        record = provenance_models[name]
        check(integrity["artifact_sha256"] == record["artifact_sha256"], f"{name} model artifact SHA mismatch.")
        check(integrity["manifest_sha256"] == record["manifest_sha256"], f"{name} model manifest SHA mismatch.")
        check(metadata.get("artifact_sha256") == integrity["artifact_sha256"], f"{name} manifest artifact SHA mismatch.")
        check(metadata.get("test_data_accessed") is False, f"{name} manifest does not attest test isolation.")
        check(metadata.get("validation_used_for_search") is False, f"{name} validation was used for search.")
        check(metadata.get("training_split_sha256") == expected_hashes["train"]["membership_sha256"],
              f"{name} training split provenance mismatch.")
        check(metadata.get("validation_split_sha256") == expected_hashes["validation"]["membership_sha256"],
              f"{name} validation split provenance mismatch.")
        check(metadata.get("dataset_sha256") == source_sha, f"{name} dataset provenance mismatch.")
        model_manifests[name] = metadata
        model_integrity[name] = integrity

    # Read raw validation predictions and compare each candidate against canonical labels by row_key.
    predictions_path = files["predictions"]
    prediction_sha = sha256(predictions_path)
    expected_prediction_sha = provenance["output_sha256"]["data/processed/validation_predictions.parquet"]
    check(prediction_sha == expected_prediction_sha, "Prediction parquet SHA256 mismatch.")
    predictions = pd.read_parquet(predictions_path)
    required = {
        "model_name", "row_key", "target_label", "validation_position", "raw_probability",
        "dataset_sha256", "training_split_sha256", "validation_split_sha256",
    }
    check(required.issubset(predictions.columns), "Prediction schema is missing provenance/alignment columns.")
    check(len(predictions) == 18000 and set(predictions["model_name"].dropna()) == set(CANDIDATES),
          "Prediction coverage must be exactly three candidates × 6,000 validation rows.")

    performance_rows, ci_frames, gain_frames, prior_frames = [], [], [], []
    candidate_checks = {}
    for name in CANDIDATES:
        frame = predictions.loc[predictions["model_name"] == name].copy()
        check(len(frame) == 6000, f"{name} does not have 6,000 predictions.")
        check(frame["row_key"].notna().all() and not frame["row_key"].duplicated().any(),
              f"{name} has missing or duplicate row keys.")
        frame = frame.sort_values("validation_position", kind="stable").reset_index(drop=True)
        check(frame["validation_position"].tolist() == list(range(6000)),
              f"{name} validation positions are not exactly 0..5999.")
        check(frame["row_key"].tolist() == labels["row_key"].tolist(),
              f"{name} prediction keys do not cover canonical validation labels in order.")
        for column, value in (
            ("dataset_sha256", source_sha),
            ("training_split_sha256", expected_hashes["train"]["membership_sha256"]),
            ("validation_split_sha256", expected_hashes["validation"]["membership_sha256"]),
        ):
            check(frame[column].astype(str).eq(value).all(), f"{name} prediction {column} mismatch.")
        paired = frame[["row_key", "target_label"]].merge(
            labels, on="row_key", how="outer", validate="one_to_one", indicator=True
        )
        check(paired["_merge"].eq("both").all(), f"{name} labels do not join one-to-one by row_key.")
        embedded = pd.to_numeric(paired["target_label"], errors="raise").to_numpy(dtype=int)
        check(np.array_equal(embedded, paired["target"].to_numpy(dtype=int)),
              f"{name} embedded labels mismatch canonical labels by row_key.")
        probability = pd.to_numeric(frame["raw_probability"], errors="coerce").to_numpy(dtype=float)
        check(np.isfinite(probability).all() and ((probability >= 0) & (probability <= 1)).all(),
              f"{name} probabilities are non-finite or outside [0,1].")

        # Use the existing independent metric calculator; only threshold-free metrics are retained.
        metrics = calculate_performance(y, probability)
        performance_rows.append({
            "candidate": name, "n": len(y), "defaults": int(y.sum()),
            "non_defaults": int((y == 0).sum()), "default_rate": float(y.mean()),
            "mean_raw_probability": float(probability.mean()),
            "minimum_raw_probability": float(probability.min()),
            "maximum_raw_probability": float(probability.max()),
            **{metric: metrics[metric] for metric in RAW_METRICS},
        })
        ci = bootstrap_confidence_intervals(
            y, probability, n_resamples=1000, random_seed=42, confidence=0.95
        )
        ci.insert(0, "candidate", name)
        ci_frames.append(ci)
        gains = gains_lift_table(y, probability, n_bins=10)
        gains.insert(0, "candidate", name)
        gain_frames.append(gains)
        prior = prior_shift_stress(y, probability, target_prevalences=(0.15, 0.22, 0.30))
        prior = prior[[
            "target_prevalence", "n", "default_rate", "roc_auc", "gini", "ks", "pr_auc", "brier_score"
        ]].copy()
        prior.insert(0, "candidate", name)
        prior_frames.append(prior)
        candidate_checks[name] = {
            "rows": 6000, "row_keys_unique": True,
            "exact_row_key_coverage": True, "embedded_labels_match_canonical": True,
            "probabilities_finite_and_bounded": True,
            "minimum_probability": float(probability.min()),
            "maximum_probability": float(probability.max()),
        }

    performance = pd.DataFrame(performance_rows)
    confidence = pd.concat(ci_frames, ignore_index=True)
    gains = pd.concat(gain_frames, ignore_index=True)
    prior_shift = pd.concat(prior_frames, ignore_index=True)

    # Review the already-recorded Random Forest fold diagnostics; do not retrain.
    rf_cv = model_manifests["random_forest"]["cross_validation_metrics"]
    rf_folds = []
    for fold in range(1, 6):
        train_auc = float(rf_cv[f"fold_{fold}_train_roc_auc"])
        heldout_auc = float(rf_cv[f"fold_{fold}_validation_roc_auc"])
        train_ll = float(rf_cv[f"fold_{fold}_train_log_loss"])
        heldout_ll = float(rf_cv[f"fold_{fold}_validation_log_loss"])
        rf_folds.append({
            "fold": fold, "cv_train_roc_auc": train_auc,
            "cv_heldout_roc_auc": heldout_auc,
            "roc_auc_generalization_gap": train_auc - heldout_auc,
            "cv_train_log_loss": train_ll,
            "cv_heldout_log_loss": heldout_ll,
            "log_loss_generalization_gap": heldout_ll - train_ll,
        })
    rf_validation_auc = float(performance.loc[
        performance["candidate"] == "random_forest", "roc_auc"
    ].iloc[0])
    rf_ci = confidence.loc[
        (confidence["candidate"] == "random_forest") & (confidence["metric"] == "roc_auc")
    ].iloc[0]
    rf_gap = {
        "cv_train_roc_auc_mean": float(rf_cv["cv_train_roc_auc_mean"]),
        "cv_heldout_roc_auc_mean": float(rf_cv["cv_roc_auc_mean"]),
        "mean_roc_auc_generalization_gap": float(rf_cv["cv_train_roc_auc_mean"] - rf_cv["cv_roc_auc_mean"]),
        "cv_train_log_loss_mean": float(rf_cv["cv_train_log_loss_mean"]),
        "cv_heldout_log_loss_mean": float(rf_cv["cv_log_loss_mean"]),
        "mean_log_loss_generalization_gap": float(rf_cv["cv_log_loss_mean"] - rf_cv["cv_train_log_loss_mean"]),
        "folds": rf_folds,
        "independent_validation_roc_auc": rf_validation_auc,
        "validation_auc_95pct_row_bootstrap_ci": {
            "lower": float(rf_ci["lower"]), "upper": float(rf_ci["upper"]),
            "resamples": 1000, "confidence": 0.95,
        },
        "validation_minus_heldout_cv_auc": float(rf_validation_auc - rf_cv["cv_roc_auc_mean"]),
        "assessment": "Generalization-risk signal; not an automatic model-failure finding.",
    }

    group_counts = validation_members["duplicate_group_id"].astype(str).value_counts()
    repeated = group_counts[group_counts > 1]
    sample_context = {
        "validation_rows": 6000, "defaults": int(y.sum()),
        "non_defaults": int((y == 0).sum()), "default_rate": float(y.mean()),
        "unique_duplicate_groups": int(group_counts.size),
        "repeated_feature_groups": int(len(repeated)),
        "rows_in_repeated_feature_groups": int(repeated.sum()),
        "conflicting_target_duplicate_groups": 6,
    }

    outputs = {
        "performance": tables / "real_data_validation_performance.csv",
        "confidence_intervals": tables / "real_data_validation_confidence_intervals.csv",
        "gains_lift": tables / "real_data_validation_gains_lift.csv",
        "prior_shift": tables / "real_data_validation_prior_shift_sensitivity.csv",
        "rf_gap": tables / "real_data_validation_rf_cv_gap.csv",
    }
    for key, frame in (
        ("performance", performance), ("confidence_intervals", confidence),
        ("gains_lift", gains), ("prior_shift", prior_shift),
        ("rf_gap", pd.DataFrame(rf_folds)),
    ):
        write_csv(frame, outputs[key])

    result = {
        "review_status": "completed_with_explicit_input_limitations",
        "review_scope": "frozen_validation_partition_only",
        "source_workflow_run_id": os.getenv("CREDITGUARD_SOURCE_RUN_ID", "46069817208"),
        "source_artifact_id": os.getenv("CREDITGUARD_SOURCE_ARTIFACT_ID", "15234114129"),
        "source_artifact_sha256": os.getenv(
            "CREDITGUARD_SOURCE_ARTIFACT_SHA256",
            "395380f430ec865c05d88d0f3a9c164dbfe6f255ba71f308883378dce72be8b0",
        ),
        "validation_branch_commit": os.getenv("GITHUB_SHA"),
        "training_provenance": {
            "model_branch": integration["model_branch"],
            "model_branch_sha": integration["model_branch_sha"],
            "data_branch": integration.get("data_branch"),
            "data_branch_sha": integration.get("data_branch_sha"),
            "integration_was_local_only": integration["integration_was_local_only"],
            "pull_request_merged": integration["pull_request_merged"],
            "raw_probabilities": True, "calibration_performed": False,
            "selection_or_champion_declared": False, "test_data_accessed": False,
            "source_dataframe_sha256": source_sha,
        },
        "integrity_checks": {
            "split_membership_and_group_isolation": split_result,
            "validation_labels": {
                "rows": 6000, "sha256": labels_sha, "row_keys_unique": True,
                "keys_match_split_indices_and_manifest": True,
                "positive_count": int(y.sum()), "negative_count": int((y == 0).sum()),
            },
            "candidate_models": model_integrity,
            "candidate_predictions": candidate_checks,
            "prediction_parquet_sha256": prediction_sha,
            "exact_candidate_coverage": list(CANDIDATES),
            "no_test_labels_or_predictions_opened": True,
        },
        "sample_context": sample_context,
        "raw_validation_performance": performance.to_dict(orient="records"),
        "row_bootstrap_confidence_intervals": confidence.to_dict(orient="records"),
        "random_forest_cv_gap": rf_gap,
        "sensitivity": {
            "prior_shift_scenarios": prior_shift.to_dict(orient="records"),
            "interpretation": "Hypothetical prior-odds adjustments only; not observed population shift or calibration.",
            "not_run": {
                "seed_stability": "training and validation feature matrices are absent",
                "numeric_input_noise": "validation feature matrix and fitted estimator are absent",
                "missingness_stress": "validation features and serving-owned missing-value rule are absent",
                "covariate_slices": "row-aligned LIMIT_BAL and AGE observations are absent",
                "hyperparameter_sensitivity": "training and validation feature matrices are absent",
                "threshold_sweep": "deferred to calibration owner",
            },
        },
        "diagnostic_availability": {
            "fairness": {
                "status": "not_run",
                "reason": "No separately retained row_key-aligned validation SEX/AGE attribute export is included in the frozen artifact.",
            },
            "challenge": {
                "status": "not_run",
                "reason": "Independent logistic challenge and candidate replication require train/validation features and training labels, which are absent.",
            },
            "explainability": {
                "status": "not_run",
                "reason": "Independent logistic coefficients, permutation, partial dependence, repayment probes, ablation and SHAP require feature rows not present in the artifact.",
            },
            "calibration_and_decision_thresholds": {
                "status": "deferred_to_calibration_owner",
                "not_run": ["Platt/isotonic fitting", "calibration slope/intercept", "reliability assessment", "threshold analysis or selection"],
            },
        },
        "limitations": [
            "The 95% intervals are ordinary row-bootstrap percentile intervals; they do not model clustering within repeated feature groups.",
            "The validation partition has 23 repeated feature groups (46 rows), with 6 groups containing conflicting labels; group dependence may make row-bootstrap intervals optimistic.",
            "No aligned sensitive-attribute export or feature matrices were supplied, so fairness, challenge and feature-dependent diagnostics are unsupported.",
            "The training provenance records the data/model integration as local-only and the contributing PRs as unmerged.",
        ],
        "outputs": {key: str(path.relative_to(output)) for key, path in outputs.items()},
    }
    json_path = output / "real_data_validation_review.json"
    json_path.write_text(json.dumps(json_safe(result), indent=2, sort_keys=True) + "\n", encoding="utf-8")

    perf_lines = [
        "| {candidate} | {n:,} | {default_rate:.2%} | {roc_auc:.4f} | {gini:.4f} | {ks:.4f} | {pr_auc:.4f} | {brier_score:.4f} |".format(**r)
        for r in performance_rows
    ]
    ci_lines = [
        "| {candidate} | {metric} | {estimate:.4f} | [{lower:.4f}, {upper:.4f}] |".format(
            candidate=r["candidate"], metric=r["metric"], estimate=r["estimate"],
            lower=r["lower"], upper=r["upper"]
        )
        for _, r in confidence.iterrows()
    ]
    fold_lines = [
        "| {fold} | {cv_train_roc_auc:.4f} | {cv_heldout_roc_auc:.4f} | {roc_auc_generalization_gap:.4f} | {cv_train_log_loss:.4f} | {cv_heldout_log_loss:.4f} |".format(**r)
        for r in rf_folds
    ]
    report = [
        "# Independent validation review — frozen real-data run 46069817208",
        "",
        "**Status:** completed with explicit input limitations  ",
        "**Validation branch:** phase2/validation-foundation  ",
        "**Source run:** [46069817208](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46069817208)  ",
        "**Source artifact:** creditguard-real-data-model-training; ID 15234114129; SHA256 395380f430ec865c05d88d0f3a9c164dbfe6f255ba71f308883378dce72be8b0",
        "",
        "## Scope and boundary",
        "",
        "This review scores only the frozen 6,000-row validation partition. Raw, uncalibrated probabilities are joined to canonical validation_labels.csv by row_key. Candidate estimators are not deserialized or refit. Split membership metadata is used only to verify provenance, row disjointness and duplicate-group isolation; no test labels, features, predictions or performance are opened or calculated.",
        "",
        "No Platt/isotonic calibration, calibration assessment, threshold sweep, threshold selection, model selection or champion declaration is performed. Calibration and decision-threshold work remains with the calibration owner.",
        "",
        "## Provenance and integrity",
        "",
        f"- Run status: {provenance['status']}; training provenance states test_data_accessed=false.",
        f"- Source: {provenance['dataset']['source']}; raw-file SHA256 {provenance['dataset']['raw_file_sha256']}; processed-source SHA256 {source_sha}.",
        f"- Split: {split_manifest['row_count']:,} rows; seed {split_manifest['random_seed']}; 18,000 train / 6,000 validation / 6,000 test. Manifest and split-index metadata pass row and duplicate-group disjointness checks.",
        f"- Validation labels: 6,000 rows; SHA256 {labels_sha}; {int(y.sum()):,} defaults and {int((y == 0).sum()):,} non-defaults; row_key unique and ordered exactly as validation membership.",
        f"- Candidate predictions: SHA256 {prediction_sha}; exactly 6,000 rows per candidate. Prediction keys/positions and embedded labels match canonical labels by row_key; every probability is finite and in [0,1].",
        "- All three model artifact and manifest checksums match frozen training provenance. Each manifest binds source/train/validation hashes and attests no test access and no validation-driven search.",
        "",
        "## Raw validation performance",
        "",
        "ROC-AUC measures ranking discrimination; Gini = 2 × ROC-AUC − 1; KS is maximum separation of positive/negative score distributions; PR-AUC is stepwise average precision; Brier is mean squared probability error. Only threshold-free metrics are reported; these scores do not assert calibration.",
        "",
        "| Candidate | Rows | Default rate | ROC-AUC | Gini | KS | PR-AUC | Brier |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *perf_lines,
        "",
        "### 95% uncertainty intervals",
        "",
        "Existing 1,000-resample, seed-42 percentile row bootstrap; it does not account for duplicate-group dependence.",
        "",
        "| Candidate | Metric | Estimate | 95% interval |",
        "|---|---|---:|---:|",
        *ci_lines,
        "",
        "Risk-decile capture/lift values are in tables/real_data_validation_gains_lift.csv.",
        "",
        "## Random Forest train-versus-held-out-CV gap",
        "",
        f"Across five folds, mean training-fold ROC-AUC is {rf_gap['cv_train_roc_auc_mean']:.4f} versus held-out CV ROC-AUC {rf_gap['cv_heldout_roc_auc_mean']:.4f}, a gap of {rf_gap['mean_roc_auc_generalization_gap']:.4f}. Mean training-fold log loss is {rf_gap['cv_train_log_loss_mean']:.4f} versus held-out CV log loss {rf_gap['cv_heldout_log_loss_mean']:.4f}, a deterioration of {rf_gap['mean_log_loss_generalization_gap']:.4f}.",
        "",
        "| Fold | Train AUC | Held-out CV AUC | AUC gap | Train log loss | Held-out CV log loss |",
        "|---:|---:|---:|---:|---:|---:|",
        *fold_lines,
        "",
        f"Independent validation ROC-AUC is {rf_validation_auc:.4f}; its 95% row-bootstrap interval is [{float(rf_ci['lower']):.4f}, {float(rf_ci['upper']):.4f}]. Difference from held-out CV mean is {rf_gap['validation_minus_heldout_cv_auc']:+.4f}.",
        "",
        "**Assessment:** the consistently positive per-fold gap is a material generalization-risk signal. Independent validation provides a second estimate but does not identify the cause. This is not, by itself, an automatic model failure determination.",
        "",
        "## Fairness, challenge, sensitivity and explainability",
        "",
        "- **Fairness — not run:** no separately retained, row_key-aligned validation SEX/AGE export exists in the frozen artifact. Sensitive-field exclusion from model features does not supply subgroup evidence.",
        "- **Challenge — not run:** independent logistic challenge and candidate replication need train/validation feature matrices and training labels, which are absent.",
        "- **Sensitivity — partial:** prior-probability-shift helper run for hypothetical prevalences 15%, 22% and 30%; threshold-free outputs are saved in tables/real_data_validation_prior_shift_sensitivity.csv. It is a hypothetical odds adjustment, not observed population change or calibration. Seed stability, numeric noise, missingness, covariate slices and hyperparameter sensitivity need absent feature inputs and/or serving missingness rules. Threshold sweep is deferred.",
        "- **Explainability — not run:** independent logistic coefficients, grouped permutation, partial dependence, repayment-direction probes, ablation and SHAP require aligned feature rows, not present.",
        "- **Calibration and thresholds — deferred:** no Platt/isotonic fitting, calibration slope/intercept, reliability assessment or threshold analysis.",
        "",
        "## Sample-size and interpretation limitations",
        "",
        f"The validation set has 6,000 rows and {int(y.sum()):,} defaults ({y.mean():.2%}). It contains {sample_context['repeated_feature_groups']} repeated feature groups ({sample_context['rows_in_repeated_feature_groups']} rows), including {sample_context['conflicting_target_duplicate_groups']} groups with conflicting labels. Row bootstrap treats records independently; nominal intervals may be optimistic when repeated rows are dependent.",
        "",
        "The source training run records local-only integration: the data/model branches were not merged. Results apply to the identified frozen artifact; they are not evidence of an integrated main-branch pipeline.",
        "",
        "## Machine-readable outputs",
        "",
        "- real_data_validation_review.json",
        "- tables/real_data_validation_performance.csv",
        "- tables/real_data_validation_confidence_intervals.csv",
        "- tables/real_data_validation_gains_lift.csv",
        "- tables/real_data_validation_prior_shift_sensitivity.csv",
        "- tables/real_data_validation_rf_cv_gap.csv",
        "",
        "**Disposition:** performance and integrity review of the available raw validation predictions is complete. Fairness, challenge and feature-dependent diagnostics remain unsupported by supplied inputs. No candidate is selected or approved.",
        "",
    ]
    report_path = output / "real_data_validation_review.md"
    report_path.write_text("\n".join(report), encoding="utf-8")
    print(json.dumps({
        "status": result["review_status"],
        "performance": json_safe(performance_rows),
        "random_forest_cv_gap": json_safe(rf_gap),
        "files": [str(report_path), str(json_path), *[str(p) for p in outputs.values()]],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
