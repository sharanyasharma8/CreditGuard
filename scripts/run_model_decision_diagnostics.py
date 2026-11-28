#!/usr/bin/env python3
"""Reproduce registered candidate disposition and validation-only fairness diagnostics."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import log_loss, roc_auc_score
import statsmodels
import xgboost
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from validation.decision_diagnostics import (  # noqa: E402
    CANDIDATES,
    DEFAULT_THRESHOLDS,
    build_sensitive_groupings,
    compare_candidates,
    raw_calibration_diagnostics,
    threshold_fairness_sweep,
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


def verify_runtime() -> dict[str, str]:
    actual = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "joblib": joblib.__version__,
        "statsmodels": statsmodels.__version__,
    }
    expected = {
        "python": "3.11.18",
        "numpy": "2.4.6",
        "pandas": "3.1.1",
        "scikit_learn": "1.9.1",
        "xgboost": "3.2.0",
        "joblib": "1.6.0",
        "statsmodels": "0.14.6",
    }
    require(
            actual == expected,
            f"Artifact-compatible runtime mismatch: actual={actual}, expected={expected}"
    )
    return actual


def load_training_evidence(training: Path) -> tuple[dict[str, Any], pd.DataFrame]:
    provenance_path = training / "reports/training_run_provenance.json"
    cv_path = training / "reports/tables/model_cv_comparison.csv"
    split_manifest = training / "data/processed/split_manifest.json"
    split_indices = training / "data/processed/split_indices.csv"
    require(
            provenance_path.is_file() and cv_path.is_file(),
            "Controlled training provenance/CV output is missing."
    )
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    require(provenance.get("status") == "completed", "Controlled training run was not completed.")
    require(
            provenance.get("test_data_accessed") is False,
            "Training provenance does not attest test isolation."
    )
    require(
            provenance.get("dataset", {}).get("source_dataframe_sha256") == DATASET_SHA256,
            "Dataset hash mismatch."
    )
    require(
            (
            provenance.get("integration", {}).get("model_branch_sha")
            == TRAINING_SOURCE_REVISION
            ),
            "Training source revision mismatch."
    )
    require(
            (
            provenance.get("validation_export", {})
                .get("probabilities_are_raw_and_uncalibrated")
                is True
            ),
            "Validation scores are not attested raw."
    )
    require(
            provenance.get("validation_export", {}).get("calibration_performed") is False,
            "Unexpected calibration in training artifact."
    )
    require(
            (
            provenance.get("validation_export", {})
                .get("selection_or_champion_declared")
                is False
            ),
            "Training artifact already declares a candidate."
    )
    require(sha256(cv_path) == CV_CSV_SHA256, "CV comparison CSV hash mismatch.")
    for path, expected in (
        (split_manifest, SPLIT_MANIFEST_SHA256),
        (split_indices, SPLIT_INDICES_SHA256),
    ):
        require(
                path.is_file() and sha256(path) == expected,
                f"Controlled split file hash mismatch: {path.name}"
        )
    hashes = provenance.get("output_sha256", {})
    require(
            hashes.get("data/processed/split_manifest.json") == SPLIT_MANIFEST_SHA256,
            "Training split manifest provenance hash mismatch."
    )
    cv = pd.read_csv(cv_path).set_index("model_name")
    require(
            set(cv.index) == set(CANDIDATES),
            "CV evidence must contain exactly LR, RF and XGBoost."
    )
    return provenance, cv


def load_validation(
    training: Path,
    data_engineering: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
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
    val = partitions["validation"]
    require(val["row_count"] == 6000, "Expected exactly 6,000 validation records.")
    require(val["feature_columns"] == list(val["X"].columns), "Validation feature schema mismatch.")
    require(
            val["provenance"]["dataset_sha256"] == DATASET_SHA256,
            "Sidecar dataset provenance mismatch."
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
            "Controlled validation labels do not cover sidecar keys."
    )
    require(
            np.array_equal(training_labels.to_numpy(), val["y"].to_numpy()),
            "Controlled training and sidecar validation labels disagree."
    )
    return manifest, val


def compare_models(
    training: Path,
    val: dict[str, Any],
    cv: pd.DataFrame,
    reference_path: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, np.ndarray]]:
    X = val["X"]
    y = val["y"].to_numpy(dtype=np.int8)
    require(len(X) == len(y) == 6000, "Validation feature/label row counts differ.")
    reference = pd.read_csv(reference_path).set_index("candidate")
    require(
            set(reference.index) == set(CANDIDATES),
            "Historical raw validation reference is incomplete."
    )
    cv_metrics: dict[str, dict[str, Any]] = {}
    validation_metrics: dict[str, dict[str, Any]] = {}
    probabilities_by_model: dict[str, np.ndarray] = {}
    for candidate in CANDIDATES:
        model_path = training / "models" / f"{candidate}.joblib"
        manifest_path = training / "models" / f"{candidate}.manifest.json"
        require(
                model_path.is_file() and manifest_path.is_file(),
                f"Missing fitted model: {candidate}"
        )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        require(
                sha256(model_path) == MODEL_SHA256[candidate] == manifest.get("artifact_sha256"),
                f"Model artifact hash mismatch: {candidate}"
        )
        require(manifest.get("model_name") == candidate, f"Model identity mismatch: {candidate}")
        require(
                manifest.get("dataset_sha256") == DATASET_SHA256,
                f"Model dataset provenance mismatch: {candidate}"
        )
        require(
                manifest.get("training_split_sha256") == TRAIN_SPLIT_SHA256,
                f"Model train split mismatch: {candidate}"
        )
        require(
                manifest.get("validation_split_sha256") == VALIDATION_SPLIT_SHA256,
                f"Model validation split mismatch: {candidate}"
        )
        require(
                manifest.get("test_data_accessed") is False,
                f"Model test-data attestation failed: {candidate}"
        )
        require(
                manifest.get("validation_used_for_search") is False,
                f"Validation used for search: {candidate}"
        )
        require(
                manifest.get("feature_names_and_order") == list(X.columns),
                f"Feature order mismatch: {candidate}"
        )
        require(
                manifest.get("sensitive_attributes_excluded") == ["SEX", "MARRIAGE"],
                f"Sensitive attributes are not excluded from model X: {candidate}"
        )
        model = joblib.load(model_path)
        p = np.asarray(model.predict_proba(X)[:, 1], dtype=float)
        require(
                p.shape == (len(y),) and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(),
                f"Invalid raw probabilities: {candidate}"
        )
        probabilities_by_model[candidate] = p
        cv_row = cv.loc[candidate]
        manifest_cv = manifest.get("cross_validation_metrics", {})
        for field in ("cv_log_loss_mean", "cv_log_loss_std", "cv_roc_auc_mean", "cv_roc_auc_std"):
            require(
                    np.isclose(float(cv_row[field]), float(manifest_cv[field]), rtol=0, atol=1e-12),
                    f"CV table/manifest mismatch: {candidate}/{field}"
            )
        cv_metrics[candidate] = {
            "cv_folds": int(cv_row["cv_folds"]),
            "cv_log_loss_mean": float(cv_row["cv_log_loss_mean"]),
            "cv_log_loss_std": float(cv_row["cv_log_loss_std"]),
            "cv_roc_auc_mean": float(cv_row["cv_roc_auc_mean"]),
            "cv_roc_auc_std": float(cv_row["cv_roc_auc_std"]),
        }
        auc = float(roc_auc_score(y, p))
        require(
                np.isclose(auc, float(reference.loc[candidate, "roc_auc"]), rtol=0, atol=1e-8),
                f"Reproduced validation AUC differs from historical raw evidence: {candidate}"
        )
        validation_metrics[candidate] = {
            "validation_roc_auc": auc,
            "validation_log_loss": float(log_loss(y, p, labels=[0, 1])),
            **raw_calibration_diagnostics(y, p),
        }
    return cv_metrics, validation_metrics, probabilities_by_model


def write_outputs(
    output: Path,
    criteria: dict[str, Any],
    val_manifest: dict[str, Any],
    candidate: dict[str, Any],
    fairness_rows: pd.DataFrame,
    fairness_gaps: pd.DataFrame,
    fairness_metadata: dict[str, Any],
    validation_metrics: dict[str, dict[str, Any]],
    runtime: dict[str, str],
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(candidate["candidates"]).to_csv(
        output / "candidate_comparison.csv",
        index=False,
        float_format="%.10g",
    )
    (output / "candidate_comparison.json").write_text(
        json.dumps(json_safe(candidate), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    fairness_rows.to_csv(
        output / "threshold_fairness_validation.csv",
        index=False,
        float_format="%.10g",
    )
    fairness_gaps.to_csv(output / "threshold_fairness_gaps.csv", index=False, float_format="%.10g")
    fairness_json = {
        "metadata": fairness_metadata,
        "subgroup_metrics": fairness_rows.to_dict(orient="records"),
        "maximum_subgroup_gaps": fairness_gaps.to_dict(orient="records"),
    }
    (output / "threshold_fairness_validation.json").write_text(
        json.dumps(json_safe(fairness_json), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    evidence = {
        "status": "completed",
        "scope": "development_candidate_comparison_and_validation_only_fairness_diagnostics",
        "criteria_status": criteria.get("status"),
        "provenance": {
            "training_run_id": TRAINING_RUN_ID,
            "training_artifact_id": TRAINING_ARTIFACT_ID,
            "training_archive_sha256": TRAINING_ARCHIVE_SHA256,
            "training_source_revision": TRAINING_SOURCE_REVISION,
            "data_engineering_run_id": DATA_ENGINEERING_RUN_ID,
            "data_engineering_artifact_id": DATA_ENGINEERING_ARTIFACT_ID,
            "data_engineering_archive_sha256": DATA_ENGINEERING_ARCHIVE_SHA256,
            "data_engineering_source_revision": DATA_ENGINEERING_SOURCE_REVISION,
            "dataset_sha256": DATASET_SHA256,
            "training_split_sha256": TRAIN_SPLIT_SHA256,
            "validation_split_sha256": VALIDATION_SPLIT_SHA256,
            "split_manifest_sha256": SPLIT_MANIFEST_SHA256,
            "split_indices_sha256": SPLIT_INDICES_SHA256,
            "sidecar_manifest_version": val_manifest.get("manifest_version"),
            "validation_rows": fairness_metadata["validation_row_count"],
            "training_validation_labels_match_sidecar": True,
            "final_test_outcomes_read": False,
            "candidate_refit_performed": False,
        },
        "runtime_versions": runtime,
        "candidate_comparison": candidate,
        "validation_metrics": validation_metrics,
        "fairness": fairness_metadata,
        "restrictions": {
            "production_champion_declared": False,
            "calibration_fitted": False,
            "operating_threshold_selected_or_recommended": False,
            "fairness_certification": False,
            "final_test_accessed": False,
        },
    }
    (output / "model_decision_diagnostics.json").write_text(
        json.dumps(json_safe(evidence), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    rule = candidate["registered_rule"]
    lines = [
        "# Development Candidate Selection and Fairness Diagnostics",
        "",
        "**Disposition:** development candidate evidence completed. No production "
        "champion, calibration fit, operating threshold or fairness certification is "
        "declared.",
        "",
        "## Controlled provenance and scope",
        "",
        f"- Controlled fitted-model run/artifact: {TRAINING_RUN_ID} / "
        f"{TRAINING_ARTIFACT_ID}; archive SHA256 {TRAINING_ARCHIVE_SHA256}.",
        f"- Data Engineering sidecar run/artifact: {DATA_ENGINEERING_RUN_ID} / "
        f"{DATA_ENGINEERING_ARTIFACT_ID}; archive SHA256 "
        f"{DATA_ENGINEERING_ARCHIVE_SHA256}.",
        f"- Dataset SHA256: {DATASET_SHA256}. Training and validation membership "
        f"SHA256: {TRAIN_SPLIT_SHA256} / {VALIDATION_SPLIT_SHA256}.",
        f"- Artifact-compatible runtime: {json.dumps(runtime, sort_keys=True)}.",
        "- Models were loaded as fitted; no retraining, refitting, calibration "
        "fitting or test outcome access occurred. Training and Data Engineering "
        "validation labels matched by row key.",
        "- Fairness calculations use validation rows only (6,000 total); test labels, "
        "outcomes, predictions and metrics were not read.",
        "",
        "## Part A — registered development candidate disposition",
        "",
        "The primary training-only CV metric is negative log loss; CV ROC-AUC is also "
        "reported. Candidate disposition follows the registered champion rule without "
        "editing criteria: validation ROC-AUC within 0.005 of the best, raw "
        "validation calibration slope in [0.9, 1.1], then simplicity order.",
        "",
        "| Candidate | CV −log loss (mean ± SD) | CV ROC-AUC (mean ± SD) | Validation "
        "ROC-AUC | Raw calibration intercept | Raw calibration slope | Within 0.005 | "
        "Slope gate |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in candidate["candidates"]:
        lines.append(
            f"| {row['candidate']} | {row['cv_negative_log_loss_mean']:.6f} ± "
            f"{row['cv_log_loss_std']:.6f} | "
            f"{row['cv_roc_auc_mean']:.6f} ± {row['cv_roc_auc_std']:.6f} | "
            f"{row['validation_roc_auc']:.6f} | "
            f"{row['calibration_intercept']:.4f} | {row['calibration_slope']:.4f} | "
            f"{'Yes' if row['within_validation_roc_auc_tolerance'] else 'No'} | "
            f"{'Pass' if row['calibration_slope_pass'] else 'Fail'} |"
        )
    selected = candidate["selected_development_candidate"]
    if selected:
        lines.extend([
            "",
            f"**Development disposition: {selected} is selected under the registered "
            f"rule.** This is not a production champion designation.",
            f"Best validation ROC-AUC: {rule['best_validation_roc_auc']:.6f}; registered "
            f"tolerance floor: {rule['minimum_eligible_validation_roc_auc']:.6f}.",
            f"Within-tolerance candidates: "
            f"{', '.join(candidate['auc_tolerance_candidates'])}. Eligible candidates are "
            f"ordered by {' → '.join(rule['simplicity_order'])}; selected: {selected}.",
            f"CV negative log-loss ranking: "
            f"{' → '.join(candidate['cv_negative_log_loss_ranking'])}. CV ranking is "
            f"reported as registered; it does not override the explicit "
            f"validation-AUC-tolerance and simplicity disposition.",
        ])
    else:
        lines.extend([
            "",
            "**Development disposition: no candidate satisfies the registered rule.** "
            "No substitute was chosen.",
        ])

    lines.extend([
        "",
        "## Part B — threshold-dependent fairness diagnostics",
        "",
        f"- Fixed diagnostic-only threshold grid: "
        f"{', '.join(f'{x:.2f}' for x in fairness_metadata['thresholds'])}. No "
        f"operating threshold was selected or recommended.",
        f"- Sensitive groupings: SEX, MARRIAGE and AGE_BAND. Validation class counts: "
        f"{fairness_metadata['validation_positive_count']:,} positive and "
        f"{fairness_metadata['validation_negative_count']:,} negative.",
        f"- Cluster bootstrap: {fairness_metadata['bootstrap_resamples']:,} "
        f"duplicate-group resamples, seed {fairness_metadata['random_seed']}, "
        f"{fairness_metadata['duplicate_group_count']:,} groups including "
        f"{fairness_metadata['repeated_duplicate_group_count']} repeated groups.",
        "- Subgroup table contains selection rate, TPR, FPR, precision, group n, "
        "positive/negative counts and 95% percentile cluster-bootstrap confidence "
        "intervals. The gaps table contains maximum-minus-minimum subgroup gaps with "
        "corresponding intervals.",
        "- Undefined denominators remain unavailable; subgroup or gap estimates with "
        "small samples, undefined point estimates or fewer than 95% valid bootstrap "
        "replicates are flagged unstable.",
        "",
        "### Largest defined subgroup gaps across the diagnostic grid",
        "",
        "| Model | Grouping | Selection-rate gap | TPR gap | FPR gap | Precision gap |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for (model, grouping), frame in fairness_gaps.groupby(["model", "grouping"], sort=True):
        values = {}
        for metric in ("selection_rate", "true_positive_rate", "false_positive_rate", "precision"):
            subset = frame.loc[frame["metric"] == metric].dropna(subset=["maximum_subgroup_gap"])
            if subset.empty:
                values[metric] = "Unavailable"
            else:
                peak = subset.loc[subset["maximum_subgroup_gap"].idxmax()]
                values[metric] = f"{peak['maximum_subgroup_gap']:.3f} @ {peak['threshold']:.2f}"
        lines.append(
            f"| {model} | {grouping} | {values['selection_rate']} | "
            f"{values['true_positive_rate']} | "
            f"{values['false_positive_rate']} | {values['precision']} |"
        )
    lines.extend([
        "",
        "MARRIAGE category 3 contains 91 validation records and is flagged as "
        "small-sample. Other subgroup rows are flagged when n is below 100 or either "
        "class count is below 20. Threshold-specific precision and gap estimates may "
        "be undefined where no positive predictions occur.",
        "",
        "## Limitations and restrictions",
        "",
        "These descriptive validation-only diagnostics do not constitute fairness "
        "certification, demographic-parity/equalized-odds certification, legal "
        "compliance, or an operating policy recommendation. Cluster bootstrap "
        "reflects the available duplicate-group structure only and does not resolve "
        "population representativeness or other unobserved dependence.",
        "",
        "Raw calibration intercept/slope are diagnostics only; no calibrator or "
        "threshold was fitted. A development candidate is not a production champion. "
        "Final-test access and release/serving approval remain outside this analysis.",
        "",
        "## Reproduction",
        "",
        "Run scripts/run_model_decision_diagnostics.py with the two controlled "
        "artifact roots, output directory reports/decision_diagnostics, 1,000 "
        "resamples and seed 42. The specialist workflow verifies immutable artifact "
        "digests, downloads the artifacts by ID, and runs the same command.",
        "",
    ])
    (output / "MODEL_DECISION_AND_FAIRNESS_REPORT.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-dir", type=Path, default=Path("artifacts/training"))
    parser.add_argument(
        "--data-engineering-dir",
        type=Path,
        default=Path("artifacts/data-engineering")
    )
    parser.add_argument("--criteria", type=Path, default=Path("config/validation_criteria.yaml"))
    parser.add_argument(
        "--reference-performance",
        type=Path,
        default=Path("reports/tables/real_data_validation_performance.csv")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("reports/decision_diagnostics"))
    parser.add_argument("--bootstrap-resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    runtime = verify_runtime()
    training = args.training_dir.resolve()
    data_engineering = args.data_engineering_dir.resolve()
    criteria_path = args.criteria.resolve()
    reference_path = args.reference_performance.resolve()
    output = args.output_dir.resolve()
    for path, label in (
        (training, "controlled training artifact"),
        (data_engineering, "Data Engineering sidecars"),
        (criteria_path, "registered criteria"),
        (reference_path, "historical raw validation reference"),
    ):
        require(path.exists(), f"Missing {label}: {path}")
    criteria = yaml.safe_load(criteria_path.read_text(encoding="utf-8"))
    require(criteria.get("status") == "registered", "Validation criteria are not registered.")
    require(
            criteria.get("registration", {}).get("test_set_used") is False,
            "Criteria registration did not precede test access."
    )
    _, cv = load_training_evidence(training)
    val_manifest, val = load_validation(training, data_engineering)
    cv_metrics, val_metrics, probabilities = compare_models(training, val, cv, reference_path)
    candidate = compare_candidates(criteria, cv_metrics, val_metrics)

    groupings = build_sensitive_groupings(val["sensitive"], val["X"]["AGE"].to_numpy())
    fairness_rows, fairness_gaps, fairness_metadata = threshold_fairness_sweep(
        val["y"].to_numpy(),
        probabilities,
        groupings,
        val["duplicate_group_ids"].astype(str).to_numpy(),
        thresholds=DEFAULT_THRESHOLDS,
        bootstrap_resamples=args.bootstrap_resamples,
        random_seed=args.seed,
    )
    write_outputs(
        output, criteria, val_manifest, candidate, fairness_rows, fairness_gaps,
        fairness_metadata, val_metrics, runtime,
    )
    print(
    f"Candidate disposition: {candidate['development_disposition']} "
    f"({candidate['selected_development_candidate']})"
    )
    print(
    f"Fairness output rows: {len(fairness_rows)} subgroup metrics; "
    f"{len(fairness_gaps)} subgroup-gap rows"
    )
    print(
    f"Validation rows: {fairness_metadata['validation_row_count']}; duplicate "
    f"groups: {fairness_metadata['duplicate_group_count']}"
    )
    print(f"Output directory: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
