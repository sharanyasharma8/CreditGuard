"""Fail-closed tests for the model-risk report evidence contract.

Fixtures are synthetic contract records only. They contain no row-level data,
model outputs or final-test evidence. Production report values are sourced from
reports/validation_evidence_bundle.zip, never from these fixtures.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[2]
BUILDER = ROOT / "scripts" / "build_validation_report.py"
DATASET_SHA = "e0950b3b66ead082139f09b01deddf92900bcd0486562bfe01f06cf9a88162f2"
TRAINING_SHA = "8c55a6120edb20ba06135f20638a72c38d00097556d7d33601daa3e2d4074449"
DATA_SHA = "16d5becb2cd61f3465dab719b6f45b59d2d775a78df8a990660045aa615b33ca"
CANDIDATE_SHA = "1065b32515e778fc987f69b1cf244a32e31f122e980f22ce26896a28852fdacd"
VALIDATION_SHA = "0a186f4bb835d83520bc4e75598d2f7357021c26c9775f51561c3b20d0d29c42"
GROUP_SHA = "1939bea8608d9ba5c251e7db02e26995fe64b7392a29f2b96215dc444ba3901b"
MISSING_SHA = "3cf752bb0ca26a6483cb4e6479a5174d03d1085af7fe1193083652dfd61c667a"
SERVING_SHA = "c9efc341a9fc1eff8c016447e23b7bfb9394c863dd78d55f46cd3cee1f00d4d2"
RELEASE_SHA = "5d4e37ac82b4b46651bd14ad5b9a340d0139b0f1"
TRAIN_SPLIT_SHA = "cd6ce7af97867230e4e6754a2f422ceaa44785642c867deb66911056fb61d5b8"
VAL_SPLIT_SHA = "c45be8fe273c8d300d2d454a888b8a53cd285302b464ef3eb7bc7b1be2116b1b"
SPLIT_MANIFEST_SHA = "da8600ee1cb741323e342bc4ec47f5662c86ee6435de642e2f08742f85969d2e"
SPLIT_INDICES_SHA = "c91211d7418dd19a5e54c0161a89abf3913035fb960a51b47142f4fb33a2e103"
CANONICAL_RAW_SHA = "30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933"
DATA_REVISION = "43f4895873ca1b6ca95ab47284f4bdd6e82267a7"
SERVING_REVISION = "fd1a4e2bf20e3812548be53c1725be7b42b1404b"
CANDIDATE_CURRENT_HEAD = "0a9186650086400cbe7946d0ae972d5fdae4cc89"
CANDIDATE_PRIOR_HEAD = "293da8532cb4dd7679486679fddca5f025b966ab"

REQUIRED = [
    "training/training_run_provenance.json", "training/model_cv_comparison.csv",
    "training/split_manifest.json", "data/data_quality_summary.json",
    "data/validation_sidecar_manifest.json", "validation/feature_challenge.json",
    "validation/grouped_permutation_importance.csv", "validation/partial_dependence.csv",
    "validation/repayment_direction_challenges.csv",
    "validation/subgroup_probability_metrics.csv", "validation/group_type_challenge.json",
    "validation/group_type_metrics.csv", "validation/monetary_input_sensitivity.csv",
    "group_bootstrap/real_data_validation_group_bootstrap.json",
    "group_bootstrap/real_data_validation_group_bootstrap.csv",
    "group_bootstrap/real_data_validation_group_vs_row_bootstrap.csv",
    "decision_preliminary/candidate_comparison.json",
    "decision_preliminary/model_decision_diagnostics.json",
    "decision_preliminary/threshold_fairness_gaps_prior_head.csv",
    "missingness/missingness_stress.json", "serving/synthetic_load.json",
    "governance/validation_criteria.yaml", "governance/trusted_supervisor_keys.json",
    "governance/monitoring_thresholds.yaml",
]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(root: Path, relative: str, value: dict) -> None:
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def make_evidence(root: Path) -> None:
    """Create a minimal, internally consistent synthetic evidence contract."""
    split = {
        "source_dataframe_sha256": DATASET_SHA,
        "row_count": 30000,
        "splits": {
            "train": {"membership_sha256": TRAIN_SPLIT_SHA},
            "validation": {"membership_sha256": VAL_SPLIT_SHA},
        },
    }
    write_json(root, "training/split_manifest.json", split)
    write_json(
        root,
        "training/training_run_provenance.json",
        {
            "status": "completed",
            "test_data_accessed": False,
            "dataset": {
                "source_dataframe_sha256": DATASET_SHA,
                "raw_file_sha256": CANONICAL_RAW_SHA,
            },
            "output_sha256": {
                "data/processed/split_manifest.json": digest(
                    root / "training/split_manifest.json"
                )
            },
        },
    )
    write_json(root, "data/data_quality_summary.json", {
        "source": {"dataset_sha256": DATASET_SHA}, "dataset": {"rows": 30000},
    })
    write_json(root, "data/validation_sidecar_manifest.json", {
        "source_dataset_sha256": DATASET_SHA, "source_revision": DATA_REVISION,
        "feature_schema": {"column_count": 21},
        "partitions": {"validation": {"row_count": 6000}},
        "alignment_checks": {
            "features_labels_sensitive_attributes_groups_aligned_by_row_key": True,
            "row_keys_unique_within_each_partition": True,
        },
        "security_boundary": {
            "test_data_exported": False, "test_rows_written": False,
            "test_features_written": False, "test_labels_written": False,
        },
    })
    write_json(root, "validation/feature_challenge.json", {
        "dataset_sha256": DATASET_SHA, "training_artifact_id": 15260620104,
        "data_engineering_artifact_id": 15264840781,
        "training_split_sha256": TRAIN_SPLIT_SHA, "validation_split_sha256": VAL_SPLIT_SHA,
        "test_features_labels_predictions_or_metrics_read": False,
        "calibration_fitting_performed": False, "model_retraining_performed": False,
        "prediction_parity_verified_for_all_candidates": True,
        "clean_environment_verification": {
            "status": "verified", "workflow_run_id": 46186557552,
            "training_artifact_sha256": TRAINING_SHA,
        },
        "sidecar_source_revision": DATA_REVISION,
    })
    prediction_sha = "793af16d422e81891cfd3ac7ec9c85a12f26bb9a2b6cfd36f170fb7857a0c1d8"
    labels_sha = "94ee8fb84cf206e60328a52b206863ad4146d4736b4ea05adeff0ef2a5dd5552"
    write_json(root, "group_bootstrap/real_data_validation_group_bootstrap.json", {
        "status": "completed", "inputs": {
            "dataset_sha256": DATASET_SHA, "training_split_sha256": TRAIN_SPLIT_SHA,
            "validation_split_sha256": VAL_SPLIT_SHA, "validation_rows": 6000,
            "validation_group_count": 5977, "prediction_parquet_sha256": prediction_sha,
            "validation_label_sha256": labels_sha,
            "validation_split_manifest_sha256": SPLIT_MANIFEST_SHA,
            "validation_split_indices_sha256": SPLIT_INDICES_SHA,
        },
        "test_labels_features_predictions_or_metrics_read": False,
    })
    write_json(root, "validation/group_type_challenge.json", {
        "test_labels_predictions_features_or_metrics_read": False,
        "validation_prediction_sha256": prediction_sha, "validation_label_sha256": labels_sha,
        "source_training_artifact_id": 15260620104, "source_data_artifact_id": 15264840781,
        "split_manifest_sha256": SPLIT_MANIFEST_SHA, "split_indices_sha256": SPLIT_INDICES_SHA,
    })
    write_json(root, "decision_preliminary/candidate_comparison.json", {
        "status": "completed", "production_champion_declared": False,
        "selected_development_candidate": "random_forest",
        "threshold_selected_or_recommended": False,
    })
    write_json(root, "decision_preliminary/model_decision_diagnostics.json", {
        "provenance": {
            "training_artifact_id": 15260620104, "data_engineering_artifact_id": 15264840781,
            "dataset_sha256": DATASET_SHA, "training_split_sha256": TRAIN_SPLIT_SHA,
            "validation_split_sha256": VAL_SPLIT_SHA,
            "final_test_outcomes_read": False, "candidate_refit_performed": False,
        },
        "candidate_comparison": {"selected_development_candidate": "random_forest"},
    })
    write_json(root, "missingness/missingness_stress.json", {
        "serving_policy": {
            "missing_or_invalid_feature_behavior": "reject_input",
            "imputation_applied": False,
        },
        "serving_contract_review": {"branch_head": SERVING_REVISION},
        "release_base_sha": "d34845259f0f356c250f0e87843ae93997a20446",
        "data_boundary": {"final_test_accessed": False}, "predictive_robustness_claim": False,
    })
    write_json(root, "serving/synthetic_load.json", {
        "production_slo_claim": False, "workload": "synthetic in-process FastAPI TestClient",
        "error_count": 0, "requests": 160,
    })
    csv_headers = {
        "training/model_cv_comparison.csv": (
            "model_name,metric,value\\nmodel,cv_auc,0.7\\n"
        ),
        "validation/grouped_permutation_importance.csv": (
            "candidate,feature_group,importance_mean,importance_std\\n"
            "model,repayment,0.1,0.01\\n"
        ),
        "validation/partial_dependence.csv": (
            "feature,grid_value,predicted_probability\\nAGE,40,0.2\\n"
        ),
        "validation/repayment_direction_challenges.csv": (
            "candidate,directional_violation\\nmodel,false\\n"
        ),
        "validation/subgroup_probability_metrics.csv": (
            "candidate,grouping,group,sample_size,roc_auc,brier_score,"
            "small_sample_warning\\nmodel,SEX,1,100,0.7,0.2,false\\n"
        ),
        "validation/group_type_metrics.csv": (
            "candidate,group_type,roc_auc,brier_score\\nmodel,singleton,0.7,0.2\\n"
        ),
        "validation/monetary_input_sensitivity.csv": (
            "candidate,noise_5_percent,noise_10_percent\\nmodel,0,0\\n"
        ),
        "group_bootstrap/real_data_validation_group_bootstrap.csv": "\\n".join(
            [
                "candidate,metric,estimate,lower,upper",
                "model,roc_auc,0.7,0.6,0.8",
                "",
            ]
        ),
        "group_bootstrap/real_data_validation_group_vs_row_bootstrap.csv": (
            "candidate,metric,estimate,lower,upper\\nmodel,roc_auc,0.7,0.6,0.8\\n"
        ),
        "decision_preliminary/threshold_fairness_gaps_prior_head.csv": (
            "model,grouping,metric,gap\\nmodel,SEX,TPR,0.1\\n"
        ),
    }
    for rel, content in csv_headers.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    (root / "governance").mkdir(parents=True, exist_ok=True)
    (root / "governance/validation_criteria.yaml").write_text(
        (
            "status: registered\n"
            "acceptance:\n"
            "  minimum_test_roc_auc: null\n"
            "  maximum_train_test_auc_gap: null\n"
            "  maximum_subgroup_tpr_gap: null\n"
        ),
        encoding="utf-8",
    )
    (root / "governance/trusted_supervisor_keys.json").write_text(
        '{"schema_version":1,"trusted_supervisor_keys":[]}\n', encoding="utf-8"
    )
    (root / "governance/monitoring_thresholds.yaml").write_text(
        "status: provisional\n",
        encoding="utf-8",
    )

    files = {rel: digest(root / rel) for rel in REQUIRED}
    manifest = {
        "schema_version": 1,
        "release": {"branch": "release/creditguard-integrated", "head_sha": RELEASE_SHA},
        "files": files,
        "upstream_artifacts": {
            "training": {"archive_sha256": TRAINING_SHA, "artifact_id": 15260620104},
            "data_engineering": {
                "archive_sha256": DATA_SHA, "artifact_id": 15264840781,
                "source_revision": DATA_REVISION,
            },
            "candidate_decision": {
                "archive_sha256": CANDIDATE_SHA, "source_revision": CANDIDATE_PRIOR_HEAD,
            },
            "validation_extension": {"archive_sha256": VALIDATION_SHA},
            "group_bootstrap": {"archive_sha256": GROUP_SHA},
            "missingness": {"archive_sha256": MISSING_SHA},
            "serving_load": {"archive_sha256": SERVING_SHA},
        },
        "integrations": {
            "account4_serving": {"tested_head_sha": SERVING_REVISION},
            "account5_candidate_fairness": {
                "latest_head_sha": CANDIDATE_CURRENT_HEAD, "merged": False,
                "latest_workflow_conclusion": "failure",
                "prior_output_disposition": "preliminary prior-head evidence only",
            },
        },
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def command(evidence: Path, output: Path | None = None) -> subprocess.CompletedProcess[str]:
    args = [
        sys.executable,
        str(BUILDER),
        "--evidence-root",
        str(evidence),
        "--check-only",
    ]
    if output is not None:
        args = [
            sys.executable,
            str(BUILDER),
            "--evidence-root",
            str(evidence),
            "--output-root",
            str(output),
        ]
    return subprocess.run(args, cwd=ROOT, text=True, capture_output=True, check=False)


class ValidationReportBuilderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="creditguard-report-test-")
        self.root = Path(self.temp.name)
        self.evidence = self.root / "evidence"
        make_evidence(self.evidence)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_clean_evidence_contract_passes(self) -> None:
        result = command(self.evidence)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("24 files", result.stdout)
        self.assertIn(RELEASE_SHA, result.stdout)

    def test_evidence_zip_contract_passes(self) -> None:
        archive_path = self.root / "evidence.zip"
        with ZipFile(archive_path, "w", ZIP_DEFLATED) as archive:
            for path in self.evidence.rglob("*"):
                if path.is_file():
                    archive.write(path, path.relative_to(self.evidence).as_posix())
        result = command(archive_path)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("24 files", result.stdout)

    def test_evidence_zip_rejects_path_traversal(self) -> None:
        archive_path = self.root / "unsafe.zip"
        with ZipFile(archive_path, "w", ZIP_DEFLATED) as archive:
            archive.writestr("../outside.txt", "must not extract")
            archive.writestr("manifest.json", "{}")
        result = command(archive_path)
        self.assertEqual(result.returncode, 2)
        self.assertIn("Unsafe path", result.stderr)
        self.assertFalse((self.root / "outside.txt").exists())

    def test_missing_required_evidence_fails_closed(self) -> None:
        target = self.evidence / "training/training_run_provenance.json"
        target.unlink()
        result = command(self.evidence)
        self.assertEqual(result.returncode, 2)
        self.assertIn("Manifest-listed evidence file is absent", result.stderr)

    def test_changed_file_hash_fails_closed(self) -> None:
        target = self.evidence / "training/model_cv_comparison.csv"
        target.write_text(target.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        result = command(self.evidence)
        self.assertEqual(result.returncode, 2)
        self.assertIn("Evidence hash mismatch", result.stderr)

    def test_different_release_sha_fails_closed(self) -> None:
        manifest_path = self.evidence / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["release"]["head_sha"] = "0" * 40
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        result = command(self.evidence)
        self.assertEqual(result.returncode, 2)
        self.assertIn("different release SHA", result.stderr)

    def test_mismatched_dataset_provenance_fails_after_hash_reconciliation(self) -> None:
        target = self.evidence / "data/validation_sidecar_manifest.json"
        payload = json.loads(target.read_text(encoding="utf-8"))
        payload["source_dataset_sha256"] = "f" * 64
        target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        manifest_path = self.evidence / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["files"]["data/validation_sidecar_manifest.json"] = digest(target)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        result = command(self.evidence)
        self.assertEqual(result.returncode, 2)
        self.assertIn("bound to another dataset", result.stderr)

    def test_invalid_evidence_does_not_replace_existing_report(self) -> None:
        target = self.evidence / "training/split_manifest.json"
        target.unlink()
        output = self.root / "output"
        reports = output / "reports"
        reports.mkdir(parents=True)
        sentinel = reports / "validation_report.md"
        sentinel.write_text("DO NOT REUSE OR OVERWRITE\n", encoding="utf-8")
        result = command(self.evidence, output)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "DO NOT REUSE OR OVERWRITE\n")
        self.assertFalse((reports / "validation_report.pdf").exists())


if __name__ == "__main__":
    unittest.main()
