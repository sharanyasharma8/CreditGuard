from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import subprocess
from pathlib import Path

import pytest

from scripts.build_validation_report import ReportBuildError, build_report


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_csv(path: Path, header: list[str], row: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerow(row)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fixture(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "--quiet"], cwd=root, check=True)
    subprocess.run(
        ["git", "config", "user.name", "CreditGuard test"],
        cwd=root,
        check=True,
    )
    subprocess.run(
        ["git", "config", "user.email", "creditguard-test@example.invalid"],
        cwd=root,
        check=True,
    )
    (root / ".fixture-root").write_text("test fixture\\n", encoding="utf-8")
    subprocess.run(["git", "add", ".fixture-root"], cwd=root, check=True)
    subprocess.run(
        ["git", "commit", "--quiet", "-m", "test fixture"],
        cwd=root,
        check=True,
    )
    evidence = root / "reports/validation"
    core = evidence / "core"
    core_evidence = core / "evidence"
    challenge = evidence / "conceptual_challenge"
    fairness = evidence / "fairness"
    root.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "--quiet"], cwd=root, check=True)
    subprocess.run(
        ["git", "config", "user.name", "CreditGuard test"],
        cwd=root,
        check=True,
    )
    subprocess.run(
        ["git", "config", "user.email", "creditguard-test@example.invalid"],
        cwd=root,
        check=True,
    )
    (root / ".gitkeep").write_text("fixture\n", encoding="utf-8")
    subprocess.run(["git", "add", ".gitkeep"], cwd=root, check=True)
    subprocess.run(
        ["git", "commit", "--quiet", "-m", "test fixture"],
        cwd=root,
        check=True,
    )
    source_revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()
    dataset_sha256 = "a" * 64
    training_split_sha256 = "b" * 64
    validation_split_sha256 = "c" * 64
    sidecar_manifest = {
        "manifest_version": 1,
        "source_revision": source_revision,
        "source_dataset_sha256": dataset_sha256,
        "partitions": {
            "train": {
                "source_index_membership_sha256": training_split_sha256,
            },
            "validation": {
                "source_index_membership_sha256": validation_split_sha256,
            },
        },
    }
    sidecar_path = (
        root / "data/processed/validation_sidecars/validation_sidecar_manifest.json"
    )
    _write_json(sidecar_path, sidecar_manifest)
    relative_sidecar_path = Path(
        os.path.relpath(sidecar_path, core)
    ).as_posix()
    _write_json(core / "manifest.json", {
        "schema_version": 1,
        "source_revision": source_revision,
        "sidecar_manifest": {
            "path": relative_sidecar_path,
            "sha256": _sha(sidecar_path),
        },
    })
    _write_json(core_evidence / "validation_summary.json", {
        "status": "completed",
        "validation_source_revision": source_revision,
        "source_dataset_sha256": dataset_sha256,
        "validation_rows": 80,
        "test_data_loaded": False,
        "candidate_selection_performed": False,
        "production_champion_selected": False,
        "calibrator_fitted": False,
        "operating_threshold_changed": False,
        "registered_criteria": {"criteria_applied_to_select_candidate": False},
    })
    _write_json(core_evidence / "validation_checks.json", {
        "status": "PASS",
        "test_data_loaded": False,
        "test_data_accessed": False,
        "checks": [{"name": "final_test_data_access", "status": "NOT_ACCESSED"}],
    })
    _write_json(core_evidence / "data_quality_checks.json", {
        "test_data_loaded": False,
        "train": {"rows": 120},
        "validation": {"rows": 80},
    })
    _write_csv(core_evidence / "candidate_metrics.csv",
        ["candidate_id", "roc_auc", "pr_auc", "brier_score", "log_loss"],
        ["random_forest", "0.78", "0.42", "0.17", "0.43"])
    _write_csv(core_evidence / "calibration_diagnostics.csv",
        ["candidate_id", "calibration_intercept", "calibration_slope", "converged"],
        ["random_forest", "-0.01", "1.01", "True"])
    _write_csv(core_evidence / "candidate_comparisons.csv",
        ["candidate_a", "candidate_b", "delta_roc_auc"],
        ["random_forest", "xgboost", "-0.005"])
    output_names = [
        "validation_summary.json",
        "validation_checks.json",
        "data_quality_checks.json",
        "candidate_metrics.csv",
        "calibration_diagnostics.csv",
        "candidate_comparisons.csv",
    ]
    _write_json(core_evidence / "provenance.json", {
        "test_data_loaded": False,
        "validation_source_revision": source_revision,
        "input_manifest": {
            "path": "manifest.json",
            "sha256": _sha(core / "manifest.json"),
        },
        "sidecar_manifest": {
            "path": sidecar_path.name,
            "sha256": _sha(sidecar_path),
        },
        "evidence_outputs": {name: _sha(core_evidence / name) for name in output_names},
    })

    challenge_file = challenge / "tables/findings_register.csv"
    _write_csv(challenge_file, ["finding_id", "status"], ["CH-01", "observed"])
    _write_json(challenge / "summary.json", {
        "status": "completed_with_limitations",
        "test_data_used": False,
        "source_revision": source_revision,
        "output_files": ["tables/findings_register.csv"],
        "baseline_validation_metrics": [{"model": "random_forest", "roc_auc": 0.78}],
        "feature_ablation": [{"feature_group": "repayment", "auc_drop": 0.04}],
        "repayment_direction_summary": [{"feature": "PAY_0", "violations": 1}],
        "shap": {"status": "available"},
    })
    _write_json(challenge / "evidence_manifest.json", {
        "schema_version": 1,
        "files": {"tables/findings_register.csv": {
            "sha256": _sha(challenge_file),
            "size_bytes": challenge_file.stat().st_size,
        }},
    })
    evidence_manifest_sha256 = _sha(challenge / "evidence_manifest.json")
    challenge_summary = json.loads(
        (challenge / "summary.json").read_text(encoding="utf-8")
    )
    challenge_summary["evidence_manifest_sha256"] = evidence_manifest_sha256
    _write_json(challenge / "summary.json", challenge_summary)
    _write_json(challenge / "provenance.json", {
        "source_revision": source_revision,
        "dataset_sha256": dataset_sha256,
        "sidecars": {"manifest": sidecar_manifest},
        "evidence_manifest_sha256": evidence_manifest_sha256,
        "execution_boundary": {
            "test_data_opened": False,
            "test_labels_opened": False,
            "test_predictions_opened": False,
            "validation_prediction_parquet_opened": False,
        }
    })

    _write_json(fairness / "candidate_comparison.json", {
        "selected_development_candidate": "random_forest",
        "development_disposition": "eligible_under_registered_rule",
    })
    _write_json(fairness / "findings.json", {"findings": [{"id": "FR-01"}]})
    _write_json(fairness / "summary.json", {
        "status": "completed",
        "candidate_disposition": "random_forest",
        "threshold_count": 17,
        "subgroup_metric_rows": 60,
        "subgroup_gap_rows": 18,
        "subgroup_risk_profile_rows": 18,
        "subgroup_calibration_rows": 18,
        "groupings": ["SEX", "AGE_BAND", "MARRIAGE"],
        "final_test_accessed": False,
        "production_champion_declared": False,
        "fairness_certification": False,
    })
    _write_csv(fairness / "threshold_fairness_validation.csv",
        ["grouping", "group", "selection_rate"], ["SEX", "1", "0.31"])
    _write_csv(fairness / "subgroup_risk_profiles.csv",
        ["grouping", "group", "n"], ["SEX", "1", "40"])
    _write_csv(fairness / "subgroup_calibration_assessment.csv",
        ["grouping", "group", "n"], ["SEX", "1", "40"])
    fairness_files = [
        "candidate_comparison.json", "findings.json", "summary.json",
        "threshold_fairness_validation.csv", "subgroup_risk_profiles.csv",
        "subgroup_calibration_assessment.csv",
    ]
    output_hashes = {
        f"reports/validation/fairness/{name}": _sha(fairness / name)
        for name in fairness_files
    }
    _write_json(fairness / "provenance.json", {
        "source_commit": source_revision,
        "dataset_sha256": dataset_sha256,
        "training_split_sha256": training_split_sha256,
        "validation_split_sha256": validation_split_sha256,
        "test_rows_or_outcomes_read": False,
        "production_champion_declared": False,
        "fairness_certification": False,
    })
    _write_json(fairness / "provenance_manifest.json", {
        "output_sha256": output_hashes,
        "test_rows_or_outcomes_read": False,
        "production_champion_declared": False,
        "fairness_certification": False,
    })
    boundary_path = evidence / "test_boundary_validation.json"
    boundary_files = {
        path.relative_to(root).as_posix(): {
            "sha256": _sha(path),
            "size_bytes": path.stat().st_size,
        }
        for path in root.rglob("*")
        if path.is_file() and ".git" not in path.parts and path != boundary_path
    }
    _write_json(boundary_path, {
        "schema_version": 1,
        "status": "PASS",
        "scope": "complete",
        "source_revision": source_revision,
        "files": boundary_files,
        "final_test_outcomes_exported": False,
        "final_test_row_identifiers_exported": False,
        "test_data_accessed_for_performance": False,
        "strict_untouched_test_attestation": False,
    })
    boundary_path = evidence / "test_boundary_validation.json"
    boundary_files = {
        path.relative_to(root).as_posix(): {
            "sha256": _sha(path),
            "size_bytes": path.stat().st_size,
        }
        for path in root.rglob("*")
        if path.is_file() and ".git" not in path.parts and path != boundary_path
    }
    _write_json(boundary_path, {
        "schema_version": 1,
        "status": "PASS",
        "scope": "complete",
        "source_revision": source_revision,
        "files": boundary_files,
        "final_test_outcomes_exported": False,
        "final_test_row_identifiers_exported": False,
        "test_data_accessed_for_performance": False,
        "strict_untouched_test_attestation": False,
    })
    return evidence


def test_integrated_report_is_generated_with_hash_manifest_and_boundaries(tmp_path: Path) -> None:
    evidence = _fixture(tmp_path)
    output_md = tmp_path / "reports/validation_report.md"
    output_pdf = tmp_path / "reports/validation_report.pdf"

    result = build_report(evidence, output_md, output_pdf)

    assert output_md.is_file()
    assert output_pdf.read_bytes().startswith(b"%PDF-")
    manifest_path = output_md.with_name("validation_report_manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["status"] == "complete_educational_assessment_evidence"
    assert manifest["test_data_loaded"] is False
    assert manifest["production_champion_selected"] is False
    assert manifest["fairness_certification"] is False
    assert manifest["cross_component_lineage"]["dataset_sha256"] == "a" * 64
    assert result["input_files"]
    report = output_md.read_text(encoding="utf-8")
    assert "NOT APPROVED FOR REAL LENDING USE" in report
    assert "not a production champion" in report.lower()


def test_report_refuses_test_data_attestation_and_preserves_existing_outputs(
    tmp_path: Path,
) -> None:
    evidence = _fixture(tmp_path)
    challenge_summary = evidence / "conceptual_challenge/summary.json"
    payload = json.loads(challenge_summary.read_text(encoding="utf-8"))
    payload["test_data_used"] = True
    _write_json(challenge_summary, payload)

    output_md = tmp_path / "reports/validation_report.md"
    output_pdf = tmp_path / "reports/validation_report.pdf"
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("KEEP EXISTING REPORT\n", encoding="utf-8")
    output_pdf.write_bytes(b"KEEP EXISTING PDF")

    with pytest.raises(ReportBuildError, match="test_data_used"):
        build_report(evidence, output_md, output_pdf)

    assert output_md.read_text(encoding="utf-8") == "KEEP EXISTING REPORT\n"
    assert output_pdf.read_bytes() == b"KEEP EXISTING PDF"



def test_report_refuses_cross_component_dataset_mismatch(tmp_path: Path) -> None:
    evidence = _fixture(tmp_path)
    provenance_path = evidence / "fairness/provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    provenance["dataset_sha256"] = "9" * 64
    _write_json(provenance_path, provenance)

    with pytest.raises(ReportBuildError, match="different datasets"):
        build_report(
            evidence,
            tmp_path / "out/report.md",
            tmp_path / "out/report.pdf",
        )

def test_report_refuses_corrupted_component_evidence(tmp_path: Path) -> None:
    evidence = _fixture(tmp_path)
    target = evidence / "core/evidence/candidate_metrics.csv"
    target.write_text("candidate_id,roc_auc\nrandom_forest,0.99\n", encoding="utf-8")
    with pytest.raises(ReportBuildError, match="Core evidence hash mismatch"):
        build_report(
            evidence,
            tmp_path / "out/report.md",
            tmp_path / "out/report.pdf",
        )



def test_report_refuses_test_outcome_export_before_publishing(
    tmp_path: Path,
) -> None:
    evidence = _fixture(tmp_path)
    unsafe = evidence / "conceptual_challenge" / "tables" / "unsafe_split_summary.csv"
    _write_csv(
        unsafe,
        ["split", "default_count"],
        ["test", "12"],
    )
    output_md = tmp_path / "reports/validation_report.md"
    output_pdf = tmp_path / "reports/validation_report.pdf"
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("previous report", encoding="utf-8")
    output_pdf.write_bytes(b"previous pdf")

    with pytest.raises(ReportBuildError, match="boundary validation failed"):
        build_report(evidence, output_md, output_pdf)

    assert output_md.read_text(encoding="utf-8") == "previous report"
    assert output_pdf.read_bytes() == b"previous pdf"
