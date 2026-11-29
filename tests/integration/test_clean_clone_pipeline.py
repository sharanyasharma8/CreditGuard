"""Opt-in clean-checkout integration test for the complete local model-risk lifecycle.

Run with make integration from a fresh checkout. It downloads the public UCI
workbook and performs the complete configured model-training search, so it is
intentionally excluded from the normal fast unit-test/CI path.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _run(command: list[str]) -> subprocess.CompletedProcess[str]:
    """Run a pipeline command and preserve child diagnostics on failure."""
    result = subprocess.run(
        command,
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        rendered_command = " ".join(command)
        raise AssertionError(
            f"Command failed with exit code {result.returncode}: {rendered_command}\n"
            f"--- stdout ---\n{result.stdout}\n"
            f"--- stderr ---\n{result.stderr}"
        )
    return result


def test_pipeline_command_failure_preserves_child_diagnostics() -> None:
    command = [
        sys.executable,
        "-c",
        "import sys; print('child stdout'); print('child stderr', file=sys.stderr); sys.exit(7)",
    ]
    with pytest.raises(AssertionError) as error:
        _run(command)
    message = str(error.value)
    assert "exit code 7" in message
    assert "child stdout" in message
    assert "child stderr" in message


def _assert_parameter_invalidation() -> None:
    """Prove the prepared-data and training stages track their configured seed."""
    params_path = ROOT / "params.yaml"
    original = params_path.read_text(encoding="utf-8")
    changed = original.replace("random_seed: 42", "random_seed: 43", 1)
    if changed == original:
        raise AssertionError("Expected reproducibility.random_seed in params.yaml.")

    try:
        params_path.write_text(changed, encoding="utf-8")
        result = subprocess.run(
            ["dvc", "status", "--json"],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        status = json.loads(result.stdout or "{}")
        assert {"prepare", "train"}.issubset(status), status
    finally:
        params_path.write_text(original, encoding="utf-8")

    restored = _run(["dvc", "status", "--json"])
    restored_status = json.loads(restored.stdout or "{}")
    assert not {"prepare", "train"}.intersection(restored_status), restored_status


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.skipif(
    os.environ.get("CREDITGUARD_RUN_FULL_PIPELINE") != "1",
    reason="Set CREDITGUARD_RUN_FULL_PIPELINE=1 to run the networked training integration.",
)
def test_clean_checkout_data_to_governance_report_lifecycle(tmp_path: Path) -> None:
    """Verify source hashes, prepared lineage, training outputs and preflight boundary."""
    _run(["make", "data"])

    raw_path = ROOT / "data/raw/default of credit card clients.xls"
    acquisition_path = ROOT / "data/raw/dataset_manifest.json"
    split_path = ROOT / "data/processed/split_manifest.json"
    assert raw_path.is_file()
    acquisition = json.loads(acquisition_path.read_text(encoding="utf-8"))
    raw_hash = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    assert acquisition["dataset_sha256"] == raw_hash

    split = json.loads(split_path.read_text(encoding="utf-8"))
    assert split["row_count"] > 0
    assert split["test_label_evidence_persisted"] is False
    assert (ROOT / "data/processed/validation_sidecars").is_dir()
    assert (ROOT / "reports/eda/tables/dataset_overview.csv").is_file()

    _run(["make", "train"])
    _run(["python", "scripts/validate_test_boundary.py", "--root", "reports/tables"])
    _assert_parameter_invalidation()
    provenance_path = ROOT / "reports/training_run_provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    assert provenance["status"] == "completed"
    assert provenance["dataset"]["raw_file_sha256"] == raw_hash
    assert provenance["training"]["test_data_accessed"] is False
    assert provenance["training"]["validation_used_for_search"] is False
    assert len(provenance["models"]) == 3
    for model in provenance["models"]:
        artifact_path = ROOT / model["artifact"]
        assert hashlib.sha256(artifact_path.read_bytes()).hexdigest() == model["artifact_sha256"]

    result = _run(["make", "preflight"])
    preflight = json.loads(result.stdout)
    assert preflight["mode"] == "preflight"
    assert preflight["test_data_loaded"] is False

    _run(["make", "validate"])
    core_dir = ROOT / "reports/validation/core/evidence"
    core_summary = json.loads(
        (core_dir / "validation_summary.json").read_text(encoding="utf-8")
    )
    core_checks = json.loads(
        (core_dir / "validation_checks.json").read_text(encoding="utf-8")
    )
    core_provenance = json.loads(
        (core_dir / "provenance.json").read_text(encoding="utf-8")
    )
    assert core_summary["status"] == "completed"
    assert core_summary["candidate_selection_performed"] is False
    assert core_summary["production_champion_selected"] is False
    assert core_summary["calibrator_fitted"] is False
    assert core_summary["operating_threshold_changed"] is False
    assert core_summary["test_data_loaded"] is False
    assert core_checks["test_data_accessed"] is False
    assert core_checks["test_features_read"] is False
    assert core_checks["test_labels_read"] is False
    assert core_checks["sensitive_attribute_files_read"] is False
    assert core_provenance["test_data_loaded"] is False

    challenge_dir = ROOT / "reports/validation/conceptual_challenge"
    challenge_summary = json.loads(
        (challenge_dir / "summary.json").read_text(encoding="utf-8")
    )
    challenge_provenance = json.loads(
        (challenge_dir / "provenance.json").read_text(encoding="utf-8")
    )
    assert challenge_summary["status"] == "completed_with_limitations"
    assert challenge_summary["test_data_used"] is False
    assert challenge_summary["development_code_imported"] is False
    assert challenge_summary["fairness_or_candidate_selection_logic_run"] is False
    assert challenge_provenance["execution_boundary"]["test_data_opened"] is False
    assert challenge_provenance["execution_boundary"]["test_labels_opened"] is False

    fairness_dir = ROOT / "reports/validation/fairness"
    fairness_summary = json.loads(
        (fairness_dir / "summary.json").read_text(encoding="utf-8")
    )
    fairness_provenance = json.loads(
        (fairness_dir / "provenance.json").read_text(encoding="utf-8")
    )
    assert fairness_summary["final_test_accessed"] is False
    assert fairness_summary["production_champion_declared"] is False
    assert fairness_summary["fairness_certification"] is False
    assert fairness_provenance["test_rows_or_outcomes_read"] is False
    assert fairness_provenance["calibration_fitted"] is False
    assert fairness_provenance["operating_threshold_selected_or_recommended"] is False
    assert fairness_provenance["production_champion_declared"] is False
    assert fairness_provenance["fairness_certification"] is False

    _run(["make", "report"])
    report_path = ROOT / "reports/validation_report.md"
    pdf_path = ROOT / "reports/validation_report.pdf"
    report_manifest_path = ROOT / "reports/validation_report_manifest.json"
    assert report_path.is_file() and report_path.stat().st_size > 1000
    assert pdf_path.is_file() and pdf_path.read_bytes().startswith(b"%PDF-")
    report_manifest = json.loads(report_manifest_path.read_text(encoding="utf-8"))
    assert report_manifest["test_data_loaded"] is False
    assert report_manifest["production_champion_selected"] is False
    assert report_manifest["fairness_certification"] is False
    assert report_manifest["calibrator_fitted"] is False
    assert report_manifest["status"] == "complete_educational_assessment_evidence"
    assert report_manifest["outputs"]["markdown"] == report_path.name
    assert report_manifest["outputs"]["pdf"] == pdf_path.name
    assert len(report_manifest["source_revision"]) == 40
    assert len(report_manifest["input_files"]) >= 25
    assert any(name.startswith("core/") for name in report_manifest["input_files"])
    assert any(
        name.startswith("conceptual_challenge/")
        for name in report_manifest["input_files"]
    )
    assert any(name.startswith("fairness/") for name in report_manifest["input_files"])
    assert report_manifest["outputs"]["markdown_sha256"] == hashlib.sha256(
        report_path.read_bytes()
    ).hexdigest()
    assert report_manifest["outputs"]["pdf_sha256"] == hashlib.sha256(
        pdf_path.read_bytes()
    ).hexdigest()
    assert report_manifest["components"] == {
        "core_validation": "completed",
        "conceptual_challenge": "completed_with_limitations",
        "candidate_fairness": "completed",
    }

    missingness_dir = tmp_path / "missingness"
    _run(
        [
            sys.executable,
            "scripts/run_missingness_stress.py",
            "--rows",
            "600",
            "--seed",
            "42",
            "--output-dir",
            str(missingness_dir),
        ]
    )
    assert (missingness_dir / "missingness_stress.json").is_file()
    assert (missingness_dir / "missingness_stress.md").is_file()

    synthetic_validation_dir = tmp_path / "synthetic-validation"
    _run(
        [
            sys.executable,
            "scripts/run_validation_examples.py",
            "--seed",
            "42",
            "--observations",
            "1000",
            "--resamples",
            "1000",
            "--output-dir",
            str(synthetic_validation_dir),
        ]
    )
    assert synthetic_validation_dir.is_dir()
    assert any(synthetic_validation_dir.iterdir())
