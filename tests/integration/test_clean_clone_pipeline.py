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
import threading
import time
from pathlib import Path
from typing import TextIO

import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]


def _tee_output(source: TextIO, destination: TextIO, captured: list[str]) -> None:
    """Copy each child output line to the live Actions log and retain it for errors."""
    try:
        for line in iter(source.readline, ""):
            captured.append(line)
            destination.write(line)
            destination.flush()
    finally:
        source.close()


def _run(
    command: list[str],
    *,
    stage: str,
) -> subprocess.CompletedProcess[str]:
    """Stream a named pipeline stage while retaining complete stdout/stderr."""
    print(f"\\n===== PIPELINE STAGE START: {stage} =====", flush=True)
    print(f"$ {' '.join(command)}", flush=True)

    environment = os.environ.copy()
    environment["PYTHONUNBUFFERED"] = "1"
    started = time.monotonic()
    try:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
    except OSError as error:
        print(
            f"PIPELINE STAGE LAUNCH FAILED: {stage}: {error}",
            file=sys.stderr,
            flush=True,
        )
        raise

    if process.stdout is None or process.stderr is None:
        process.kill()
        raise RuntimeError(f"Unable to capture subprocess streams for stage: {stage}")

    stdout_parts: list[str] = []
    stderr_parts: list[str] = []
    stdout_thread = threading.Thread(
        target=_tee_output,
        args=(process.stdout, sys.stdout, stdout_parts),
        name="pipeline-stdout",
        daemon=True,
    )
    stderr_thread = threading.Thread(
        target=_tee_output,
        args=(process.stderr, sys.stderr, stderr_parts),
        name="pipeline-stderr",
        daemon=True,
    )
    stdout_thread.start()
    stderr_thread.start()
    returncode = process.wait()
    stdout_thread.join()
    stderr_thread.join()

    completed = subprocess.CompletedProcess(
        command,
        returncode,
        stdout="".join(stdout_parts),
        stderr="".join(stderr_parts),
    )
    elapsed = time.monotonic() - started
    if completed.returncode != 0:
        print(
            f"===== PIPELINE STAGE FAILED: {stage} "
            f"(exit {completed.returncode}; {elapsed:.1f}s) =====",
            file=sys.stderr,
            flush=True,
        )
        raise subprocess.CalledProcessError(
            completed.returncode,
            command,
            output=completed.stdout,
            stderr=completed.stderr,
        )

    print(
        f"===== PIPELINE STAGE COMPLETE: {stage} "
        f"(exit 0; {elapsed:.1f}s) =====",
        flush=True,
    )
    return completed


def test_failed_child_process_exposes_stdout_and_stderr(capsys) -> None:
    """Prove a failed subprocess exposes its complete diagnostic in CI."""
    script = (
        "import sys; print('synthetic train stdout'); "
        "print('synthetic train stderr', file=sys.stderr); raise SystemExit(2)"
    )
    with pytest.raises(subprocess.CalledProcessError) as raised:
        _run(
            [sys.executable, "-c", script],
            stage="Exercise subprocess failure diagnostics",
        )
    captured = capsys.readouterr()
    assert "synthetic train stdout" in captured.out
    assert "synthetic train stderr" in captured.err
    assert raised.value.returncode == 2
    assert "synthetic train stdout" in raised.value.output
    assert "synthetic train stderr" in raised.value.stderr


def _assert_parameter_invalidation() -> None:
    """Prove the prepared-data and training stages track their configured seed."""
    params_path = ROOT / "params.yaml"
    original = params_path.read_text(encoding="utf-8")
    changed = original.replace("random_seed: 42", "random_seed: 43", 1)
    if changed == original:
        raise AssertionError("Expected reproducibility.random_seed in params.yaml.")

    try:
        params_path.write_text(changed, encoding="utf-8")
        result = _run(
            ["dvc", "status", "--json"],
            stage="Check DVC dependency invalidation after a seed change",
        )
        status = json.loads(result.stdout or "{}")
        assert {"prepare", "train"}.issubset(status), status
    finally:
        params_path.write_text(original, encoding="utf-8")

    restored = _run(
        ["dvc", "status", "--json"],
        stage="Verify DVC dependency state after restoring parameters",
    )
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
    _run(
        ["make", "data"],
        stage="Acquire source data, generate EDA, and prepare sanitized splits and sidecars",
    )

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
    test_partition = split["splits"]["test"]
    assert set(test_partition) == {
        "row_count", "requested_share", "actual_share",
        "membership_sha256", "outcome_summary_withheld",
    }
    assert test_partition["outcome_summary_withheld"] is True
    assert len(test_partition["membership_sha256"]) == 64
    quality = json.loads(
        (ROOT / "data/processed/data_quality_summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert set(quality["partitions"]["test"]) == {
        "row_count", "membership_sha256", "outcome_summary_withheld"
    }
    assert quality["partitions"]["test"]["outcome_summary_withheld"] is True
    assert quality["test_boundary"]["final_test_outcomes_exported"] is False
    assert quality["test_boundary"]["final_test_row_identifiers_exported"] is False
    persisted = pd.read_csv(ROOT / "data/processed/split_indices.csv")
    assert set(persisted["split"]) == {"train", "validation"}
    prepared_boundary_path = ROOT / "data/processed/test_boundary_validation.json"
    prepared_boundary = json.loads(prepared_boundary_path.read_text(encoding="utf-8"))
    assert prepared_boundary["status"] == "PASS"
    assert prepared_boundary["scope"] == "prepared"
    assert prepared_boundary["final_test_outcomes_exported"] is False
    assert prepared_boundary["final_test_row_identifiers_exported"] is False
    assert prepared_boundary["strict_untouched_test_attestation"] is False
    assert (ROOT / "data/processed/validation_sidecars").is_dir()
    assert (ROOT / "reports/eda/tables/dataset_overview.csv").is_file()
    assert not (ROOT / "reports/eda/tables/target_distribution.csv").exists()
    assert not (ROOT / "reports/eda/tables/repayment_default_rates.csv").exists()

    _run(
        ["make", "train"],
        stage="Train the configured candidates and seal training provenance",
    )
    _assert_parameter_invalidation()
    provenance_path = ROOT / "reports/training_run_provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    assert provenance["status"] == "completed"
    assert provenance["dataset"]["raw_file_sha256"] == raw_hash
    assert provenance["training"]["test_data_accessed"] is False
    assert provenance["training"]["validation_used_for_search"] is False
    assert len(provenance["models"]) == 3
    assert provenance["test_boundary"]["status"] == "PASS"
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    assert provenance["test_boundary"]["source_revision"] == revision
    assert provenance["test_boundary"]["final_test_outcomes_exported"] is False
    assert provenance["test_boundary"]["final_test_row_identifiers_exported"] is False
    assert provenance["test_boundary"]["strict_untouched_test_attestation"] is False
    prepared_boundary = ROOT / provenance["test_boundary"]["path"]
    assert hashlib.sha256(prepared_boundary.read_bytes()).hexdigest() == (
        provenance["test_boundary"]["sha256"]
    )
    for model in provenance["models"]:
        artifact_path = ROOT / model["artifact"]
        manifest_path = ROOT / model["manifest"]
        assert hashlib.sha256(artifact_path.read_bytes()).hexdigest() == model["artifact_sha256"]
        assert hashlib.sha256(manifest_path.read_bytes()).hexdigest() == model["manifest_sha256"]
        model_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert model_manifest["dataset_sha256"] == split["source_dataframe_sha256"]
        assert model_manifest["test_data_accessed"] is False
        assert model_manifest["validation_used_for_search"] is False
    assert set(provenance["split"]["split_hashes"]["test"]) == {
        "membership_sha256", "row_count"
    }

    result = _run(
        ["make", "preflight"],
        stage="Run read-only validation preflight",
    )
    preflight = json.loads(result.stdout)
    assert preflight["mode"] == "preflight"
    assert preflight["test_data_loaded"] is False

    _run(
        ["make", "validate"],
        stage="Run core validation, conceptual challenge, and candidate/fairness diagnostics",
    )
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

    _run(
        ["make", "report"],
        stage=(
            "Run complete MR-11 boundary scan and build Markdown/PDF "
            "reports and evidence manifest"
        ),
    )
    report_path = ROOT / "reports/validation_report.md"
    pdf_path = ROOT / "reports/validation_report.pdf"
    report_manifest_path = ROOT / "reports/validation_report_manifest.json"
    assert report_path.is_file() and report_path.stat().st_size > 1000
    report_markdown = report_path.read_text(encoding="utf-8")
    assert (
        "## MR-11 — final-test export boundary\n\n"
        "**Current export gate: PASS.**" in report_markdown
    )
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
    assert report_manifest["test_boundary"]["status"] == "PASS"
    assert report_manifest["test_boundary"]["scope"] == "complete"
    assert report_manifest["test_boundary"]["final_test_outcomes_exported"] is False
    assert report_manifest["test_boundary"]["final_test_row_identifiers_exported"] is False
    assert report_manifest["test_boundary"]["test_data_accessed_for_performance"] is False
    assert report_manifest["test_boundary"]["strict_untouched_test_attestation"] is False
    assert report_manifest["dvc_remote_configured"] is False
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    assert report_manifest["source_revision"] == revision
    assert report_manifest["cross_component_lineage"]["dataset_sha256"] == (
        split["source_dataframe_sha256"]
    )
    assert report_manifest["cross_component_lineage"]["training_split_sha256"] == (
        split["splits"]["train"]["membership_sha256"]
    )
    assert report_manifest["cross_component_lineage"]["validation_split_sha256"] == (
        split["splits"]["validation"]["membership_sha256"]
    )
    for name, record in report_manifest["input_files"].items():
        evidence_path = ROOT / name
        assert evidence_path.is_file(), name
        assert hashlib.sha256(evidence_path.read_bytes()).hexdigest() == record["sha256"], name

    boundary_path = ROOT / "reports/validation/test_boundary_validation.json"
    final_boundary = json.loads(boundary_path.read_text(encoding="utf-8"))
    assert final_boundary["status"] == "PASS"
    assert final_boundary["scope"] == "complete"
    assert final_boundary["final_test_outcomes_exported"] is False
    assert final_boundary["final_test_row_identifiers_exported"] is False

    lock_path = ROOT / "dvc.lock"
    assert lock_path.is_file()
    lock = yaml.safe_load(lock_path.read_text(encoding="utf-8"))
    required_stages = {
        "acquire", "eda", "prepare", "train",
        "validate-core", "validate-challenge", "validate-fairness", "report", "evidence",
    }
    assert required_stages.issubset(lock["stages"])
    remote_list = subprocess.run(
        ["dvc", "remote", "list"], cwd=ROOT, capture_output=True, text=True, check=True
    )
    assert not remote_list.stdout.strip()

    evidence_path = ROOT / "reports/evidence_manifest.json"
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    assert evidence["manifest_type"] == "creditguard_end_to_end_assessment_evidence"
    assert evidence["status"] == "complete"
    assert evidence["source_revision"] == revision
    assert evidence["source_data"]["raw_workbook_sha256"] == raw_hash
    assert evidence["source_data"]["source_dataframe_sha256"] == split["source_dataframe_sha256"]
    assert evidence["preparation"]["feature_schema"]["column_count"] == 21
    assert len(evidence["preparation"]["feature_schema"]["columns_in_order"]) == 21
    assert evidence["training"]["cv_definition"]["splitter"] == (
        "sklearn.model_selection.StratifiedGroupKFold"
    )
    assert evidence["training"]["test_data_accessed"] is False
    assert evidence["training"]["validation_used_for_search"] is False
    assert evidence["final_test_boundary"]["status"] == "PASS"
    assert evidence["final_test_boundary"]["strict_untouched_test_attestation"] is False
    assert evidence["reporting"]["markdown"]["sha256"] == (
        report_manifest["outputs"]["markdown_sha256"]
    )
    assert evidence["reporting"]["pdf"]["sha256"] == report_manifest["outputs"]["pdf_sha256"]
    for relative, record in evidence["artifacts"].items():
        artifact = ROOT / relative
        assert artifact.is_file(), relative
        assert hashlib.sha256(artifact.read_bytes()).hexdigest() == record["sha256"], relative

    components = {
        "core": {
            "status": core_summary["status"],
            "manifest_sha256": hashlib.sha256(
                (ROOT / "reports/validation/core/manifest.json").read_bytes()
            ).hexdigest(),
            "provenance_sha256": hashlib.sha256(
                (ROOT / "reports/validation/core/evidence/provenance.json").read_bytes()
            ).hexdigest(),
        },
        "conceptual_challenge": {
            "status": challenge_summary["status"],
            "manifest_sha256": hashlib.sha256(
                (ROOT / "reports/validation/conceptual_challenge/evidence_manifest.json")
                .read_bytes()
            ).hexdigest(),
            "provenance_sha256": hashlib.sha256(
                (ROOT / "reports/validation/conceptual_challenge/provenance.json").read_bytes()
            ).hexdigest(),
        },
        "candidate_fairness": {
            "status": fairness_summary["status"],
            "manifest_sha256": hashlib.sha256(
                (ROOT / "reports/validation/fairness/provenance_manifest.json").read_bytes()
            ).hexdigest(),
            "provenance_sha256": hashlib.sha256(
                (ROOT / "reports/validation/fairness/provenance.json").read_bytes()
            ).hexdigest(),
        },
    }
    attestation = {
        "schema_version": 1,
        "status": "complete_clean_checkout_data_to_report",
        "source_revision": revision,
        "github_run_id": os.environ.get("GITHUB_RUN_ID"),
        "raw_workbook_sha256": raw_hash,
        "source_dataframe_sha256": split["source_dataframe_sha256"],
        "split_membership_sha256": {
            name: split["splits"][name]["membership_sha256"]
            for name in ("train", "validation", "test")
        },
        "candidate_artifacts": [
            {
                "model": Path(item["artifact"]).stem,
                "artifact_sha256": item["artifact_sha256"],
                "manifest_sha256": item["manifest_sha256"],
            }
            for item in provenance["models"]
        ],
        "components": components,
        "report_manifest_sha256": hashlib.sha256(
            report_manifest_path.read_bytes()
        ).hexdigest(),
        "evidence_manifest_sha256": hashlib.sha256(evidence_path.read_bytes()).hexdigest(),
        "evidence_manifest": "reports/evidence_manifest.json",
        "markdown_sha256": report_manifest["outputs"]["markdown_sha256"],
        "pdf_sha256": report_manifest["outputs"]["pdf_sha256"],
        "dvc_lock_sha256": hashlib.sha256(lock_path.read_bytes()).hexdigest(),
        "required_dvc_stages": sorted(required_stages),
        "all_pipeline_stages_completed": True,
        "dvc_remote_configured": False,
        "test_boundary": {
            "status": "PASS",
            "final_test_outcomes_exported": False,
            "final_test_row_identifiers_exported": False,
            "test_data_accessed_for_performance": False,
            "strict_untouched_test_attestation": False,
        },
    }
    attestation_path = ROOT / "reports/clean_checkout_reproducibility_attestation.json"
    attestation_path.write_text(
        json.dumps(attestation, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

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
        ],
        stage="Run synthetic missingness stress diagnostics",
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
        ],
        stage="Run synthetic validation examples",
    )
    assert synthetic_validation_dir.is_dir()
    assert any(synthetic_validation_dir.iterdir())
