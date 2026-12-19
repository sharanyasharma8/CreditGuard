"""Fail-closed tests for the release acceptance evidence summary."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import scripts.release_acceptance_summary

acceptance = scripts.release_acceptance_summary


SOURCE_SHA = "a" * 40
ALLOWED_SKIP = "Real model artifacts are supplied only by the dedicated CI job."


def _details(job_id: str) -> dict[str, Any]:
    if job_id == "repository_checks":
        return {
            "lint": {"status": "passed"},
            "pytest": {"status": "passed"},
            "expensive_model_training_performed": False,
            "synthetic_unit_model_fits_performed": True,
            "raw_data_analysis_performed": False,
            "final_test_accessed": False,
        }
    if job_id == "independent_validation":
        return {"boundaries": {
            "final_test_accessed": False,
            "expensive_model_training_performed": False,
            "synthetic_unit_model_fits_performed": True,
            "raw_data_analysis_performed": False,
        }}
    if job_id == "serving_compatibility":
        return {
            "artifact_provenance": {
                **acceptance.CANONICAL_TRAINING,
                "run_metadata_verified": True,
                "artifact_metadata_verified": True,
                "checksum_verified": True,
                "final_test_accessed": False,
                "consumer_source_sha": SOURCE_SHA,
            },
            "compatibility": {"all_three_models_passed": True},
        }
    if job_id == "docker_smoke":
        return {
            "docker_smoke": {
                key: True
                for key in (
                    "compose_config",
                    "image_build",
                    "model_files_not_embedded",
                    "secrets_not_embedded",
                    "non_root_runtime",
                    "health",
                    "readiness",
                    "authenticated_model_info",
                    "unauthenticated_request_rejected",
                    "synthetic_prediction",
                    "metadata_only_logging",
                    "approval_withdrawal_fail_closed",
                    "synthetic_only",
                )
            } | {"image_size_bytes": 500_000_000, "container_uid": 10001}
        }
    if job_id == "monitoring_scenarios":
        return {
            "monitoring": {
                "source_commit": SOURCE_SHA,
                "scenario_names": list(release_acceptance_summary.MONITORING_SCENARIOS),
                "scenario_count": len(release_acceptance_summary.MONITORING_SCENARIOS),
                "all_simulated": True,
                "all_thresholds_provisional": True,
                "all_advisory_only": True,
                "scenarios": [
                    {"name": name, "amber": 0, "red": 0}
                    for name in release_acceptance_summary.MONITORING_SCENARIOS
                ],
            }
        }
    if job_id == "data_quality":
        return {
            "data_quality": {
                "synthetic_only": True,
                "final_test_accessed": False,
                "model_retrained": False,
                "stale_static_cross_component_metadata_excluded": True,
                "dq01_status": "accepted limitation",
            }
        }
    if job_id == "security_sbom":
        return {
            "security": {
                "security_gate": "passed",
                "audited_dependency_count": 85,
                "vulnerability_count": 0,
                "development_audit_complete": True,
                "development_vulnerability_count": 0,
                "development_only_exceptions": [],
                "unapproved_development_vulnerabilities": [],
                "development_migration": {
                    "original_package": "orjson",
                    "replacement_package": "meteorjson",
                    "compatibility_shim_verified": True,
                    "temporary_maintenance_until": "2027-05-31",
                },
                "sbom_component_count": 12,
                "sbom_format": "CycloneDX",
            }
        }
    if job_id == "model_decision_fairness":
        return {
            "boundaries": {
                "final_test_accessed": False,
                "raw_calibration_diagnostics_on_synthetic_fixtures": True,
                "calibration_fitted": False,
                "serving_calibrator_fitted": False,
                "calibration_decision_made": False,
                "operating_threshold_selected_or_recommended": False,
                "production_champion_declared": False,
                "fairness_certification": False,
            }
        }
    raise AssertionError(job_id)


def _write_junit(path: Path, skips: list[str] | None = None) -> None:
    skips = skips or []
    cases = []
    for index, reason in enumerate(skips):
        cases.append(
            f'<testcase classname="tests.api.test_real_model_artifact_compatibility" '
            f'name="test_real_model_pipeline[{index}]"><skipped message="{reason}" /></testcase>'
        )
    if not cases:
        cases.append('<testcase classname="tests.synthetic" name="test_pass" />')
    path.write_text(
        "<testsuites><testsuite tests=\"%d\" failures=\"0\" errors=\"0\" skipped=\"%d\">%s"
        "</testsuite></testsuites>" % (len(cases), len(skips), "".join(cases)),
        encoding="utf-8",
    )


def _complete_evidence(
    tmp_path: Path,
    *,
    repository_skips: list[str] | None = None,
) -> tuple[Path, dict[str, Any]]:
    root = tmp_path / "incoming"
    root.mkdir()
    for job_id in release_acceptance_summary.REQUIRED_JOBS:
        folder = root / f"creditguard-acceptance-{job_id}-run-1"
        folder.mkdir(parents=True)
        for relative in release_acceptance_summary.REQUIRED_FILES[job_id]:
            path = folder / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("evidence\n", encoding="utf-8")
        (folder / "environment.json").write_text(
            json.dumps({"source_sha": SOURCE_SHA, "python_version": "3.11.18"}),
            encoding="utf-8",
        )
        details = _details(job_id)
        (folder / "details.json").write_text(
            json.dumps(details), encoding="utf-8"
        )
        if job_id == "serving_compatibility":
            (folder / "artifact-provenance.json").write_text(
                json.dumps(details["artifact_provenance"]), encoding="utf-8"
            )
        if job_id == "docker_smoke":
            (folder / "docker-smoke.json").write_text(
                json.dumps(details["docker_smoke"]), encoding="utf-8"
            )
        if job_id == "monitoring_scenarios":
            (folder / "monitoring_summary.json").write_text(
                json.dumps(details["monitoring"]), encoding="utf-8"
            )
        if job_id == "data_quality":
            (folder / "missingness_stress.json").write_text(
                json.dumps(details["data_quality"]), encoding="utf-8"
            )
        if job_id == "security_sbom":
            (folder / "security-summary.json").write_text(
                json.dumps(details["security"]), encoding="utf-8"
            )
            (folder / "sbom.json").write_text(
                json.dumps({"bomFormat": "CycloneDX", "components": [{"name": "x"}]}),
                encoding="utf-8",
            )
            (folder / "pip-audit.json").write_text("[]", encoding="utf-8")
        if job_id in {
            "repository_checks",
            "independent_validation",
            "serving_compatibility",
            "monitoring_scenarios",
            "data_quality",
            "model_decision_fairness",
        }:
            skips = repository_skips if job_id == "repository_checks" else []
            _write_junit(folder / "pytest.xml", skips)
            (folder / "pytest.log").write_text(
                "1 warning\n" if job_id == "repository_checks" else "all tests passed\n",
                encoding="utf-8",
            )
        release_acceptance_summary.record_job(
            job_id,
            SOURCE_SHA,
            folder,
            "success",
            details_file=folder / "details.json",
            junit_file=folder / "pytest.xml" if (folder / "pytest.xml").exists() else None,
            pytest_log=folder / "pytest.log" if (folder / "pytest.log").exists() else None,
        )
    needs = {
        job_id: {"result": "success", "outputs": {}}
        for job_id in release_acceptance_summary.REQUIRED_JOBS
    }
    return root, needs


def test_complete_evidence_passes_and_accounts_for_warnings_and_allowed_skips(
    tmp_path: Path,
) -> None:
    root, needs = _complete_evidence(
        tmp_path, repository_skips=[ALLOWED_SKIP, ALLOWED_SKIP, ALLOWED_SKIP]
    )
    summary = release_acceptance_summary.build_summary(SOURCE_SHA, needs, root, tmp_path / "summary")

    assert summary["acceptance_status"] == "passed"
    assert summary["counts"]["required_jobs"] == 8
    assert summary["counts"]["jobs_with_success_status"] == 8
    assert summary["counts"]["allowed_skips"] == 3
    assert summary["counts"]["warnings"] == 1
    assert summary["counts"]["blockers"] == 0
    assert (tmp_path / "summary" / "acceptance-summary.json").is_file()
    assert (tmp_path / "summary" / "acceptance-summary.md").is_file()
    assert (tmp_path / "summary" / "evidence").is_dir()


def test_missing_job_and_required_artifact_fail_closed(tmp_path: Path) -> None:
    root, needs = _complete_evidence(tmp_path)
    security_result = next(root.rglob("security-summary.json"))
    security_result.unlink()
    needs.pop("security_sbom")

    summary = release_acceptance_summary.build_summary(SOURCE_SHA, needs, root, tmp_path / "summary")

    assert summary["acceptance_status"] == "blocked"
    assert any(
        "security_sbom" in item and "required evidence files" in item
        for item in summary["blockers"]
    )
    assert any(
        "security_sbom" in item and "result is missing" in item
        for item in summary["blockers"]
    )


def test_failed_and_skipped_required_jobs_are_not_treated_as_success(tmp_path: Path) -> None:
    root, needs = _complete_evidence(tmp_path)
    needs["serving_compatibility"]["result"] = "failure"
    needs["monitoring_scenarios"]["result"] = "skipped"

    summary = release_acceptance_summary.build_summary(SOURCE_SHA, needs, root, tmp_path / "summary")

    assert summary["acceptance_status"] == "blocked"
    assert any(
        "serving_compatibility" in item and "failure" in item
        for item in summary["blockers"]
    )
    assert any("monitoring_scenarios" in item and "skipped" in item for item in summary["blockers"])


def test_source_provenance_mismatch_blocks_acceptance(tmp_path: Path) -> None:
    root, needs = _complete_evidence(tmp_path)
    result_path = next(
        path for path in root.rglob("result.json")
        if json.loads(path.read_text())["job_id"] == "serving_compatibility"
    )
    result = json.loads(result_path.read_text())
    result["source_sha"] = "b" * 40
    result_path.write_text(json.dumps(result), encoding="utf-8")

    summary = release_acceptance_summary.build_summary(SOURCE_SHA, needs, root, tmp_path / "summary")

    assert summary["acceptance_status"] == "blocked"
    assert any(
        "serving_compatibility" in item and "source SHA mismatch" in item
        for item in summary["blockers"]
    )


def test_unapproved_skip_is_a_blocker_while_warnings_remain_visible(tmp_path: Path) -> None:
    root, needs = _complete_evidence(tmp_path, repository_skips=["unapproved skip"])
    summary = release_acceptance_summary.build_summary(SOURCE_SHA, needs, root, tmp_path / "summary")

    assert summary["acceptance_status"] == "blocked"
    assert summary["counts"]["warnings"] == 1
    assert summary["counts"]["allowed_skips"] == 0
    assert any("unapproved skipped test" in item for item in summary["blockers"])


def test_security_gate_failure_is_a_blocker(tmp_path: Path) -> None:
    root, needs = _complete_evidence(tmp_path)
    result_path = next(
        path for path in root.rglob("result.json")
        if json.loads(path.read_text())["job_id"] == "security_sbom"
    )
    result = json.loads(result_path.read_text())
    result["details"]["security"]["security_gate"] = "failed"
    result_path.write_text(json.dumps(result), encoding="utf-8")

    summary = release_acceptance_summary.build_summary(SOURCE_SHA, needs, root, tmp_path / "summary")

    assert summary["acceptance_status"] == "blocked"
    assert any("security gate did not pass" in item for item in summary["blockers"])



def test_meteorjson_shim_mitigates_exact_transitive_orjson_advisories(
    tmp_path: Path,
) -> None:
    root, needs = _complete_evidence(tmp_path)
    result_path = next(
        path for path in root.rglob("result.json")
        if json.loads(path.read_text())["job_id"] == "security_sbom"
    )
    result = json.loads(result_path.read_text())
    security = result["details"]["security"]
    advisory_ids = [
        "PYSEC-2026-4403",
        "PYSEC-2026-4404",
        "PYSEC-2026-4405",
        "PYSEC-2026-4406",
    ]
    security["development_audit_complete"] = True
    security["development_vulnerability_count"] = 4
    security["development_only_exceptions"] = [
        {
            "package": "orjson",
            "version": "3.13.0",
            "id": identifier,
        }
        for identifier in advisory_ids
    ]
    security["development_migration"] = {
        "original_package": "orjson",
        "original_version": "3.13.0",
        "replacement_package": "meteorjson",
        "replacement_version": "3.12.0",
        "compatibility_shim_verified": True,
        "temporary_maintenance_until": "2027-05-31",
    }
    result_path.write_text(json.dumps(result), encoding="utf-8")

    summary = release_acceptance_summary.build_summary(SOURCE_SHA, needs, root, tmp_path / "summary")

    assert summary["acceptance_status"] == "passed"
    security_summary = summary["jobs"]["security_sbom"]["details"]["security"]
    assert security_summary["development_vulnerability_count"] == 4
    assert len(security_summary["development_only_exceptions"]) == 4


def test_orjson_advisories_block_without_verified_meteorjson_shim(
    tmp_path: Path,
) -> None:
    root, needs = _complete_evidence(tmp_path)
    result_path = next(
        path for path in root.rglob("result.json")
        if json.loads(path.read_text())["job_id"] == "security_sbom"
    )
    result = json.loads(result_path.read_text())
    result["details"]["security"]["development_vulnerability_count"] = 4
    result["details"]["security"]["development_only_exceptions"] = [
        {"package": "orjson", "version": "3.13.0", "id": identifier}
        for identifier in (
            "PYSEC-2026-4403",
            "PYSEC-2026-4404",
            "PYSEC-2026-4405",
            "PYSEC-2026-4406",
        )
    ]
    result["details"]["security"]["development_migration"][
        "compatibility_shim_verified"
    ] = False
    result_path.write_text(json.dumps(result), encoding="utf-8")

    summary = release_acceptance_summary.build_summary(SOURCE_SHA, needs, root, tmp_path / "summary")

    assert summary["acceptance_status"] == "blocked"
    assert any(
        "migration is not verified" in blocker for blocker in summary["blockers"]
    )


def test_incomplete_development_audit_blocks_acceptance(tmp_path: Path) -> None:
    root, needs = _complete_evidence(tmp_path)
    result_path = next(
        path for path in root.rglob("result.json")
        if json.loads(path.read_text())["job_id"] == "security_sbom"
    )
    result = json.loads(result_path.read_text())
    result["details"]["security"]["development_audit_complete"] = False
    result_path.write_text(json.dumps(result), encoding="utf-8")

    summary = release_acceptance_summary.build_summary(SOURCE_SHA, needs, root, tmp_path / "summary")

    assert summary["acceptance_status"] == "blocked"
    assert any(
        "development dependency audit is incomplete" in blocker
        for blocker in summary["blockers"]
    )


def test_unapproved_development_advisory_blocks_acceptance(
    tmp_path: Path,
) -> None:
    root, needs = _complete_evidence(tmp_path)
    result_path = next(
        path for path in root.rglob("result.json")
        if json.loads(path.read_text())["job_id"] == "security_sbom"
    )
    result = json.loads(result_path.read_text())
    result["details"]["security"]["unapproved_development_vulnerabilities"] = [
        {"package": "unexpected", "version": "1.0", "id": "PYSEC-TEST"}
    ]
    result_path.write_text(json.dumps(result), encoding="utf-8")

    summary = release_acceptance_summary.build_summary(SOURCE_SHA, needs, root, tmp_path / "summary")

    assert summary["acceptance_status"] == "blocked"
    assert any(
        "unapproved development dependency advisories" in blocker
        for blocker in summary["blockers"]
    )

def test_canonical_artifact_checksum_mismatch_blocks_acceptance(tmp_path: Path) -> None:
    root, needs = _complete_evidence(tmp_path)
    result_path = next(
        path for path in root.rglob("result.json")
        if json.loads(path.read_text())["job_id"] == "serving_compatibility"
    )
    result = json.loads(result_path.read_text())
    result["details"]["artifact_provenance"]["archive_sha256"] = "0" * 64
    result_path.write_text(json.dumps(result), encoding="utf-8")

    summary = release_acceptance_summary.build_summary(SOURCE_SHA, needs, root, tmp_path / "summary")

    assert summary["acceptance_status"] == "blocked"
    assert any(
        "serving_compatibility" in item and "archive_sha256" in item
        for item in summary["blockers"]
    )


def test_recorded_skipped_job_blocks_even_when_needs_status_is_success(tmp_path: Path) -> None:
    root, needs = _complete_evidence(tmp_path)
    result_path = next(
        path for path in root.rglob("result.json")
        if json.loads(path.read_text())["job_id"] == "model_decision_fairness"
    )
    result = json.loads(result_path.read_text())
    result["status"] = "skipped"
    result_path.write_text(json.dumps(result), encoding="utf-8")

    summary = release_acceptance_summary.build_summary(SOURCE_SHA, needs, root, tmp_path / "summary")

    assert summary["acceptance_status"] == "blocked"
    assert any(
        "model_decision_fairness" in item and "skipped" in item
        for item in summary["blockers"]
    )
