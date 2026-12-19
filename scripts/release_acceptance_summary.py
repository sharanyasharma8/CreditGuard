#!/usr/bin/env python3
"""Record and aggregate fail-closed evidence for the integrated release workflow."""

from __future__ import annotations

import argparse
import json
import platform
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
REQUIRED_JOBS = (
    "repository_checks",
    "independent_validation",
    "serving_compatibility",
    "docker_smoke",
    "monitoring_scenarios",
    "data_quality",
    "security_sbom",
    "model_decision_fairness",
)
REQUIRED_FILES = {
    "repository_checks": (
        "environment.json", "requirements-resolved.txt", "ruff.txt",
        "pytest.log", "pytest.xml", "details.json",
    ),
    "independent_validation": (
        "environment.json", "requirements-resolved.txt", "ruff.txt",
        "pytest.log", "pytest.xml", "artifact-contract-summary.json", "details.json",
    ),
    "serving_compatibility": (
        "environment.json", "requirements-resolved.txt", "ruff.txt",
        "pytest.log", "pytest.xml", "artifact-provenance.json", "producer-run.json",
        "producer-artifact.json", "details.json",
    ),
    "docker_smoke": (
        "environment.json", "requirements-resolved.txt", "docker-build.log",
        "docker-smoke.json", "latency.json", "details.json",
    ),
    "monitoring_scenarios": (
        "environment.json", "requirements-resolved.txt", "ruff.txt", "pytest.log",
        "pytest.xml", "monitoring_summary.json", "monitoring_summary.md", "details.json",
    ),
    "data_quality": (
        "environment.json", "requirements-resolved.txt", "ruff.txt", "pytest.log",
        "pytest.xml", "missingness_stress.json", "missingness_stress.md", "details.json",
    ),
    "security_sbom": (
        "environment.json", "requirements-resolved.txt", "pip-audit.json",
        "sbom.json", "pip-audit.log", "security-summary.json", "details.json",
    ),
    "model_decision_fairness": (
        "environment.json", "requirements-resolved.txt", "ruff.txt",
        "pytest.log", "pytest.xml", "details.json",
    ),
}
CANONICAL_TRAINING = {
    "run_id": 46134589735,
    "workflow_name": "Real-data model training",
    "workflow_id": 433133803,
    "producer_branch": "phase1/model-development",
    "producer_head_sha": "db0e12a2dc0d18d7a3befe2028992bbcc001ecd5",
    "artifact_id": 15260620104,
    "artifact_name": "creditguard-real-data-model-training",
    "archive_sha256": "8c55a6120edb20ba06135f20638a72c38d00097556d7d33601daa3e2d4074449",
}
MONITORING_SCENARIOS = (
    "mild_shift", "strong_shift", "prior_shift",
    "pipeline_break", "delayed_labels", "categorical_shift",
)
ALLOWED_SKIP_REASONS = {
    "repository_checks": {
        "Real model artifacts are supplied only by the dedicated CI job."
    }
}


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def _parse_junit(path: Path) -> dict[str, Any]:
    root = ET.parse(path).getroot()
    cases = root.findall(".//testcase")
    skips: list[dict[str, str]] = []
    failures = 0
    errors = 0
    for case in cases:
        failures += int(case.find("failure") is not None)
        errors += int(case.find("error") is not None)
        skipped = case.find("skipped")
        if skipped is not None:
            skips.append({
                "test": f"{case.get('classname', '')}::{case.get('name', '')}",
                "reason": (
                    skipped.get("message")
                    or (skipped.text or "").strip()
                    or "No skip reason supplied"
                ),
            })
    return {
        "tests": len(cases),
        "failures": failures,
        "errors": errors,
        "skipped": len(skips),
        "skips": skips,
    }


def _pytest_warnings(path: Path) -> list[str]:
    if not path.is_file():
        return []
    warnings: list[str] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if re.search(r"\b\d+\s+warnings?\b", line, flags=re.IGNORECASE):
            warnings.append(line.strip())
    return warnings


def _pytest_warning_count(path: Path) -> int:
    if not path.is_file():
        return 0
    total = 0
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        total += sum(
            int(match.group(1))
            for match in re.finditer(r"\b(\d+)\s+warnings?\b", line, flags=re.IGNORECASE)
        )
    return total


def record_environment(
    evidence_dir: Path,
    source_sha: str,
    requirements_manifest: str,
) -> None:
    evidence_dir.mkdir(parents=True, exist_ok=True)
    pip_version = subprocess.check_output(
        [sys.executable, "-m", "pip", "--version"], text=True
    ).strip()
    environment = {
        "source_sha": source_sha,
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "pip": pip_version,
        "requirements_manifest": requirements_manifest,
        "resolved_packages_file": "requirements-resolved.txt",
    }
    (evidence_dir / "environment.json").write_text(
        json.dumps(environment, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    resolved = subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze", "--all"], text=True
    )
    (evidence_dir / "requirements-resolved.txt").write_text(
        resolved, encoding="utf-8"
    )


def record_job(
    job_id: str,
    source_sha: str,
    evidence_dir: Path,
    status: str,
    details_file: Path | None = None,
    junit_file: Path | None = None,
    pytest_log: Path | None = None,
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    if job_id not in REQUIRED_FILES:
        raise ValueError(f"Unknown required job: {job_id}")
    evidence_dir.mkdir(parents=True, exist_ok=True)
    details = _read_json(details_file) if details_file and details_file.is_file() else {}
    required_files = list(REQUIRED_FILES[job_id])
    missing_files = [
        name for name in required_files if not (evidence_dir / name).is_file()
    ]
    test_summary = None
    junit_error = None
    junit_path = junit_file or evidence_dir / "pytest.xml"
    if junit_path.is_file():
        try:
            test_summary = _parse_junit(junit_path)
        except (ET.ParseError, OSError, ValueError) as error:
            junit_error = str(error)
    log_path = pytest_log or evidence_dir / "pytest.log"
    detail_warnings = details.get("warnings", [])
    warning_list = list(warnings or []) + list(detail_warnings)
    warning_list.extend(_pytest_warnings(log_path))
    warning_count = len(warnings or []) + len(detail_warnings) + _pytest_warning_count(log_path)
    result = {
        "schema_version": SCHEMA_VERSION,
        "job_id": job_id,
        "status": status,
        "source_sha": source_sha,
        "required_files": required_files,
        "missing_files": missing_files,
        "test_summary": test_summary,
        "junit_parse_error": junit_error,
        "warnings": warning_list,
        "warning_count": warning_count,
        "skips": (test_summary or {}).get("skips", []),
        "details": details,
    }
    (evidence_dir / "result.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return result


def _find_result(
    evidence_root: Path, job_id: str
) -> tuple[Path | None, dict[str, Any] | None]:
    matches: list[tuple[Path, dict[str, Any]]] = []
    for path in evidence_root.rglob("result.json"):
        try:
            payload = _read_json(path)
        except (OSError, json.JSONDecodeError, ValueError):
            continue
        if payload.get("job_id") == job_id:
            matches.append((path, payload))
    if len(matches) != 1:
        return None, None
    return matches[0]


def _add_detail_blockers(
    job_id: str,
    details: dict[str, Any],
    blockers: list[str],
) -> None:
    if job_id == "repository_checks":
        for section in ("lint", "pytest"):
            if details.get(section, {}).get("status") != "passed":
                blockers.append(f"{job_id}: {section} did not record a pass.")
        if details.get("expensive_model_training_performed") is not False:
            blockers.append(f"{job_id}: expensive model training was not explicitly excluded.")
        if details.get("synthetic_unit_model_fits_performed") is not True:
            blockers.append(
                f"{job_id}: synthetic unit-test model fitting was not "
                "transparently recorded."
            )
        if details.get("raw_data_analysis_performed") is not False:
            blockers.append(f"{job_id}: raw-data analysis was not explicitly excluded.")
        if details.get("final_test_accessed") is not False:
            blockers.append(f"{job_id}: final-test access boundary is missing or false.")

    if job_id == "independent_validation":
        boundaries = details.get("boundaries", {})
        if boundaries.get("final_test_accessed") is not False:
            blockers.append(f"{job_id}: final-test access boundary is missing or false.")
        if (
            boundaries.get("expensive_model_training_performed") is not False
            or boundaries.get("raw_data_analysis_performed") is not False
        ):
            blockers.append(
                f"{job_id}: expensive training or raw-data analysis was not "
                "explicitly excluded."
            )
        if boundaries.get("synthetic_unit_model_fits_performed") is not True:
            blockers.append(
                f"{job_id}: synthetic unit-test model fitting was not "
                "transparently recorded."
            )

    if job_id == "serving_compatibility":
        provenance = details.get("artifact_provenance", {})
        for key, expected in CANONICAL_TRAINING.items():
            if provenance.get(key) != expected:
                blockers.append(
                    f"{job_id}: canonical artifact provenance mismatch for {key}."
                )
        for key in ("run_metadata_verified", "artifact_metadata_verified", "checksum_verified"):
            if provenance.get(key) is not True:
                blockers.append(f"{job_id}: {key} is not verified.")
        if provenance.get("final_test_accessed") is not False:
            blockers.append(f"{job_id}: final-test access boundary is missing or false.")
        if details.get("compatibility", {}).get("all_three_models_passed") is not True:
            blockers.append(
                f"{job_id}: all three canonical model compatibility tests "
                "did not pass."
            )

    if job_id == "docker_smoke":
        smoke = details.get("docker_smoke", {})
        required_true = (
            "compose_config", "image_build", "model_files_not_embedded",
            "secrets_not_embedded", "non_root_runtime", "health", "readiness",
            "authenticated_model_info", "unauthenticated_request_rejected", "synthetic_prediction",
            "metadata_only_logging", "approval_withdrawal_fail_closed", "synthetic_only",
        )
        for key in required_true:
            if smoke.get(key) is not True:
                blockers.append(f"{job_id}: required smoke assertion {key} is not true.")
        if smoke.get("container_uid") != 10001:
            blockers.append(f"{job_id}: container UID is not the expected non-root UID 10001.")
        if (
            not isinstance(smoke.get("image_size_bytes"), int)
            or smoke["image_size_bytes"] >= 1_000_000_000
        ):
            blockers.append(f"{job_id}: Docker image size is missing or exceeds the 1 GB limit.")

    if job_id == "monitoring_scenarios":
        monitoring = details.get("monitoring", {})
        observed = set(monitoring.get("scenario_names", []))
        expected = set(MONITORING_SCENARIOS)
        if observed != expected:
            blockers.append(
                f"{job_id}: scenario set mismatch; "
                f"expected {sorted(expected)}, got {sorted(observed)}."
            )
        if monitoring.get("scenario_count") != len(MONITORING_SCENARIOS):
            blockers.append(f"{job_id}: scenario count is not {len(MONITORING_SCENARIOS)}.")
        if monitoring.get("all_simulated") is not True:
            blockers.append(f"{job_id}: not all monitoring scenarios are explicitly simulated.")
        if monitoring.get("all_thresholds_provisional") is not True:
            blockers.append(f"{job_id}: monitoring thresholds are not all marked provisional.")
        if monitoring.get("all_advisory_only") is not True:
            blockers.append(f"{job_id}: monitoring impact is not explicitly advisory-only.")

    if job_id == "data_quality":
        data_quality = details.get("data_quality", {})
        if data_quality.get("synthetic_only") is not True:
            blockers.append(f"{job_id}: missingness evidence is not explicitly synthetic-only.")
        if data_quality.get("final_test_accessed") is not False:
            blockers.append(f"{job_id}: final-test access boundary is missing or false.")
        if data_quality.get("model_retrained") is not False:
            blockers.append(f"{job_id}: model retraining was not explicitly excluded.")
        if data_quality.get("stale_static_cross_component_metadata_excluded") is not True:
            blockers.append(
                f"{job_id}: historical hard-coded handoff metadata was "
                "not explicitly excluded."
            )

    if job_id == "security_sbom":
        security = details.get("security", {})
        if security.get("security_gate") != "passed":
            blockers.append(f"{job_id}: dependency security gate did not pass.")
        if security.get("vulnerability_count") != 0:
            blockers.append(
                f"{job_id}: runtime dependency scan reported vulnerabilities "
                "or an unknown count."
            )
        if (
            not isinstance(security.get("audited_dependency_count"), int)
            or security["audited_dependency_count"] < 1
        ):
            blockers.append(
                f"{job_id}: runtime dependency audit covered no packages "
                "or has an unknown count."
            )
        if (
            not isinstance(security.get("sbom_component_count"), int)
            or security["sbom_component_count"] < 1
        ):
            blockers.append(f"{job_id}: SBOM component count is missing or empty.")
        if security.get("sbom_format") != "CycloneDX":
            blockers.append(f"{job_id}: SBOM format is not verified as CycloneDX.")
        if security.get("development_audit_complete") is not True:
            blockers.append(
                f"{job_id}: development dependency audit is incomplete or inconsistent."
            )
        development_count = security.get("development_vulnerability_count")
        if not isinstance(development_count, int) or development_count < 0:
            blockers.append(
                f"{job_id}: development dependency inventory count is missing."
            )
        if not isinstance(
            security.get("unapproved_development_vulnerabilities"), list
        ):
            blockers.append(
                f"{job_id}: development advisory disposition is missing."
            )
        elif security["unapproved_development_vulnerabilities"]:
            blockers.append(
                f"{job_id}: unapproved development dependency advisories remain."
            )
        if development_count > 0:
            migration = security.get("development_migration", {})
            if (
                migration.get("original_package") != "orjson"
                or migration.get("replacement_package") != "meteorjson"
                or migration.get("compatibility_shim_verified") is not True
                or migration.get("temporary_maintenance_until") != "2027-05-31"
            ):
                blockers.append(
                    f"{job_id}: vulnerable development dependency migration "
                    "is not verified or is outside its documented maintenance window."
                )
            exceptions = security.get("development_only_exceptions", [])
            exception_ids = {
                item.get("id") for item in exceptions if isinstance(item, dict)
            }
            expected_ids = {
                "PYSEC-2026-4403",
                "PYSEC-2026-4404",
                "PYSEC-2026-4405",
                "PYSEC-2026-4406",
            }
            if (
                len(exceptions) != 4
                or exception_ids != expected_ids
                or any(
                    item.get("package") != "orjson"
                    or item.get("version") != "3.13.0"
                    for item in exceptions
                    if isinstance(item, dict)
                )
            ):
                blockers.append(
                    f"{job_id}: development migration exception set is not exact."
                )

    if job_id == "model_decision_fairness":
        boundaries = details.get("boundaries", {})
        for key in (
            "final_test_accessed",
            "calibration_fitted",
            "serving_calibrator_fitted",
            "operating_threshold_selected_or_recommended",
            "production_champion_declared", "fairness_certification",
        ):
            if boundaries.get(key) is not False:
                blockers.append(f"{job_id}: safeguard {key} is missing or not false.")


def build_summary(
    expected_sha: str,
    needs: dict[str, Any],
    evidence_root: Path,
    output_dir: Path,
) -> dict[str, Any]:
    blockers: list[str] = []
    warnings: list[dict[str, str]] = []
    allowed_skips: list[dict[str, str]] = []
    job_summaries: dict[str, Any] = {}

    for job_id in REQUIRED_JOBS:
        need = needs.get(job_id)
        needs_status = need.get("result") if isinstance(need, dict) else None
        if needs_status != "success":
            blockers.append(
                f"{job_id}: required GitHub job result is {needs_status or 'missing'}, not success."
            )

        result_path, result = _find_result(evidence_root, job_id)
        if result_path is None or result is None:
            blockers.append(f"{job_id}: missing or duplicate required evidence result artifact.")
            job_summaries[job_id] = {
                "needs_status": needs_status,
                "result_status": "missing",
                "source_sha": None,
                "test_summary": None,
                "warnings": [],
                "skips": [],
                "missing_files": list(REQUIRED_FILES[job_id]),
            }
            continue

        evidence_dir = result_path.parent
        result_status = result.get("status")
        result_sha = result.get("source_sha")
        if result_status != "success":
            blockers.append(f"{job_id}: recorded job status is {result_status}, not success.")
        if result_sha != expected_sha:
            blockers.append(
                f"{job_id}: source SHA mismatch ({result_sha or 'missing'} != {expected_sha})."
            )

        missing_files = list(result.get("missing_files", []))
        declared_files = set(result.get("required_files", []))
        undeclared_files = set(REQUIRED_FILES[job_id]) - declared_files
        if undeclared_files:
            blockers.append(
                f"{job_id}: evidence result omitted required file declarations: "
                f"{sorted(undeclared_files)}."
            )
        for relative in REQUIRED_FILES[job_id]:
            if not (evidence_dir / relative).is_file() and relative not in missing_files:
                missing_files.append(relative)
        environment_path = evidence_dir / "environment.json"
        try:
            environment = _read_json(environment_path) if environment_path.is_file() else {}
        except (OSError, json.JSONDecodeError, ValueError):
            environment = {}
            blockers.append(f"{job_id}: runtime environment metadata is unreadable.")
        if environment.get("source_sha") != expected_sha:
            blockers.append(f"{job_id}: runtime environment source SHA is missing or mismatched.")
        if missing_files:
            blockers.append(
                f"{job_id}: required evidence files are missing: "
                f"{sorted(missing_files)}."
            )
        if result.get("junit_parse_error"):
            blockers.append(f"{job_id}: JUnit evidence could not be parsed.")
        test_summary = result.get("test_summary")
        if test_summary and (test_summary.get("failures", 0) or test_summary.get("errors", 0)):
            blockers.append(f"{job_id}: JUnit evidence contains failed or errored tests.")

        job_warnings = result.get("warnings", [])
        for warning in job_warnings:
            warnings.append({"job_id": job_id, "message": str(warning)})

        job_skips = result.get("skips", [])
        for skip in job_skips:
            reason = str(skip.get("reason", ""))
            entry = {
                "job_id": job_id,
                "test": str(skip.get("test", "")),
                "reason": reason,
            }
            if reason in ALLOWED_SKIP_REASONS.get(job_id, set()):
                allowed_skips.append(entry)
            else:
                blockers.append(
                    f"{job_id}: unapproved skipped test {entry['test']}: {reason}"
                )

        details = result.get("details", {})
        _add_detail_blockers(job_id, details, blockers)
        if (
            job_id == "serving_compatibility"
            and details.get("artifact_provenance", {}).get("consumer_source_sha")
            != expected_sha
        ):
            blockers.append(
                f"{job_id}: canonical artifact consumer source SHA is "
                "missing or mismatched."
            )
        if (
            job_id == "monitoring_scenarios"
            and details.get("monitoring", {}).get("source_commit") != expected_sha
        ):
            blockers.append(f"{job_id}: monitoring summary source commit is missing or mismatched.")
        job_summaries[job_id] = {
            "needs_status": needs_status,
            "result_status": result_status,
            "source_sha": result_sha,
            "test_summary": test_summary,
            "warnings": job_warnings,
            "skips": job_skips,
            "missing_files": missing_files,
            "environment": environment,
            "warning_count": result.get("warning_count", len(job_warnings)),
            "details": details,
        }

    summary = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_sha": expected_sha,
        "acceptance_status": "passed" if not blockers else "blocked",
        "required_jobs": list(REQUIRED_JOBS),
        "jobs": job_summaries,
        "runtime_environments": {
            job_id: item.get("environment", {})
            for job_id, item in job_summaries.items()
            if item.get("environment")
        },
        "counts": {
            "required_jobs": len(REQUIRED_JOBS),
            "jobs_with_success_status": sum(
                item.get("needs_status") == "success"
                and item.get("result_status") == "success"
                for item in job_summaries.values()
            ),
            "warnings": sum(
                item.get("warning_count", len(item.get("warnings", [])))
                for item in job_summaries.values()
            ),
            "allowed_skips": len(allowed_skips),
            "blockers": len(blockers),
        },
        "warnings": warnings,
        "allowed_skips": allowed_skips,
        "blockers": blockers,
        "safeguards": {
            "final_test_accessed": False,
            "project_model_retrained": False,
            "synthetic_unit_model_fits_performed": True,
            "raw_calibration_diagnostics_on_synthetic_fixtures": True,
            "serving_calibrator_fitted": False,
            "calibration_decision_made": False,
            "operating_threshold_selected_or_recommended": False,
            "production_champion_declared": False,
            "fairness_certification": False,
            "production_monitoring_claimed": False,
            "deployment_authorization_granted": False,
        },
        "limitations": [
            "This is a repository release-acceptance test suite, not production approval.",
            (
                "Monitoring inputs and Docker traffic are synthetic; unit tests may "
                "fit small synthetic models and compute raw calibration diagnostics, "
                "but no serving calibrator or production decisions are made."
            ),
            (
                "A passing workflow does not establish regulatory compliance, a "
                "champion model, calibration approval, serving approval or "
                "deployment authorization."
            ),
        ],
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    if evidence_root.exists():
        evidence_target = output_dir / "evidence"
        if evidence_target.exists():
            shutil.rmtree(evidence_target)
        shutil.copytree(evidence_root, evidence_target)
    (output_dir / "acceptance-summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_dir / "acceptance-summary.md").write_text(
        render_markdown(summary), encoding="utf-8"
    )
    return summary


def render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# CreditGuard integrated release acceptance",
        "",
        f"- **Disposition:** {summary['acceptance_status'].upper()}",
        f"- **Source commit:** {summary['source_sha']}",
        f"- **Generated (UTC):** {summary['generated_at_utc']}",
        (
            f"- **Required jobs:** "
            f"{summary['counts']['jobs_with_success_status']}/"
            f"{summary['counts']['required_jobs']} successful"
        ),
        f"- **Warnings:** {summary['counts']['warnings']}",
        f"- **Allowed explicit skips:** {summary['counts']['allowed_skips']}",
        f"- **Blockers:** {summary['counts']['blockers']}",
        "",
        "## Required job evidence",
        "",
        "| Job | GitHub result | Recorded result | Tests | Warnings | Skips |",
        "|---|---|---|---:|---:|---:|",
    ]
    for job_id in REQUIRED_JOBS:
        job = summary["jobs"][job_id]
        tests = job.get("test_summary") or {}
        test_count = tests.get("tests", "—")
        warning_count = job.get("warning_count", len(job.get("warnings", [])))
        skip_count = len(job.get("skips", []))
        lines.append(
            f"| {job_id} | {job.get('needs_status')} | "
            f"{job.get('result_status')} | {test_count} | "
            f"{warning_count} | {skip_count} |"
        )

    lines.extend(["", "## Runtime environments", ""])
    lines.extend([
        "| Job | Python | Requirements manifest | Resolved packages file |",
        "|---|---|---|---|",
    ])
    for job_id in REQUIRED_JOBS:
        environment = summary.get("runtime_environments", {}).get(job_id, {})
        lines.append(
            f"| {job_id} | {environment.get('python_version', 'missing')} | "
            f"{environment.get('requirements_manifest', 'missing')} | "
            f"{environment.get('resolved_packages_file', 'missing')} |"
        )

    serving = summary["jobs"].get("serving_compatibility", {}).get("details", {}).get(
        "artifact_provenance", {}
    )
    if serving:
        lines.extend([
            "",
            "## Canonical serving artifact provenance",
            "",
            f"- Producer run: {serving.get('run_id')}",
            f"- Artifact ID/name: {serving.get('artifact_id')} / {serving.get('artifact_name')}",
            f"- Producer commit: {serving.get('producer_head_sha')}",
            f"- Archive SHA-256: {serving.get('archive_sha256')}",
        ])

    monitoring = summary["jobs"].get("monitoring_scenarios", {}).get("details", {}).get(
        "monitoring", {}
    )
    if monitoring:
        lines.extend([
            "",
            "## Deterministic monitoring simulations",
            "",
            (
                f"All {monitoring.get('scenario_count', 0)} scenarios were "
                "explicitly marked simulated; thresholds remained provisional "
                "and diagnostic impact advisory-only."
            ),
            "",
            "| Scenario | Amber | Red |",
            "|---|---:|---:|",
        ])
        for scenario in monitoring.get("scenarios", []):
            lines.append(
                f"| {scenario.get('name')} | {scenario.get('amber')} | {scenario.get('red')} |"
            )

    security = summary["jobs"].get("security_sbom", {}).get("details", {}).get("security", {})
    if security:
        lines.extend([
            "",
            "## Dependency and SBOM checks",
            "",
            f"- Security gate: {security.get('security_gate')}",
            (
                f"- Serving-runtime vulnerabilities: "
                f"{security.get('vulnerability_count')}"
            ),
            (
                f"- Development-only advisory records: "
                f"{security.get('development_vulnerability_count')}"
            ),
            (
                f"- Development-only documented exceptions: "
                f"{len(security.get('development_only_exceptions', []))}"
            ),
            (
                f"- SBOM format/components: {security.get('sbom_format')} / "
                f"{security.get('sbom_component_count')}"
            ),
        ])

    lines.extend(["", "## Warnings", ""])
    if summary["warnings"]:
        lines.extend(
            f"- [{item['job_id']}] {item['message']}" for item in summary["warnings"]
        )
    else:
        lines.append("- None recorded.")

    lines.extend(["", "## Explicitly allowed skips", ""])
    if summary["allowed_skips"]:
        lines.extend(
            f"- [{item['job_id']}] {item['test']}: {item['reason']}"
            for item in summary["allowed_skips"]
        )
    else:
        lines.append("- None.")

    lines.extend(["", "## Blockers", ""])
    if summary["blockers"]:
        lines.extend(f"- {item}" for item in summary["blockers"])
    else:
        lines.append("- None.")

    lines.extend([
        "",
        "## Safeguards and interpretation",
        "",
        (
            "No final-test outcomes were accessed; no controlled model retraining, "
            "serving-calibrator fit, calibration decision, operating-threshold "
            "selection/recommendation, production-champion declaration or fairness "
            "certification was performed. "
            "Unit tests may fit small synthetic models and compute raw calibration "
            "diagnostics on synthetic fixtures only. "
            "Monitoring and Docker checks use synthetic inputs. "
            "A passing result is not production monitoring, real lending approval, "
            "regulatory compliance or deployment authorization."
        ),
        "",
    ])
    return "\n".join(lines)


def _parse_needs(raw: str) -> dict[str, Any]:
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError("The GitHub needs payload must be a JSON object.")
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    environment_parser = subparsers.add_parser("record-environment")
    environment_parser.add_argument("--evidence-dir", type=Path, required=True)
    environment_parser.add_argument("--source-sha", required=True)
    environment_parser.add_argument("--requirements-manifest", required=True)

    record_parser = subparsers.add_parser("record-job")
    record_parser.add_argument("--job-id", required=True, choices=REQUIRED_JOBS)
    record_parser.add_argument("--source-sha", required=True)
    record_parser.add_argument("--evidence-dir", type=Path, required=True)
    record_parser.add_argument("--status", required=True)
    record_parser.add_argument("--details-file", type=Path)
    record_parser.add_argument("--junit-file", type=Path)
    record_parser.add_argument("--pytest-log", type=Path)
    record_parser.add_argument("--warning", action="append", default=[])

    summary_parser = subparsers.add_parser("summarize")
    summary_parser.add_argument("--expected-sha", required=True)
    summary_parser.add_argument("--needs-json", required=True)
    summary_parser.add_argument("--evidence-root", type=Path, required=True)
    summary_parser.add_argument("--output-dir", type=Path, required=True)

    gate_parser = subparsers.add_parser("gate")
    gate_parser.add_argument("--summary-file", type=Path, required=True)

    args = parser.parse_args()
    if args.command == "record-environment":
        record_environment(args.evidence_dir, args.source_sha, args.requirements_manifest)
        return 0
    if args.command == "record-job":
        record_job(
            args.job_id,
            args.source_sha,
            args.evidence_dir,
            args.status,
            details_file=args.details_file,
            junit_file=args.junit_file,
            pytest_log=args.pytest_log,
            warnings=args.warning,
        )
        return 0
    if args.command == "summarize":
        summary = build_summary(
            args.expected_sha,
            _parse_needs(args.needs_json),
            args.evidence_root,
            args.output_dir,
        )
        print(json.dumps(summary["counts"], sort_keys=True))
        return 0
    if args.command == "gate":
        summary = _read_json(args.summary_file)
        if summary.get("acceptance_status") != "passed" or summary.get("blockers"):
            print("Release acceptance gate failed closed.", file=sys.stderr)
            return 1
        print("All eight required jobs and evidence contracts passed.")
        return 0
    raise AssertionError("unreachable")


if __name__ == "__main__":
    raise SystemExit(main())
