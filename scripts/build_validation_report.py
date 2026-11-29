#!/usr/bin/env python3
"""Build a hash-indexed CreditGuard assessment report from completed local evidence.

This is a documentation/reporting step only. It does not select a production
model, fit calibration, set thresholds, certify fairness, or access test data.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mistune
from weasyprint import HTML

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from common.test_boundary import validate_test_boundary  # noqa: E402
from common.test_boundary_manifest import (  # noqa: E402
    scan_markdown_text,
    validate_markdown_artifact,
)


class ReportBuildError(ValueError):
    """Raised when required evidence is incomplete, altered, or unsafe."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ReportBuildError(f"{label} is missing or invalid: {path}") from error
    if not isinstance(value, dict):
        raise ReportBuildError(f"{label} must be a JSON object: {path}")
    return value


def require_file(path: Path, label: str) -> Path:
    if not path.is_file():
        raise ReportBuildError(f"Required {label} is missing: {path}")
    return path


def require_false(mapping: dict[str, Any], key: str, label: str) -> None:
    if mapping.get(key) is not False:
        raise ReportBuildError(f"{label} does not affirm {key}=false.")


def verify_core(core: Path) -> dict[str, Any]:
    evidence = core / "evidence"
    summary = read_json(
        require_file(evidence / "validation_summary.json", "core validation summary"),
        "Core summary",
    )
    checks = read_json(
        require_file(evidence / "validation_checks.json", "core validation checks"),
        "Core checks",
    )
    provenance = read_json(
        require_file(evidence / "provenance.json", "core provenance"),
        "Core provenance",
    )
    data_quality = read_json(
        require_file(evidence / "data_quality_checks.json", "core data-quality summary"),
        "Core data quality",
    )
    require_file(evidence / "candidate_metrics.csv", "core candidate metrics")
    require_file(evidence / "calibration_diagnostics.csv", "core calibration diagnostics")
    require_file(evidence / "candidate_comparisons.csv", "core candidate comparisons")
    input_manifest_path = require_file(
        core / "manifest.json", "independent-validation input manifest"
    )
    input_manifest = read_json(input_manifest_path, "Core input manifest")
    manifest_record = provenance.get("input_manifest")
    if not isinstance(manifest_record, dict):
        raise ReportBuildError("Core provenance lacks the input manifest hash.")
    if (
        manifest_record.get("path") != input_manifest_path.name
        or manifest_record.get("sha256") != sha256(input_manifest_path)
    ):
        raise ReportBuildError("Core input manifest hash does not match provenance.")

    sidecar_record = input_manifest.get("sidecar_manifest")
    if not isinstance(sidecar_record, dict):
        raise ReportBuildError("Core input manifest lacks its sidecar manifest reference.")
    sidecar_value = sidecar_record.get("path")
    if not isinstance(sidecar_value, str) or not sidecar_value.strip():
        raise ReportBuildError("Core sidecar manifest path is invalid.")
    sidecar_path = Path(sidecar_value)
    if sidecar_path.is_absolute():
        raise ReportBuildError("Core sidecar manifest path must be relative.")
    project_root = core.resolve().parents[2]
    resolved_sidecar = (core / sidecar_path).resolve()
    try:
        resolved_sidecar.relative_to(project_root)
    except ValueError as error:
        raise ReportBuildError("Core sidecar manifest path escapes the project root.") from error
    sidecar_manifest = read_json(
        require_file(resolved_sidecar, "core sidecar manifest"), "Core sidecar manifest"
    )
    expected_sidecar_hash = sidecar_record.get("sha256")
    provenance_sidecar = provenance.get("sidecar_manifest")
    if (
        not isinstance(expected_sidecar_hash, str)
        or sha256(resolved_sidecar) != expected_sidecar_hash
        or not isinstance(provenance_sidecar, dict)
        or provenance_sidecar.get("sha256") != expected_sidecar_hash
    ):
        raise ReportBuildError("Core sidecar manifest hash does not match provenance.")

    if summary.get("status") != "completed":
        raise ReportBuildError(
            "Core independent validation is not completed: "
            f"{summary.get('status')!r}."
        )
    if checks.get("status") != "PASS":
        raise ReportBuildError(f"Core validation checks are not PASS: {checks.get('status')!r}.")
    require_false(summary, "test_data_loaded", "Core validation summary")
    require_false(summary, "candidate_selection_performed", "Core validation summary")
    require_false(summary, "production_champion_selected", "Core validation summary")
    require_false(summary, "calibrator_fitted", "Core validation summary")
    require_false(summary, "operating_threshold_changed", "Core validation summary")
    require_false(provenance, "test_data_loaded", "Core validation provenance")
    require_false(data_quality, "test_data_loaded", "Core data-quality summary")
    require_false(checks, "test_data_loaded", "Core validation checks")
    require_false(checks, "test_data_accessed", "Core validation checks")

    expected = provenance.get("evidence_outputs")
    if not isinstance(expected, dict) or not expected:
        raise ReportBuildError("Core provenance has no evidence_outputs hash map.")
    for name, digest in expected.items():
        if not isinstance(name, str) or Path(name).name != name:
            raise ReportBuildError("Core evidence output contains an unsafe path.")
        path = require_file(evidence / name, f"core output {name}")
        if sha256(path) != digest:
            raise ReportBuildError(f"Core evidence hash mismatch: {name}")
    return {
        "summary": summary,
        "checks": checks,
        "provenance": provenance,
        "data_quality": data_quality,
        "input_manifest": input_manifest,
        "sidecar_manifest": sidecar_manifest,
    }


def verify_challenge(challenge: Path) -> dict[str, Any]:
    summary = read_json(
        require_file(challenge / "summary.json", "conceptual-challenge summary"),
        "Challenge summary",
    )
    provenance = read_json(
        require_file(challenge / "provenance.json", "conceptual-challenge provenance"),
        "Challenge provenance",
    )
    manifest = read_json(
        require_file(
            challenge / "evidence_manifest.json",
            "conceptual-challenge evidence manifest",
        ),
        "Challenge evidence manifest",
    )
    if summary.get("status") != "completed_with_limitations":
        raise ReportBuildError(f"Conceptual challenge is incomplete: {summary.get('status')!r}.")
    require_false(summary, "test_data_used", "Conceptual challenge summary")
    boundary = provenance.get("execution_boundary")
    if not isinstance(boundary, dict):
        raise ReportBuildError("Conceptual challenge provenance lacks execution_boundary.")
    for key in (
        "test_data_opened",
        "test_labels_opened",
        "test_predictions_opened",
        "validation_prediction_parquet_opened",
    ):
        require_false(boundary, key, "Conceptual challenge provenance")

    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ReportBuildError("Conceptual challenge evidence manifest is empty.")
    manifest_hash = sha256(challenge / "evidence_manifest.json")
    if (
        summary.get("evidence_manifest_sha256") != manifest_hash
        or provenance.get("evidence_manifest_sha256") != manifest_hash
    ):
        raise ReportBuildError("Conceptual challenge evidence manifest hash is stale.")
    for relative, record in files.items():
        rel = Path(relative)
        if rel.is_absolute() or ".." in rel.parts or not isinstance(record, dict):
            raise ReportBuildError(
                "Conceptual challenge evidence manifest contains an unsafe path."
            )
        expected = record.get("sha256")
        path = require_file(challenge / rel, f"challenge evidence {relative}")
        if not isinstance(expected, str) or sha256(path) != expected:
            raise ReportBuildError(f"Conceptual challenge evidence hash mismatch: {relative}")
    return {"summary": summary, "provenance": provenance, "manifest": manifest}


def verify_fairness(fairness: Path) -> dict[str, Any]:
    summary = read_json(
        require_file(fairness / "summary.json", "candidate/fairness summary"),
        "Fairness summary",
    )
    provenance = read_json(
        require_file(fairness / "provenance.json", "candidate/fairness provenance"),
        "Fairness provenance",
    )
    manifest = read_json(
        require_file(
            fairness / "provenance_manifest.json",
            "candidate/fairness provenance manifest",
        ),
        "Fairness manifest",
    )
    candidate = read_json(
        require_file(fairness / "candidate_comparison.json", "candidate comparison"),
        "Candidate comparison",
    )
    findings = read_json(
        require_file(fairness / "findings.json", "fairness findings"),
        "Fairness findings",
    )
    require_file(fairness / "threshold_fairness_validation.csv", "subgroup threshold diagnostics")
    require_file(fairness / "subgroup_risk_profiles.csv", "subgroup risk profiles")
    require_file(
        fairness / "subgroup_calibration_assessment.csv",
        "subgroup calibration diagnostics",
    )
    if summary.get("status") != "completed":
        raise ReportBuildError(
            "Candidate/fairness diagnostics are incomplete: "
            f"{summary.get('status')!r}."
        )
    require_false(summary, "final_test_accessed", "Fairness summary")
    require_false(summary, "production_champion_declared", "Fairness summary")
    require_false(summary, "fairness_certification", "Fairness summary")
    require_false(provenance, "test_rows_or_outcomes_read", "Fairness provenance")
    require_false(provenance, "production_champion_declared", "Fairness provenance")
    require_false(provenance, "fairness_certification", "Fairness provenance")

    expected = manifest.get("output_sha256")
    if not isinstance(expected, dict) or not expected:
        raise ReportBuildError("Fairness provenance manifest has no output_sha256 map.")
    project_root = fairness.resolve().parents[2]
    for relative, digest in expected.items():
        rel = Path(relative)
        if rel.is_absolute() or ".." in rel.parts:
            raise ReportBuildError("Fairness provenance contains an unsafe output path.")
        path = require_file(project_root / rel, f"fairness output {relative}")
        if not isinstance(digest, str) or sha256(path) != digest:
            raise ReportBuildError(f"Fairness output hash mismatch: {relative}")
    return {
        "summary": summary,
        "provenance": provenance,
        "candidate": candidate,
        "findings": findings,
        "manifest": manifest,
    }


def verify_cross_component_lineage(
    core: dict[str, Any],
    challenge: dict[str, Any],
    fairness: dict[str, Any],
) -> dict[str, str]:
    """Require all evidence components to refer to the same source and split."""
    sidecar = core["sidecar_manifest"]
    challenge_provenance = challenge["provenance"]
    challenge_sidecars = challenge_provenance.get("sidecars")
    if not isinstance(challenge_sidecars, dict):
        raise ReportBuildError("Conceptual challenge provenance lacks sidecar lineage.")
    challenge_manifest = challenge_sidecars.get("manifest")
    if not isinstance(challenge_manifest, dict):
        raise ReportBuildError("Conceptual challenge has no sidecar manifest lineage.")

    fairness_provenance = fairness["provenance"]
    dataset_hashes = {
        "core_summary": core["summary"].get("source_dataset_sha256"),
        "core_sidecar": sidecar.get("source_dataset_sha256"),
        "challenge": challenge_provenance.get("dataset_sha256"),
        "challenge_sidecar": challenge_manifest.get("source_dataset_sha256"),
        "fairness": fairness_provenance.get("dataset_sha256"),
    }
    if any(not isinstance(value, str) or len(value) != 64 for value in dataset_hashes.values()):
        raise ReportBuildError("A validation component is missing its dataset SHA256 lineage.")
    if len(set(dataset_hashes.values())) != 1:
        raise ReportBuildError("Core, challenge and fairness evidence use different datasets.")

    partitions = sidecar.get("partitions")
    challenge_partitions = challenge_manifest.get("partitions")
    if not isinstance(partitions, dict) or not isinstance(challenge_partitions, dict):
        raise ReportBuildError("Sidecar partition lineage is missing.")
    split_hashes: dict[str, str] = {}
    for split, fairness_key in (
        ("train", "training_split_sha256"),
        ("validation", "validation_split_sha256"),
    ):
        metadata = partitions.get(split)
        challenge_metadata = challenge_partitions.get(split)
        if not isinstance(metadata, dict) or not isinstance(challenge_metadata, dict):
            raise ReportBuildError(f"Missing {split} split provenance.")
        expected = metadata.get("source_index_membership_sha256")
        challenge_expected = challenge_metadata.get("source_index_membership_sha256")
        fairness_expected = fairness_provenance.get(fairness_key)
        if (
            not isinstance(expected, str)
            or len(expected) != 64
            or not isinstance(challenge_expected, str)
            or len(challenge_expected) != 64
            or not isinstance(fairness_expected, str)
            or len(fairness_expected) != 64
        ):
            raise ReportBuildError(f"Incomplete {split} membership SHA256 lineage.")
        if len({expected, challenge_expected, fairness_expected}) != 1:
            raise ReportBuildError(f"Core, challenge and fairness {split} split hashes differ.")
        split_hashes[split] = expected

    revisions = {
        "core": core["summary"].get("validation_source_revision"),
        "challenge": challenge["summary"].get("source_revision"),
        "challenge_provenance": challenge_provenance.get("source_revision"),
        "fairness": fairness_provenance.get("source_commit"),
    }
    if any(not isinstance(value, str) or len(value) != 40 for value in revisions.values()):
        raise ReportBuildError("A validation component is missing its source Git revision.")
    if len(set(revisions.values())) != 1:
        raise ReportBuildError(
            "Core, challenge and fairness evidence use different source revisions."
        )

    return {
        "dataset_sha256": next(iter(dataset_hashes.values())),
        "training_split_sha256": split_hashes["train"],
        "validation_split_sha256": split_hashes["validation"],
        "source_revision": revisions["core"],
    }


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def git_revision(root: Path) -> str:
    """Resolve the exact local checkout before considering an explicit fallback."""
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    value = result.stdout.strip()
    if result.returncode == 0 and len(value) == 40:
        return value
    configured = os.environ.get("CREDITGUARD_SOURCE_REVISION")
    if configured and len(configured) == 40:
        return configured
    return "unavailable"


def md_table(headers: list[str], rows: list[list[Any]]) -> str:
    if not rows:
        return "_No rows were emitted._"
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        cells = (
            str(value).replace("|", "\\|").replace("\n", " ")
            for value in row
        )
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def build_markdown(
    revision: str,
    generated: str,
    core: dict[str, Any],
    challenge: dict[str, Any],
    fairness: dict[str, Any],
    lineage: dict[str, str],
    input_hashes: dict[str, str],
) -> str:
    core_summary = core["summary"]
    challenge_summary = challenge["summary"]
    fairness_summary = fairness["summary"]
    candidate_rows = csv_rows(Path(core["provenance"]["_core_evidence"]) / "candidate_metrics.csv")
    calibration_rows = csv_rows(
        Path(core["provenance"]["_core_evidence"])
        / "calibration_diagnostics.csv"
    )
    calibration = {row.get("candidate_id"): row for row in calibration_rows}
    metric_output = []
    for row in candidate_rows:
        cal = calibration.get(row.get("candidate_id"), {})
        metric_output.append([
            row.get("candidate_id", ""),
            row.get("roc_auc", ""),
            row.get("pr_auc", ""),
            row.get("brier_score", ""),
            row.get("log_loss", ""),
            cal.get("calibration_intercept", ""),
            cal.get("calibration_slope", ""),
            cal.get("converged", ""),
        ])
    fairness_candidate = fairness["candidate"]
    selected = fairness_candidate.get("selected_development_candidate", "not stated")
    criteria_applied = core_summary.get("registered_criteria", {}).get(
        "criteria_applied_to_select_candidate"
    )
    groups = fairness_summary.get("groupings", [])
    challenge_ablation = challenge_summary.get("feature_ablation", [])
    direction = challenge_summary.get("repayment_direction_summary", [])
    evidence_rows = [[name, digest] for name, digest in sorted(input_hashes.items())]

    lines = [
        "# CreditGuard — integrated model-risk assessment report",
        "",
        f"- Report generated (UTC): {generated}",
        f"- Source revision: `{revision}`",
        "- Scope: educational assessment using historical public credit-default data.",
        (
            "- Affiliation: independent portfolio project; not an American Express "
            "project or an institutional model validation."
        ),
        "",
        "## Executive assessment",
        "",
        (
            "The local pipeline completed core independent validation, "
            "conceptual-soundness challenge and candidate/subgroup diagnostics. This is "
            "a reproducible development assessment, not a model approval or production "
            "decision."
        ),
        "",
        (
            f"- Core validation status: **{core_summary.get('status')}**; validation "
            f"rows: {core_summary.get('validation_rows')}."
        ),
        (
            f"- Conceptual challenge status: **{challenge_summary.get('status')}**; "
            f"evidence outputs: {len(challenge_summary.get('output_files', []))}."
        ),
        (
            f"- Candidate/fairness status: **{fairness_summary.get('status')}**; "
            f"diagnostic development candidate: **{selected}**."
        ),
        (
            f"- Subgroup dimensions assessed: "
            f"{', '.join(map(str, groups)) if groups else 'see fairness summary'}."
        ),
        "",
        "## Core independent validation",
        "",
        (
            "The runner verified candidate artifacts and model manifests, dataset and "
            "split lineage, six train/validation sidecars, row-key alignment, "
            "duplicate-group separation, feature identity and serialization "
            "compatibility. Metrics below are descriptive validation diagnostics; "
            "registered acceptance rules are recorded but not used to approve or select "
            "a production model."
        ),
        "",
        md_table(
            [
                "Candidate",
                "ROC-AUC",
                "PR-AUC",
                "Brier",
                "Log loss",
                "Cal. intercept",
                "Cal. slope",
                "Converged",
            ],
            metric_output,
        ),
        "",
        "### Integrity and data quality",
        "",
        (
            f"- Training rows: {core['data_quality'].get('train', {}).get('rows')}; "
            f"validation rows: {core['data_quality'].get('validation', {}).get('rows')}."
        ),
        f"- Core integrity checks: **{core['checks'].get('status')}**.",
        (
            "- Criteria applied to select a candidate: "
            f"{criteria_applied}."
        ),
        (
            "- Calibration intercept/slope are diagnostics on raw probabilities; no "
            "serving calibrator is fitted."
        ),
        "",
        "## Conceptual soundness and effective challenge",
        "",
        f"- Repayment-direction challenge observations: {len(direction)}.",
        f"- Feature-group ablation rows: {len(challenge_ablation)}.",
        f"- SHAP support: `{challenge_summary.get('shap')}`.",
        (
            "- The challenge includes grouped/individual permutation stability, "
            "direction probes, SHAP, PDP/ICE, proxy-association screening and "
            "stress/sensitivity diagnostics."
        ),
        "",
        (
            "Interpretation is limited: permutation/SHAP are model explanations, not "
            "causal effects; PDP/ICE can generate off-manifold inputs for correlated "
            "variables; proxy association screening is descriptive; prior/covariate "
            "shift are assumptions rather than observed new-population performance."
        ),
        "",
        "## Candidate and subgroup diagnostics",
        "",
        (
            f"- Development candidate under the registered comparison rule: "
            f"**{selected}**. This is not a production champion."
        ),
        (
            f"- Threshold diagnostic points: {fairness_summary.get('threshold_count')}; "
            f"subgroup metric rows: {fairness_summary.get('subgroup_metric_rows')}; gap "
            f"rows: {fairness_summary.get('subgroup_gap_rows')}."
        ),
        (
            f"- Subgroup risk profiles: "
            f"{fairness_summary.get('subgroup_risk_profile_rows')}; subgroup calibration "
            f"profiles: {fairness_summary.get('subgroup_calibration_rows')}."
        ),
        (
            "- The threshold grid is descriptive only. No operating threshold is chosen "
            "or recommended."
        ),
        (
            "- Subgroup gaps and small-group estimates are diagnostic evidence, not a "
            "fairness certification or legal conclusion."
        ),
        "",
        "## Model-risk limitations and open questions",
        "",
        (
            "- The data are historical and geographically/product specific; results do "
            "not establish current-population or out-of-time performance."
        ),
        (
            "- Dataset representativeness, temporal stability, external validation, "
            "policy context and intended-use fit remain unresolved."
        ),
        (
            "- Small subgroup sizes, uncertainty, multiplicity and intersectional "
            "support limit fairness interpretation."
        ),
        (
            "- The report does not establish operational monitoring, incident handling, "
            "change control or production security readiness."
        ),
        (
            "- A development candidate is not approved for real lending use; no "
            "operating threshold, calibration policy or risk-band policy is established."
        ),
        "",
        "## Explicit control boundaries",
        "",
        "- Final-test rows, labels, predictions and outcomes were not read by these components.",
        "- No calibrator was fitted; no registered threshold was changed.",
        (
            "- No production champion was selected; no model, regulatory or fair-lending "
            "approval is claimed."
        ),
        "- No deployment or live lending use is authorized by this report.",
        "",
        "## Reproducibility and provenance",
        "",
        "The following top-level evidence inputs were hash-indexed when this report was built:",
        "",
        md_table(["Evidence file", "SHA-256"], evidence_rows),
        "",
        "Cross-component lineage verified:",
        "",
        md_table(
            ["Lineage item", "SHA-256 / Git revision"],
            [[name, value] for name, value in sorted(lineage.items())],
        ),
        "",
        (
            "The component-level manifests remain alongside their evidence outputs under "
            "`reports/validation/core`, `reports/validation/conceptual_challenge` and "
            "`reports/validation/fairness`."
        ),
        "",
        "**Disposition: NOT APPROVED FOR REAL LENDING USE.**",
        "",
    ]
    return "\n".join(lines)


def build_report(evidence_dir: Path, output_md: Path, output_pdf: Path) -> dict[str, Any]:
    evidence = evidence_dir.resolve()
    core_dir = evidence / "core"
    challenge_dir = evidence / "conceptual_challenge"
    fairness_dir = evidence / "fairness"
    core_evidence = core_dir / "evidence"

    core = verify_core(core_dir)
    challenge = verify_challenge(challenge_dir)
    fairness = verify_fairness(fairness_dir)
    lineage = verify_cross_component_lineage(core, challenge, fairness)
    core["provenance"]["_core_evidence"] = str(core_evidence)

    project_root = evidence.parents[1]
    boundary_path = require_file(
        evidence / "test_boundary_validation.json",
        "MR-11 complete-scope final-test export boundary manifest",
    )
    boundary = read_json(boundary_path, "MR-11 complete-scope boundary manifest")
    revision = git_revision(project_root)
    if boundary.get("status") != "PASS" or boundary.get("scope") != "complete":
        raise ReportBuildError("MR-11 complete-scope boundary validation did not PASS.")
    if boundary.get("source_revision") != revision:
        raise ReportBuildError("MR-11 boundary manifest source revision is stale.")
    for flag in (
        "final_test_outcomes_exported",
        "final_test_row_identifiers_exported",
        "test_data_accessed_for_performance",
    ):
        require_false(boundary, flag, "MR-11 boundary manifest")
    if boundary.get("strict_untouched_test_attestation") is not False:
        raise ReportBuildError("Strict untouched-test attestation must remain withheld.")

    boundary_files = boundary.get("files")
    if not isinstance(boundary_files, dict) or not boundary_files:
        raise ReportBuildError("MR-11 boundary manifest has no evidence hash map.")
    for relative, record in boundary_files.items():
        rel = Path(relative)
        if rel.is_absolute() or ".." in rel.parts or not isinstance(record, dict):
            raise ReportBuildError("MR-11 boundary manifest has an unsafe file path.")
        path = require_file(project_root / rel, f"MR-11 evidence file {relative}")
        if sha256(path) != record.get("sha256"):
            raise ReportBuildError(f"MR-11 evidence file SHA256 mismatch: {relative}")

    # Re-scan the live report tree immediately before rendering. This catches
    # prohibited files added after the complete-scope manifest was generated.
    live_boundary = validate_test_boundary(evidence)
    if live_boundary.get("passed") is not True:
        raise ReportBuildError(
            "Final-test evidence boundary validation failed before report generation."
        )
    for artifact_path in evidence.rglob("*"):
        if artifact_path.is_file() and artifact_path.suffix.casefold() in {
            ".md", ".txt", ".html"
        }:
            validate_markdown_artifact(artifact_path)

    input_hashes: dict[str, str] = {
        name: str(record["sha256"])
        for name, record in sorted(boundary_files.items())
    }
    input_hashes["reports/validation/test_boundary_validation.json"] = sha256(
        boundary_path
    )
    generated = datetime.now(timezone.utc).isoformat()
    markdown = build_markdown(
        revision, generated, core, challenge, fairness, lineage, input_hashes
    )
    mr11_section = (
        "## MR-11 — final-test export boundary\\n\\n"
        "**Current export gate: PASS.** The complete scan checked "
        f"{len(boundary_files)} generated evidence files.\\n\\n"
        "- **Historical defect-containing files:** the earlier exporter wrote final-test "
        "target summaries and/or test row/group identifiers into split_manifest.json, "
        "data_quality_summary.json, split_indices.csv, split_summary.csv, "
        "duplicate_group_audit.csv and seed_split_diagnostics.csv. Whole-source EDA "
        "tables/figures also contained target/outcome summaries. Historical workflow "
        "46263297692, artifact 15312506836, is forensic history and is not current "
        "distributable evidence.\\n"
        "- **Sanitized distributable evidence:** the current split/DQ exports retain "
        "test row count, configured share, opaque membership SHA-256 and "
        "outcome-summary-withheld flag only. No test source-row indices, row keys, "
        "customer IDs, duplicate-group IDs, labels, default counts/rates or outcome "
        "summaries are exported. EDA outputs exclude target/outcome statistics.\\n"
        "- **Corrected exporter implementation:** src/development/data.py, "
        "src/common/data_audit.py, scripts/export_validation_sidecars.py and "
        "scripts/run_eda.py; enforcement and hashing are in "
        "src/common/test_boundary.py, src/common/test_boundary_manifest.py and "
        "scripts/validate_test_boundary.py.\\n"
        "- **Synthetic redaction-test results:** prohibited nested/flattened JSON/CSV "
        "fields and test-tagged rows are rejected; a corrected fixture with only "
        "test count/hash/withheld metadata passes. No historical test outcomes are "
        "used in these synthetic tests.\\n"
        "- **Remaining limitations:** the original split allocation is stratified, "
        "so strict untouched-test attestation is withheld. No final-test performance "
        "metrics are generated or inspected. Historical copies are not retroactively "
        "sanitized. No DVC remote is configured; DVC cache outputs remain local.\\n\\n"
    )
    markdown = markdown.replace(
        "## Explicit control boundaries",
        mr11_section + "## Explicit control boundaries",
    )
    markdown = markdown.replace(
        "- Final-test rows, labels, predictions and outcomes were not read by these components.",
        (
            "- No final-test performance metrics were generated or inspected. The reserved "
            "final-test partition is never supplied to training, core validation, conceptual "
            "challenge, fairness diagnostics or reporting. The split is stratified, so strict "
            "untouched-test attestation is not claimed."
        ),
    )
    markdown_issues = scan_markdown_text(markdown, source="validation_report.md")
    if markdown_issues:
        raise ReportBuildError(
            "Generated Markdown violates the MR-11 evidence boundary: "
            + "; ".join(markdown_issues)
        )
    markdown_renderer = mistune.create_markdown(plugins=["table"])
    html_body = markdown_renderer(markdown)
    stylesheet = """
    @page {
        size: A4;
        margin: 18mm 16mm;
        @bottom-right {
            content: "CreditGuard | Page " counter(page);
            font-size: 8pt;
            color: #667085;
        }
    }
    body { font-family: Arial, sans-serif; color: #17212b; font-size: 10pt; line-height: 1.45; }
    h1 { font-size: 21pt; color: #12324a; }
    h2 { font-size: 15pt; color: #174b6b; margin-top: 20pt; }
    h3 { font-size: 12pt; } table { border-collapse: collapse; width: 100%; font-size: 8pt; }
    th, td { border: 1px solid #cbd5df; padding: 5px; text-align: left; }
    th { background: #eaf1f6; }
    code { font-family: monospace; font-size: 8pt; overflow-wrap: anywhere; }
    """
    html_doc = (
        "<!doctype html><html><head><meta charset='utf-8'>"
        f"<style>{stylesheet}</style></head><body>{html_body}</body></html>"
    )
    output_md = output_md.resolve()
    output_pdf = output_pdf.resolve()
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_pdf.parent.mkdir(parents=True, exist_ok=True)

    manifest_path = output_md.with_name("validation_report_manifest.json")
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "generated_at_utc": generated,
        "source_revision": revision,
        "status": "complete_educational_assessment_evidence",
        "components": {
            "core_validation": core["summary"].get("status"),
            "conceptual_challenge": challenge["summary"].get("status"),
            "candidate_fairness": fairness["summary"].get("status"),
        },
        "cross_component_lineage": lineage,
        "test_data_loaded": False,
        "calibrator_fitted": False,
        "production_champion_selected": False,
        "fairness_certification": False,
        "test_boundary": {
            "status": boundary.get("status"),
            "scope": boundary.get("scope"),
            "source_revision": boundary.get("source_revision"),
            "manifest_sha256": sha256(boundary_path),
            "files_checked": len(boundary_files),
            "final_test_outcomes_exported": False,
            "final_test_row_identifiers_exported": False,
            "test_data_accessed_for_performance": False,
            "strict_untouched_test_attestation": False,
        },
        "dvc_remote_configured": False,
        "input_files": {
            name: {
                "sha256": digest,
                "size_bytes": (project_root / name).stat().st_size,
            }
            for name, digest in sorted(input_hashes.items())
        },
        "outputs": {
            "markdown": output_md.name,
            "pdf": output_pdf.name,
        },
    }

    with tempfile.TemporaryDirectory(prefix="creditguard-report-") as temp_dir:
        temp = Path(temp_dir)
        temp_md = temp / "validation_report.md"
        temp_pdf = temp / "validation_report.pdf"
        temp_manifest = temp / "validation_report_manifest.json"
        temp_md.write_text(markdown, encoding="utf-8")
        HTML(string=html_doc, base_url=str(evidence)).write_pdf(str(temp_pdf))
        manifest["outputs"]["markdown_sha256"] = sha256(temp_md)
        manifest["outputs"]["pdf_sha256"] = sha256(temp_pdf)
        temp_manifest.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        output_md.write_bytes(temp_md.read_bytes())
        output_pdf.write_bytes(temp_pdf.read_bytes())
        manifest_path.write_bytes(temp_manifest.read_bytes())
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    parser.add_argument("--output-pdf", type=Path, required=True)
    args = parser.parse_args()
    try:
        manifest = build_report(args.evidence_dir, args.output_md, args.output_pdf)
    except (OSError, ValueError, ReportBuildError) as error:
        print(f"BLOCKED: {error}", file=sys.stderr)
        return 2
    print(
        f"Report generated from {len(manifest['input_files'])} hash-verified evidence files "
        f"at source revision {manifest['source_revision']}."
    )
    print(f"Markdown: {args.output_md}")
    print(f"PDF: {args.output_pdf}")
    print(f"Manifest: {args.output_md.with_name('validation_report_manifest.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
