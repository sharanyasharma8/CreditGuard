"""MR-11 evidence-scan orchestration and hash-bound boundary manifests."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

from common.test_boundary import (
    FinalTestBoundaryViolation,
    _scan_json,
    validate_test_boundary,
)

_IDENTIFIERS = ("rowkey", "rowid", "rowindex", "sourcerowindex",
                "customerid", "clientid", "recordid", "duplicategroupid")
_OUTCOMES = ("target", "label", "outcome", "default", "event", "auc", "brier",
             "accuracy", "precision", "recall", "tpr", "fpr", "prediction",
             "probability", "metric")
_TEST_PARTITIONS = {"test", "testset", "testpartition", "finaltest", "finaltestset"}


def _normalise(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.casefold())


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_revision(root: Path) -> str:
    configured = os.environ.get("CREDITGUARD_SOURCE_REVISION")
    if configured and len(configured) == 40:
        return configured
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    revision = result.stdout.strip()
    if result.returncode != 0 or len(revision) != 40:
        raise FinalTestBoundaryViolation("Unable to identify the source Git revision.")
    return revision


def scan_markdown_text(content: str, *, source: str = "<markdown>") -> list[str]:
    """Reject table rows that contain final-test identifiers or outcome values."""
    lines = content.splitlines()
    issues: list[str] = []
    index = 0
    while index < len(lines) - 1:
        header = lines[index].strip()
        separator = lines[index + 1].strip()
        if not (header.startswith("|") and separator.startswith("|")):
            index += 1
            continue
        names = [
            cell.strip().strip(chr(96)).strip()
            for cell in header.strip("|").split("|")
        ]
        normalised = [_normalise(name) for name in names]
        separator_cells = [
            cell.strip().replace(":", "").replace("-", "")
            for cell in separator.strip("|").split("|")
        ]
        if not names or any(separator_cells):
            index += 1
            continue

        for name, key in zip(names, normalised, strict=True):
            is_test_field = key.startswith(("test", "finaltest"))
            if is_test_field and any(token in key for token in _IDENTIFIERS):
                issues.append(f"{source}:{index + 1}:{name}: final-test identifier field")
            if is_test_field and any(token in key for token in _OUTCOMES):
                issues.append(f"{source}:{index + 1}:{name}: final-test outcome field")

        split_index = next(
            (i for i, key in enumerate(normalised)
             if key in {"split", "datasplit", "partition", "datasetpartition"}),
            None,
        )
        identifier_indices = [
            i for i, key in enumerate(normalised)
            if any(token in key for token in _IDENTIFIERS)
        ]
        outcome_indices = [
            i for i, key in enumerate(normalised)
            if any(token in key for token in _OUTCOMES)
            and key != "outcomesummarywithheld"
        ]
        row_index = index + 2
        while row_index < len(lines) and lines[row_index].strip().startswith("|"):
            cells = [
                cell.strip()
                for cell in lines[row_index].strip().strip("|").split("|")
            ]
            if split_index is not None and split_index < len(cells):
                if _normalise(cells[split_index]) in _TEST_PARTITIONS:
                    for column in identifier_indices:
                        if column < len(cells):
                            issues.append(
                                f"{source}:{row_index + 1}:{names[column]}: "
                                "final-test row identifier"
                            )
                    for column in outcome_indices:
                        if column < len(cells) and cells[column]:
                            issues.append(
                                f"{source}:{row_index + 1}:{names[column]}: "
                                "final-test outcome value"
                            )
            row_index += 1
        index = row_index

    explicit_field = re.compile(
        r"(?i)\b(?:final_?test|test)_(?:row_?(?:id|key|index)|source_?row_?index|"
        r"target_?distribution|default_?(?:count|rate)|label_?distribution|"
        r"outcome_?(?:count|rate|distribution)|prediction_?metric)\b\s*[:=,|]"
    )
    for line_number, line in enumerate(lines, start=1):
        if explicit_field.search(line):
            issues.append(f"{source}:{line_number}: flattened final-test evidence field")
    return issues


def validate_markdown_artifact(path: Path) -> None:
    try:
        content = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise FinalTestBoundaryViolation(
            f"Cannot read generated Markdown artifact {path}: {error}"
        ) from error
    issues = scan_markdown_text(content, source=str(path))
    if issues:
        raise FinalTestBoundaryViolation("\n".join(issues))


def _collect_paths(directories: list[Path]) -> set[Path]:
    files: set[Path] = set()
    for directory in directories:
        files.update(path for path in directory.rglob("*") if path.is_file())
    return files


def create_test_boundary_manifest(
    project_root: str | Path,
    output_path: str | Path,
    *,
    scope: str,
) -> dict[str, Any]:
    """Scan required outputs and write a deterministic MR-11 file-hash manifest."""
    root = Path(project_root).resolve()
    if scope not in {"prepared", "complete"}:
        raise ValueError(f"Unsupported MR-11 scope: {scope}")

    output = Path(output_path)
    if not output.is_absolute():
        output = root / output
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.unlink(missing_ok=True)

    directories = [
        (root / "data" / "processed", True),
        (root / "reports" / "eda", False),
    ]
    if scope == "complete":
        directories.extend(
            [
                (root / "reports" / "tables", False),
                (root / "models", False),
                (root / "reports" / "validation", False),
            ]
        )

    checks: dict[str, Any] = {}
    paths: set[Path] = set()
    for directory, require_core in directories:
        if not directory.is_dir():
            raise FinalTestBoundaryViolation(
                f"Required evidence directory is missing: {directory.relative_to(root)}"
            )
        checks[directory.relative_to(root).as_posix()] = validate_test_boundary(
            directory,
            require_core_artifacts=require_core,
        )
        paths.update(path for path in directory.rglob("*") if path.is_file())

    extra_files: list[Path] = []
    if scope == "complete":
        extra_files = [
            root / "data" / "raw" / "dataset_manifest.json",
            root / "reports" / "training_run_provenance.json",
        ]
        required = [
            *extra_files,
            root / "reports" / "tables" / "model_cv_comparison.csv",
            root / "models" / "logistic_regression.joblib",
            root / "models" / "random_forest.joblib",
            root / "models" / "xgboost.joblib",
            root / "reports" / "validation" / "core" / "manifest.json",
            root / "reports" / "validation" / "core" / "evidence" / "provenance.json",
            root / "reports" / "validation" / "conceptual_challenge" / "evidence_manifest.json",
            root / "reports" / "validation" / "fairness" / "provenance_manifest.json",
        ]
        missing = [
            item.relative_to(root).as_posix()
            for item in required
            if not item.is_file()
        ]
        if missing:
            raise FinalTestBoundaryViolation(
                "Required complete-pipeline evidence is missing: " + ", ".join(missing)
            )
        for path in extra_files:
            issues = _scan_json(path)
            if issues:
                raise FinalTestBoundaryViolation("\n".join(issues))
            paths.add(path)

    split_path = root / "data" / "processed" / "split_manifest.json"
    try:
        split = json.loads(split_path.read_text(encoding="utf-8"))
        test_split = split["splits"]["test"]
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as error:
        raise FinalTestBoundaryViolation(
            "The sanitized split manifest has no valid reserved-test record."
        ) from error
    allowed = {
        "row_count",
        "requested_share",
        "actual_share",
        "membership_sha256",
        "outcome_summary_withheld",
    }
    if set(test_split) != allowed:
        raise FinalTestBoundaryViolation("Final-test split record violates the field allowlist.")
    if test_split.get("outcome_summary_withheld") is not True:
        raise FinalTestBoundaryViolation("Final-test outcome summaries must be withheld.")

    file_records: dict[str, dict[str, Any]] = {}
    for path in sorted(paths):
        if not path.is_file() or path.resolve() == output:
            continue
        if path.suffix.casefold() in {".md", ".txt", ".html"}:
            validate_markdown_artifact(path)
        file_records[path.relative_to(root).as_posix()] = {
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        }

    manifest = {
        "schema_version": 1,
        "status": "PASS",
        "scope": scope,
        "source_revision": source_revision(root),
        "checks": checks,
        "files": file_records,
        "test_partition": {
            "row_count": test_split["row_count"],
            "membership_sha256": test_split["membership_sha256"],
            "outcome_summary_withheld": True,
        },
        "final_test_outcomes_exported": False,
        "final_test_row_identifiers_exported": False,
        "test_data_accessed_for_performance": False,
        "strict_untouched_test_attestation": False,
        "historical_export_defect": {
            "workflow_run_id": 46263297692,
            "historical_artifact_id": 15312506836,
            "defect_files": [
                "split_manifest.json",
                "data_quality_summary.json",
                "split_indices.csv",
                "split_summary.csv",
                "duplicate_group_audit.csv",
                "seed_split_diagnostics.csv",
                "whole-source EDA target/outcome tables and figures",
            ],
            "status": "historical_pre_remediation_outputs_not_sanitized_or_relabelled",
        },
        "corrected_exporter_implementation": [
            "src/development/data.py",
            "src/common/data_audit.py",
            "scripts/export_validation_sidecars.py",
            "scripts/run_eda.py",
            "src/common/test_boundary.py",
            "src/common/test_boundary_manifest.py",
            "scripts/validate_test_boundary.py",
        ],
        "synthetic_redaction_test_coverage": [
            "synthetic prohibited test target/identifier metadata is rejected",
            "synthetic final-test CSV rows/flattened fields are rejected",
            "corrected train/validation exports with test count/hash-only metadata pass",
            "whole-source target/outcome EDA export names are rejected",
        ],
        "limitations": [
            (
                "The original split allocator uses stratification; "
                "strict untouched-test attestation is withheld."
            ),
            (
                "No final-test performance metrics are generated or inspected "
                "in the data-to-report pipeline."
            ),
            "Historical pre-remediation reports and artifacts are not retroactively sanitized.",
            "No DVC remote is configured; DVC cache outputs remain local to the runner.",
        ],
    }
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(output)
    return manifest
