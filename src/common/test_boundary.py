"""Fail-closed scan for prohibited final-test data in shareable evidence."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

SAFE_FALSE_FLAGS = {
    "test_data_exported", "test_rows_written", "test_features_written",
    "test_labels_written", "test_data_loaded", "test_data_accessed",
    "test_data_used", "test_features_read", "test_labels_read",
    "test_predictions_read", "test_outcomes_accessed",
    "test_label_evidence_persisted", "test_rows_or_outcomes_read",
    "test_data_opened", "test_labels_opened", "test_predictions_opened",
    "final_test_accessed", "strict_untouched_test_attestation",
    "test_outcome_metadata_exported", "test_row_identifiers_exported",
    "test_performance_metrics_exported", "no_test_performance_metrics_exported",
    "no_test_row_identifiers_exported", "no_test_outcome_metadata_exported",
}
TEST_SPLIT_FIELDS = {
    "row_count", "requested_share", "actual_share",
    "membership_sha256", "reserved_for_final_evaluation",
}
SPLIT_HASH_FIELDS = {"row_count", "membership_sha256"}
SENSITIVE_TEST_TOKENS = (
    "row_key", "row_id", "source_row_index", "label", "target",
    "outcome", "prediction", "metric", "default_count",
    "non_default_count", "default_rate", "distribution",
    "group_id", "group_count", "size_distribution",
)
HEX64 = re.compile(r"^[0-9a-f]{64}$")
TEXT_PATTERNS = (
    re.compile(
        r"(?im)^\s*(?:test|final[_ -]?test)[_ -]?"
        r"(?:row|identifier|id|key|label|target|outcome|prediction|metric|default)"
        r"(?:[_ -]?[a-z]+)?\s*[:=|]"
    ),
    re.compile(
        r"(?im)^\s*(?:row_key|row_id|source_row_index|target|label|outcome)"
        r"\s*(?:,|\|)\s*(?:test|final_test)(?:,|\|)"
    ),
    re.compile(r"(?im)^\s*split\s*[:=]\s*(?:test|final_test)\s*$"),
)


class TestBoundaryViolation(ValueError):
    """Raised when prohibited test outcomes or identifiers appear in evidence."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_revision(root: Path) -> str:
    configured = os.environ.get("GITHUB_SHA")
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
    value = result.stdout.strip()
    return value if result.returncode == 0 and len(value) == 40 else "unavailable"


def _sensitive_test_key(key: str) -> bool:
    normal = key.casefold()
    if normal in SAFE_FALSE_FLAGS:
        return False
    return ("test" in normal or "final_test" in normal) and any(
        token in normal for token in SENSITIVE_TEST_TOKENS
    )


def _scan_json_value(
    value: Any,
    *,
    path: str,
    parent_key: str = "",
) -> list[str]:
    violations: list[str] = []
    if isinstance(value, dict):
        for raw_key, child in value.items():
            key = str(raw_key)
            normal = key.casefold()
            location = f"{path}.{key}"
            if normal == "test" and parent_key == "splits":
                if not isinstance(child, dict):
                    violations.append(f"{location}: test partition must be metadata object")
                    continue
                unexpected = sorted(set(child) - TEST_SPLIT_FIELDS)
                missing = sorted(TEST_SPLIT_FIELDS - set(child))
                if unexpected:
                    violations.append(
                        f"{location}: prohibited test fields: {', '.join(unexpected)}"
                    )
                if missing:
                    violations.append(
                        f"{location}: missing reserved split metadata: {', '.join(missing)}"
                    )
                if child.get("reserved_for_final_evaluation") is not True:
                    violations.append(f"{location}: test partition is not reserved")
                digest = child.get("membership_sha256")
                if not isinstance(digest, str) or not HEX64.fullmatch(digest):
                    violations.append(f"{location}: invalid opaque membership digest")
                continue
            if normal == "test" and parent_key == "split_hashes":
                if not isinstance(child, dict) or set(child) != SPLIT_HASH_FIELDS:
                    violations.append(
                        f"{location}: test provenance may contain only row_count "
                        "and membership_sha256"
                    )
                elif not isinstance(child.get("membership_sha256"), str) or not HEX64.fullmatch(
                    child.get("membership_sha256", "")
                ):
                    violations.append(f"{location}: invalid opaque membership digest")
                continue
            if normal == "test":
                violations.append(f"{location}: unscoped test data block is prohibited")
            if _sensitive_test_key(normal):
                violations.append(f"{location}: prohibited final-test field")
            if normal in SAFE_FALSE_FLAGS and child is not False:
                violations.append(f"{location}: boundary attestation must be false")
            if normal == "split" and isinstance(child, str):
                if child.casefold() in {"test", "final_test"}:
                    violations.append(f"{location}: row-level test record is prohibited")
            violations.extend(
                _scan_json_value(child, path=location, parent_key=normal)
            )
    elif isinstance(value, list):
        for index, child in enumerate(value):
            violations.extend(
                _scan_json_value(child, path=f"{path}[{index}]", parent_key=parent_key)
            )
    return violations


def _scan_csv(path: Path) -> list[str]:
    violations: list[str] = []
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fieldnames = [str(name or "") for name in (reader.fieldnames or [])]
        for name in fieldnames:
            if _sensitive_test_key(name.casefold()):
                violations.append(f"{path}: prohibited CSV field {name!r}")
        split_column = next(
            (name for name in fieldnames if name.casefold() == "split"),
            None,
        )
        if split_column is not None:
            for row_number, row in enumerate(reader, start=2):
                value = str(row.get(split_column, "")).casefold()
                if value in {"test", "final_test"}:
                    violations.append(
                        f"{path}: row {row_number} contains a test partition identifier"
                    )
    return violations


def _scan_parquet_schema(path: Path) -> list[str]:
    try:
        import pyarrow.parquet as parquet
    except ImportError as error:
        raise TestBoundaryViolation(
            "PyArrow is required to inspect the validation prediction schema."
        ) from error
    schema = parquet.read_schema(path)
    return [
        f"{path}: prohibited field {name!r}"
        for name in schema.names
        if _sensitive_test_key(name.casefold())
    ]


def _scan_text(path: Path) -> list[str]:
    try:
        content = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise TestBoundaryViolation(f"Unable to inspect text artifact {path}: {error}") from error
    return [
        f"{path}: prohibited test field/row pattern {index}"
        for index, pattern in enumerate(TEXT_PATTERNS, start=1)
        if pattern.search(content)
    ]


def _prepared_paths(root: Path) -> list[Path]:
    sidecar_dir = root / "data/processed/validation_sidecars"
    fixed = [
        root / "data/processed/split_manifest.json",
        root / "data/processed/split_indices.csv",
        root / "data/processed/split_summary.csv",
        root / "data/processed/validation_labels.csv",
        root / "data/processed/duplicate_group_audit.csv",
        root / "data/processed/seed_split_diagnostics.csv",
        sidecar_dir / "validation_sidecar_manifest.json",
    ]
    sidecars = sorted(
        path for path in sidecar_dir.glob("*")
        if path.is_file() and path.suffix.casefold() in {".csv", ".json"}
    )
    return list(dict.fromkeys([*fixed, *sidecars]))


def _complete_paths(root: Path) -> list[Path]:
    paths = _prepared_paths(root)
    paths.extend([
        root / "data/raw/dataset_manifest.json",
        root / "data/processed/validation_predictions.parquet",
        root / "reports/training_run_provenance.json",
        root / "reports/tables/model_cv_comparison.csv",
    ])
    paths.extend(sorted((root / "models").glob("*.manifest.json")))
    for component in ("core", "conceptual_challenge", "fairness"):
        directory = root / "reports/validation" / component
        if not directory.is_dir():
            raise TestBoundaryViolation(
                f"Required completed validation component is missing: {directory}"
            )
        paths.extend(sorted(
            path for path in directory.rglob("*")
            if path.is_file()
            and path.suffix.casefold() in {".json", ".csv", ".parquet", ".md"}
        ))
    return list(dict.fromkeys(paths))


def validate_generated_artifacts(
    project_root: Path,
    *,
    scope: str,
) -> dict[str, Any]:
    """Scan generated shareable evidence; inspect parquet schemas, never row values."""
    root = project_root.resolve()
    if scope not in {"prepared", "complete"}:
        raise ValueError(f"Unsupported test-boundary scope: {scope}")
    paths = _prepared_paths(root) if scope == "prepared" else _complete_paths(root)
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise TestBoundaryViolation(
            "Required test-boundary evidence is missing: "
            + ", ".join(str(path.relative_to(root)) for path in missing)
        )

    violations: list[str] = []
    file_records: dict[str, dict[str, Any]] = {}
    for path in paths:
        relative = path.relative_to(root).as_posix()
        if path.name in {
            "test_boundary_validation.json",
            "test_boundary_manifest.json",
            "test_boundary_final_check.json",
        }:
            continue
        suffix = path.suffix.casefold()
        if suffix == ".json":
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
                raise TestBoundaryViolation(
                    f"Unable to inspect JSON evidence {relative}: {error}"
                ) from error
            violations.extend(_scan_json_value(payload, path=relative))
        elif suffix == ".csv":
            violations.extend(_scan_csv(path))
        elif suffix == ".parquet":
            violations.extend(_scan_parquet_schema(path))
        elif suffix == ".md":
            violations.extend(_scan_text(path))
        file_records[relative] = {
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        }

    split_path = root / "data/processed/split_manifest.json"
    try:
        split_manifest = json.loads(split_path.read_text(encoding="utf-8"))
        test_split = split_manifest["splits"]["test"]
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as error:
        raise TestBoundaryViolation(
            "Split manifest has no valid reserved test metadata block."
        ) from error
    if set(test_split) != TEST_SPLIT_FIELDS:
        violations.append("split_manifest.json: test metadata allowlist mismatch")
    if violations:
        raise TestBoundaryViolation("
".join(violations))

    prepared_path = root / "data/processed/test_boundary_validation.json"
    prepared_sha256 = None
    if scope == "complete" and prepared_path.is_file():
        prepared_record = json.loads(prepared_path.read_text(encoding="utf-8"))
        if prepared_record.get("status") != "PASS":
            raise TestBoundaryViolation("Prepared-stage boundary attestation is not PASS.")
        prepared_sha256 = sha256_file(prepared_path)

    return {
        "schema_version": 1,
        "status": "PASS",
        "scope": scope,
        "source_revision": _source_revision(root),
        "checked_file_count": len(file_records),
        "files": file_records,
        "reserved_test_partition": {
            "row_count": test_split["row_count"],
            "membership_sha256": test_split["membership_sha256"],
            "reserved_for_final_evaluation": True,
        },
        "test_outcome_metadata_exported": False,
        "test_row_identifiers_exported": False,
        "test_performance_metrics_exported": False,
        "downstream_final_test_evaluation_performed": False,
        "strict_untouched_test_attestation": False,
        "prepared_boundary_manifest_sha256": prepared_sha256,
        "historical_export_defect": {
            "workflow_run_id": 46263297692,
            "artifact_id": 15312506836,
            "defect_files": [
                "data/processed/split_manifest.json",
                "data/processed/split_indices.csv",
                "data/processed/split_summary.csv",
                "data/processed/duplicate_group_audit.csv",
                "data/processed/seed_split_diagnostics.csv",
            ],
            "historical_source": "pre-MR-11 exporter; test summaries and row identifiers were emitted",
        },
        "corrected_exporter": [
            "src/development/data.py",
            "scripts/export_validation_sidecars.py",
            "src/common/test_boundary.py",
            "scripts/validate_test_boundary.py",
        ],
        "synthetic_redaction_test_coverage": [
            "test_rejects_synthetic_prohibited_test_metadata_and_row_keys",
            "test_rejects_synthetic_test_partition_csv_rows",
            "test_corrected_export_fixture_passes",
        ],
        "limitations": [
            "Strict untouched-test attestation is withheld because the initial partition is stratified. "
            "No test labels, row keys, group IDs or outcome statistics are exported, and no test "
            "performance evaluation is performed downstream."
        ],
    }


def write_boundary_manifest(
    project_root: Path,
    output_path: Path,
    *,
    scope: str,
) -> dict[str, Any]:
    """Validate the selected evidence scope and write a deterministic attestation."""
    root = project_root.resolve()
    manifest = validate_generated_artifacts(root, scope=scope)
    destination = output_path if output_path.is_absolute() else root / output_path
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "
",
        encoding="utf-8",
    )
    temporary.replace(destination)
    return manifest


def write_preparation_boundary_manifest(project_root: Path) -> dict[str, Any]:
    """Boundary gate invoked by the data-to-sidecar exporter before training."""
    return write_boundary_manifest(
        project_root,
        Path("data/processed/test_boundary_validation.json"),
        scope="prepared",
    )
