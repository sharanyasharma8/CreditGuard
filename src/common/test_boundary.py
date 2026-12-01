"""Fail-closed checks for generated evidence at the final-test data boundary.

The validator inspects generated JSON and CSV exports only. It does not load
model inputs, labels, predictions, or any final-test outcome values.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

TEST_PARTITION_NAMES = frozenset(
    {
        "test",
        "testset",
        "testpartition",
        "finaltest",
        "finaltestset",
        "finaltestpartition",
        "holdouttest",
    }
)

# These fields must not be serialized inside a final-test partition record.
FORBIDDEN_OUTCOME_FIELDS = frozenset(
    {
        "target",
        "targets",
        "label",
        "labels",
        "targetdistribution",
        "targetcounts",
        "labelcounts",
        "classcounts",
        "classdistribution",
        "outcomesummary",
        "outcomedistribution",
        "outcomecounts",
        "defaultcount",
        "nondefaultcount",
        "defaultrate",
        "globaldefaultrate",
        "requesteddefaultcount",
        "defaultcountdeviation",
        "defaultratedeviationpp",
        "conflictingtargetgroups",
        "conflictingtargetrows",
        "conflictingtargetrowsafterfirst",
        "positivecount",
        "negativecount",
        "positiverate",
        "negativerate",
        "eventrate",
        "badrate",
        "probability",
        "probabilities",
        "prediction",
        "predictions",
        "ypred",
        "ytrue",
    }
)

# Row-level identifiers and identifier-derived lists/hashes are not permitted
# in final-test export records. membership_sha256 is the approved opaque
# partition-membership digest and is deliberately not in this set.
FORBIDDEN_IDENTIFIER_FIELDS = frozenset(
    {
        "id",
        "ids",
        "sourceid",
        "sourceids",
        "sourceindex",
        "sourceindices",
        "sourcerowindex",
        "sourcerowindices",
        "rowid",
        "rowids",
        "rowindex",
        "rowindices",
        "rowkey",
        "rowkeys",
        "rowkeysha256",
        "customerid",
        "customerids",
        "clientid",
        "clientids",
        "recordid",
        "recordids",
        "duplicategroupid",
        "duplicategroupids",
        "customerreference",
        "clientreference",
        "accountid",
        "accountnumber",
        "contractid",
        "cardid",
    }
)

WITHHELD_TRUE_FLAGS = frozenset({"outcomesummarywithheld"})
# These exact fields are validator diagnostics, not exported row identifiers.
# They are safe only when the scan result is explicitly the boolean false.
SCAN_RESULT_FALSE_FLAGS = frozenset(
    {"finaltestoutcomesfound", "finaltestrowidentifiersfound"}
)
NO_EXPORT_TRUE_FLAGS = frozenset(
    {
        "testlabelsevidencepersisted",
        "finaltestoutcomesexported",
        "finaltestrowidentifiersexported",
        "testdataexported",
        "testrowswritten",
        "testfeatureswritten",
        "testlabelswritten",
        "testsensitiveattributeswritten",
        "testduplicategroupswritten",
        "testduplicategroupidswritten",
    }
)
PARTITION_COLUMNS = frozenset(
    {
        "split",
        "datasplit",
        "partition",
        "datasetpartition",
        "partitionname",
        "splitname",
    }
)
FORBIDDEN_OUTCOME_ARTIFACT_NAMES = frozenset(
    {
        "target_distribution.csv",
        "repayment_default_rates.csv",
        "invalid_target_values.csv",
        "target_distribution.png",
    }
)

CORE_EXPORTS = (
    "split_manifest.json",
    "data_quality_summary.json",
    "split_indices.csv",
    "split_summary.csv",
    "duplicate_group_audit.csv",
    "seed_split_diagnostics.csv",
)


class FinalTestBoundaryViolation(ValueError):
    """Raised when a generated artifact exposes prohibited final-test metadata."""


def _normalise_key(value: object) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def _is_generated_boundary_summary(path: Path, value: Any) -> bool:
    """Recognise only the two canonical locations and schema of generated boundary reports.

    The two scan-result fields are not exempt merely because of their names.
    They are diagnostics only inside a structurally valid prepared/complete
    boundary manifest; all other JSON files remain subject to the normal scan.
    """
    if path.name != "test_boundary_validation.json":
        return False

    location = tuple(path.parts[-3:])
    if location not in {
        ("data", "processed", "test_boundary_validation.json"),
        ("reports", "validation", "test_boundary_validation.json"),
    }:
        return False

    if not isinstance(value, dict):
        return False
    version = value.get("schema_version")
    if isinstance(version, bool) or version != 1:
        return False
    if value.get("status") != "PASS" or value.get("scope") not in {"prepared", "complete"}:
        return False
    revision = value.get("source_revision")
    if not isinstance(revision, str) or re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        return False

    checks = value.get("checks")
    if not isinstance(checks, dict) or not checks:
        return False
    required_checks = (
        {"data/processed", "reports/eda"}
        if value["scope"] == "prepared"
        else {
            "data/processed",
            "reports/eda",
            "reports/tables",
            "models",
            "reports/validation",
        }
    )
    if set(checks) != required_checks:
        return False
    for result in checks.values():
        if not isinstance(result, dict) or result.get("passed") is not True:
            return False
        if not {
            "final_test_outcomes_found",
            "final_test_row_identifiers_found",
        }.issubset(result):
            return False
        for key in ("json_files_scanned", "csv_files_scanned"):
            count = result.get(key)
            if not isinstance(count, int) or isinstance(count, bool) or count < 0:
                return False

    files = value.get("files")
    if not isinstance(files, dict) or not files:
        return False
    for relative, record in files.items():
        if (
            not isinstance(relative, str)
            or not relative
            or Path(relative).is_absolute()
            or ".." in Path(relative).parts
            or not isinstance(record, dict)
        ):
            return False
        digest = record.get("sha256")
        size = record.get("size_bytes")
        if (
            not isinstance(digest, str)
            or re.fullmatch(r"[0-9a-f]{64}", digest) is None
            or not isinstance(size, int)
            or isinstance(size, bool)
            or size < 0
        ):
            return False

    test_partition = value.get("test_partition")
    if not isinstance(test_partition, dict) or set(test_partition) != {
        "row_count", "membership_sha256", "outcome_summary_withheld"
    }:
        return False
    row_count = test_partition.get("row_count")
    digest = test_partition.get("membership_sha256")
    if (
        not isinstance(row_count, int)
        or isinstance(row_count, bool)
        or row_count < 0
        or not isinstance(digest, str)
        or re.fullmatch(r"[0-9a-f]{64}", digest) is None
        or test_partition.get("outcome_summary_withheld") is not True
    ):
        return False
    for flag in (
        "final_test_outcomes_exported",
        "final_test_row_identifiers_exported",
        "test_data_accessed_for_performance",
        "strict_untouched_test_attestation",
    ):
        if value.get(flag) is not False:
            return False
    return True


def _is_test_partition_name(value: object) -> bool:
    return _normalise_key(value) in TEST_PARTITION_NAMES


def _is_outcome_field(key: object) -> bool:
    normalised = _normalise_key(key)
    if normalised in WITHHELD_TRUE_FLAGS or normalised in NO_EXPORT_TRUE_FLAGS:
        return False
    if normalised in FORBIDDEN_OUTCOME_FIELDS:
        return True
    # Catch new variants such as test_default_rate, target_event_count and
    # final_test_label_distribution without maintaining every spelling.
    has_outcome_concept = any(
        token in normalised
        for token in (
            "target",
            "label",
            "outcome",
            "default",
            "event",
            "bad",
            "positive",
            "negative",
            "class",
            "auc",
            "accuracy",
            "brier",
            "precision",
            "recall",
            "tpr",
            "fpr",
            "ks",
            "lift",
            "performance",
            "score",
            "probability",
            "prediction",
        )
    )
    has_aggregate_concept = any(
        token in normalised
        for token in (
            "count",
            "rate",
            "distribution",
            "deviation",
            "group",
            "rows",
            "share",
            "metric",
            "summary",
            "auc",
            "brier",
            "accuracy",
            "precision",
            "recall",
            "tpr",
            "fpr",
            "ks",
            "lift",
            "score",
            "prediction",
            "probability",
        )
    )
    return has_outcome_concept and has_aggregate_concept


def _is_identifier_field(key: object) -> bool:
    normalised = _normalise_key(key)
    if normalised in FORBIDDEN_IDENTIFIER_FIELDS:
        return True
    if normalised == "membershipsha256":
        return False
    # Also reject novel row/customer/record identifier collections.
    return any(
        token in normalised
        for token in (
            "sourcerowindex",
            "rowkey",
            "rowid",
            "customerid",
            "clientid",
            "recordid",
            "duplicategroupid",
        )
    )


def _visit_json(
    value: Any,
    path: str,
    violations: list[str],
    *,
    in_test_partition: bool = False,
) -> None:
    if isinstance(value, dict):
        has_test_partition_marker = any(
            _is_test_partition_name(item)
            for key, item in value.items()
            if _normalise_key(key) in PARTITION_COLUMNS
        )
        is_test_record = in_test_partition or has_test_partition_marker

        if is_test_record:
            for key in value:
                if _is_outcome_field(key):
                    violations.append(f"{path}.{key}: final-test outcome field")
                if _is_identifier_field(key):
                    violations.append(f"{path}.{key}: final-test row identifier")

        for key, child in value.items():
            key_normalised = _normalise_key(key)
            test_container = key_normalised.startswith(("test", "finaltest")) and any(
                token in key_normalised
                for token in (
                    "rows",
                    "records",
                    "observations",
                    "samples",
                    "partitions",
                    "groups",
                    "features",
                    "labels",
                )
            )
            child_is_test_partition = (
                (key_normalised in TEST_PARTITION_NAMES or test_container)
                and isinstance(child, (dict, list))
            )
            _visit_json(
                child,
                f"{path}.{key}",
                violations,
                in_test_partition=is_test_record or child_is_test_partition,
            )
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _visit_json(
                child,
                f"{path}[{index}]",
                violations,
                in_test_partition=in_test_partition,
            )


def _scan_json(path: Path) -> list[str]:
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise FinalTestBoundaryViolation(f"Cannot parse generated JSON {path}: {error}") from error

    violations: list[str] = []
    _visit_json(content, str(path), violations)
    is_boundary_summary = _is_generated_boundary_summary(path, content)

    # Catch flattened final-test columns outside a nested partition object.
    # Only the exact scan-result fields beneath checks.<scope> in a structurally
    # valid generated boundary manifest receive the boolean-false treatment.
    allowed_scopes = (
        {"data/processed", "reports/eda"}
        if is_boundary_summary and content.get("scope") == "prepared"
        else {
            "data/processed",
            "reports/eda",
            "reports/tables",
            "models",
            "reports/validation",
        }
    ) if is_boundary_summary else set()
    allowed_scan_result_prefixes = {
        f"checks.{scope}." for scope in allowed_scopes
    }

    def visit_flattened(value: Any, prefix: str = "") -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                normalised = _normalise_key(key)
                is_explicit_test_field = normalised.startswith(("test", "finaltest"))
                if normalised in SCAN_RESULT_FALSE_FLAGS:
                    if prefix not in allowed_scan_result_prefixes:
                        violations.append(
                            f"{path}.{prefix}{key}: flattened final-test metadata"
                        )
                    elif child is not False:
                        violations.append(
                            f"{path}.{prefix}{key}: validator scan-result attestation "
                            "must be the boolean false"
                        )
                elif normalised in WITHHELD_TRUE_FLAGS:
                    if child is False:
                        violations.append(
                            f"{path}.{prefix}{key}: outcome-withheld attestation is false"
                        )
                elif normalised in NO_EXPORT_TRUE_FLAGS:
                    if child is not False:
                        violations.append(
                            f"{path}.{prefix}{key}: test-boundary attestation is false "
                            "or is not the boolean false"
                        )
                elif (
                    is_explicit_test_field
                    and (_is_outcome_field(normalised) or _is_identifier_field(normalised))
                ):
                    violations.append(
                        f"{path}.{prefix}{key}: flattened final-test metadata"
                    )
                visit_flattened(child, f"{prefix}{key}.")
        elif isinstance(value, list):
            for index, child in enumerate(value):
                visit_flattened(child, f"{prefix}[{index}].")

    visit_flattened(content)
    return violations


def _scan_csv(path: Path) -> list[str]:
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise FinalTestBoundaryViolation(f"Generated CSV has no header: {path}")
            rows = list(reader)
    except (OSError, UnicodeDecodeError, csv.Error) as error:
        raise FinalTestBoundaryViolation(f"Cannot parse generated CSV {path}: {error}") from error

    split_column = next(
        (
            name
            for name in reader.fieldnames
            if _normalise_key(name) in PARTITION_COLUMNS
        ),
        None,
    )
    violations: list[str] = []

    # Also inspect flattened columns when the CSV has no explicit partition
    # column, as commonly occurs in aggregate report exports.
    for key in reader.fieldnames:
        normalised = _normalise_key(key)
        is_explicit_test_field = normalised.startswith(("test", "finaltest"))
        if is_explicit_test_field and _is_identifier_field(normalised):
            violations.append(f"{path}:{key}: flattened final-test row identifier")
        elif is_explicit_test_field and _is_outcome_field(normalised):
            violations.append(f"{path}:{key}: flattened final-test outcome field")

    normalised_stem = _normalise_key(path.stem)
    test_only_filename = normalised_stem.startswith(("test", "finaltest"))
    if split_column is None:
        if test_only_filename:
            for key in reader.fieldnames:
                if _is_identifier_field(key) or _is_outcome_field(key):
                    violations.append(
                        f"{path}:{key}: prohibited identifier/outcome field in test-only CSV"
                    )
        return violations

    for row_number, row in enumerate(rows, start=2):
        if not _is_test_partition_name(row.get(split_column, "")):
            continue
        for key in reader.fieldnames:
            value = row.get(key, "")
            if _is_identifier_field(key):
                # Presence of an identifier column on a test row is a schema
                # disclosure, even if the cell happens to be blank.
                violations.append(
                    f"{path}:{row_number}:{key}: final-test row identifier column"
                )
            elif _is_outcome_field(key) and value not in ("", None):
                violations.append(
                    f"{path}:{row_number}:{key}: final-test outcome value"
                )
    return violations



def _scan_png_metadata(path: Path) -> list[str]:
    """Inspect PNG textual metadata without loading or interpreting figure pixels."""
    try:
        from PIL import Image

        with Image.open(path) as image:
            if image.format != "PNG":
                raise FinalTestBoundaryViolation(f"Unsupported figure format: {path}")
            image.verify()
        with Image.open(path) as image:
            metadata = dict(image.info)
    except (ImportError, OSError, ValueError) as error:
        raise FinalTestBoundaryViolation(
            f"Cannot inspect generated figure metadata {path}: {error}"
        ) from error

    issues: list[str] = []
    flattened = re.compile(
        r"(?i)\b(?:final_?test|test)_(?:row_?(?:id|key|index)|"
        r"target_?(?:distribution|count|rate)|label_?(?:distribution|count|rate)|"
        r"outcome_?(?:summary|distribution|count|rate)|default_?(?:count|rate)|"
        r"prediction_?metric)\b\s*[:=,|]"
    )
    for key, value in metadata.items():
        if not isinstance(value, str):
            continue
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            parsed = None
        if parsed is not None:
            nested: list[str] = []
            _visit_json(parsed, f"{path}.metadata[{key!r}]", nested)

            def inspect_explicit_fields(item: Any, location: str) -> None:
                if isinstance(item, dict):
                    for field, child in item.items():
                        normalised = _normalise_key(field)
                        if normalised.startswith(("test", "finaltest")) and (
                            _is_identifier_field(field) or _is_outcome_field(field)
                        ):
                            nested.append(
                                f"{location}.{field}: flattened final-test metadata"
                            )
                        inspect_explicit_fields(child, f"{location}.{field}")
                elif isinstance(item, list):
                    for index, child in enumerate(item):
                        inspect_explicit_fields(child, f"{location}[{index}]")

            inspect_explicit_fields(parsed, f"{path}.metadata[{key!r}]")
            issues.extend(
                f"{path}: PNG text metadata contains prohibited final-test evidence ({issue})"
                for issue in nested
            )
        if flattened.search(f"{key}={value}"):
            issues.append(
                f"{path}: PNG text metadata contains flattened final-test evidence"
            )
    return issues


def validate_test_boundary(
    root: str | Path,
    *,
    require_core_artifacts: bool = False,
) -> dict[str, Any]:
    """Scan generated JSON/CSV artifacts and reject final-test metadata leakage.

    Only artifact bytes and metadata are read; no source dataset or test outcome
    table is opened. The returned summary contains file counts, not test metrics.
    """
    directory = Path(root)
    if not directory.is_dir():
        raise FinalTestBoundaryViolation(
            f"Generated evidence directory does not exist: {directory}"
        )

    if require_core_artifacts:
        missing = [
            name for name in CORE_EXPORTS if not (directory / name).is_file()
        ]
        if missing:
            raise FinalTestBoundaryViolation(
                f"Required generated evidence artifacts are missing: {missing}"
            )

    json_files = sorted(directory.rglob("*.json"))
    csv_files = sorted(directory.rglob("*.csv"))
    png_files = sorted(
        path for path in directory.rglob("*")
        if path.is_file() and path.suffix.casefold() == ".png"
    )
    banned_names = sorted(
        path
        for path in directory.rglob("*")
        if path.is_file()
        and (
            path.name.lower() in FORBIDDEN_OUTCOME_ARTIFACT_NAMES
            or (
                path.suffix.lower() == ".png"
                and path.name.lower().startswith("default_rate_by_")
            )
        )
    )
    violations: list[str] = [
        f"{path}: prohibited whole-source target/outcome export name"
        for path in banned_names
    ]
    for path in json_files:
        violations.extend(_scan_json(path))
    for path in csv_files:
        violations.extend(_scan_csv(path))
    for path in png_files:
        violations.extend(_scan_png_metadata(path))

    if violations:
        preview = "\n".join(f"- {item}" for item in violations[:30])
        remaining = len(violations) - 30
        suffix = f"\n- ... and {remaining} more" if remaining > 0 else ""
        raise FinalTestBoundaryViolation(
            "Final-test export boundary violation(s) detected:\n"
            f"{preview}{suffix}"
        )

    if require_core_artifacts:
        manifest = json.loads((directory / "split_manifest.json").read_text(encoding="utf-8"))
        test_partition = manifest.get("splits", {}).get("test")
        if not isinstance(test_partition, dict):
            raise FinalTestBoundaryViolation(
                "Split manifest must retain final-test partition lineage metadata."
            )
        if not isinstance(test_partition.get("row_count"), int):
            raise FinalTestBoundaryViolation(
                "Split manifest must retain the final-test partition row count."
            )
        digest = test_partition.get("membership_sha256")
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(char not in "0123456789abcdef" for char in digest.lower())
        ):
            raise FinalTestBoundaryViolation(
                "Split manifest must retain the final-test membership SHA256."
            )
        boundary = manifest.get("test_boundary", {})
        permitted_manifest_fields = {
            "row_count",
            "requested_share",
            "actual_share",
            "membership_sha256",
            "outcome_summary_withheld",
        }
        if not set(test_partition).issubset(permitted_manifest_fields):
            raise FinalTestBoundaryViolation(
                "Split manifest final-test entry contains fields outside the permitted "
                f"lineage allowlist: {sorted(set(test_partition) - permitted_manifest_fields)}"
            )
        if test_partition.get("outcome_summary_withheld") is not True:
            raise FinalTestBoundaryViolation(
                "Split manifest must explicitly mark final-test outcome summaries as withheld."
            )
        quality_path = directory / "data_quality_summary.json"
        quality = json.loads(quality_path.read_text(encoding="utf-8"))
        quality_test = quality.get("partitions", {}).get("test")
        permitted_quality_fields = {
            "row_count",
            "membership_sha256",
            "outcome_summary_withheld",
        }
        if not isinstance(quality_test, dict) or not set(quality_test).issubset(
            permitted_quality_fields
        ):
            raise FinalTestBoundaryViolation(
                "Data-quality summary final-test entry violates the permitted field allowlist."
            )
        if (
            not isinstance(quality_test.get("row_count"), int)
            or quality_test.get("outcome_summary_withheld") is not True
        ):
            raise FinalTestBoundaryViolation(
                "Data-quality summary must retain only a row count and "
                "withheld-outcome attestation."
            )
        quality_digest = quality_test.get("membership_sha256")
        if (
            not isinstance(quality_digest, str)
            or len(quality_digest) != 64
            or any(char not in "0123456789abcdef" for char in quality_digest.lower())
        ):
            raise FinalTestBoundaryViolation(
                "Data-quality summary must retain the final-test membership SHA256."
            )
        quality_boundary = quality.get("test_boundary", {})
        if (
            quality_boundary.get("final_test_outcomes_exported") is not False
            or quality_boundary.get("final_test_row_identifiers_exported") is not False
        ):
            raise FinalTestBoundaryViolation(
                "Data-quality summary must explicitly attest withheld outcomes and identifiers."
            )
        if (
            boundary.get("final_test_outcomes_exported") is not False
            or boundary.get("final_test_row_identifiers_exported") is not False
        ):
            raise FinalTestBoundaryViolation(
                "Split manifest must explicitly attest withheld final-test "
                "outcomes and identifiers."
            )

    return {
        "json_files_scanned": len(json_files),
        "csv_files_scanned": len(csv_files),
        "final_test_outcomes_found": False,
        "final_test_row_identifiers_found": False,
        "passed": True,
    }
