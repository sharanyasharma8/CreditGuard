"""Synthetic exporter regression tests for the untouched final-test boundary."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd
import pytest

from common import test_boundary_manifest as boundary_manifest_module
from common.data_schemas import SOURCE_COLUMNS, TARGET_COLUMN
from common.test_boundary import (
    FinalTestBoundaryViolation,
    validate_test_boundary,
)
from common.test_boundary_manifest import create_test_boundary_manifest, sha256_file
from development.data import create_data_splits, prepare_dataset
from scripts import run_training_with_provenance as provenance_module
from scripts.run_training_with_provenance import verify_prepared_boundary


def make_synthetic_source(rows: int = 240) -> pd.DataFrame:
    """Build deterministic synthetic rows; no historical data is loaded."""
    records: list[dict[str, int]] = []
    for index in range(rows):
        row = {
            "ID": index + 1,
            "LIMIT_BAL": 10_000 + (index % 50) * 1_000,
            "SEX": 1 + (index % 2),
            "EDUCATION": 1 + (index % 4),
            "MARRIAGE": 1 + (index % 3),
            "AGE": 21 + (index % 45),
            "PAY_0": (index % 6) - 2,
            "PAY_2": ((index + 1) % 6) - 2,
            "PAY_3": ((index + 2) % 6) - 2,
            "PAY_4": ((index + 3) % 6) - 2,
            "PAY_5": ((index + 4) % 6) - 2,
            "PAY_6": ((index + 5) % 6) - 2,
            TARGET_COLUMN: int(index % 4 == 0),
        }
        for month in range(1, 7):
            row[f"BILL_AMT{month}"] = 1_000 + index * month
            row[f"PAY_AMT{month}"] = 100 + index * month
        records.append(row)
    source = pd.DataFrame(records, columns=SOURCE_COLUMNS)
    repeated = source.iloc[:60].copy()
    repeated["ID"] = range(rows + 1, rows + len(repeated) + 1)
    return pd.concat([source, repeated], ignore_index=True)


def make_splits(output_dir: Path):
    prepared = prepare_dataset(make_synthetic_source())
    params = {
        "reproducibility": {"random_seed": 42},
        "split": {
            "train_size": 0.60,
            "validation_size": 0.20,
            "test_size": 0.20,
            "stratify": True,
            "save_indices": True,
            "save_hashes": True,
        },
    }
    return create_data_splits(prepared, params=params, output_dir=output_dir)


def test_generated_exports_withhold_final_test_outcomes_and_identifiers(
    tmp_path: Path,
) -> None:
    splits = make_splits(tmp_path)

    manifest = json.loads(
        (tmp_path / "split_manifest.json").read_text(encoding="utf-8")
    )
    test_partition = manifest["splits"]["test"]

    assert test_partition["row_count"] == len(splits.X_test)
    assert test_partition["membership_sha256"] == splits.hashes["test"]
    assert set(test_partition).issubset(
        {
            "row_count",
            "requested_share",
            "actual_share",
            "membership_sha256",
            "outcome_summary_withheld",
        }
    )
    assert test_partition["outcome_summary_withheld"] is True
    assert manifest["test_boundary"] == {
        "final_test_outcomes_exported": False,
        "final_test_row_identifiers_exported": False,
        "permitted_final_test_fields": [
            "row_count",
            "requested_share",
            "actual_share",
            "membership_sha256",
            "outcome_summary_withheld",
        ],
    }

    split_indices = pd.read_csv(tmp_path / "split_indices.csv")
    assert set(split_indices["split"]) == {"train", "validation"}
    assert not split_indices["split"].eq("test").any()

    group_audit = pd.read_csv(tmp_path / "duplicate_group_audit.csv")
    assert "split" in group_audit.columns
    assert not group_audit["split"].eq("test").any()
    synthetic_test_groups = splits.duplicate_group_ids_test.value_counts()
    synthetic_repeated_test_ids = set(
        synthetic_test_groups[synthetic_test_groups > 1].index
    )
    assert synthetic_repeated_test_ids
    assert not synthetic_repeated_test_ids.intersection(
        set(group_audit["duplicate_group_id"].astype(str))
    )

    summary = pd.read_csv(tmp_path / "split_summary.csv")
    test_row = summary.loc[summary["split"] == "test"].iloc[0]
    assert pd.isna(test_row.get("default_count"))
    assert pd.isna(test_row.get("non_default_count"))
    assert pd.isna(test_row.get("default_rate"))
    assert pd.isna(test_row.get("conflicting_target_groups"))
    assert bool(test_row["outcome_summary_withheld"]) is True
    assert "global_default_rate" not in summary.columns
    assert "requested_default_count" not in summary.columns

    seed_diagnostics = pd.read_csv(tmp_path / "seed_split_diagnostics.csv")
    test_seed_rows = seed_diagnostics.loc[seed_diagnostics["split"] == "test"]
    assert len(test_seed_rows) > 0
    assert test_seed_rows["default_count"].isna().all()
    assert test_seed_rows["default_rate"].isna().all()
    assert test_seed_rows["outcome_summary_withheld"].all()

    quality = json.loads(
        (tmp_path / "data_quality_summary.json").read_text(encoding="utf-8")
    )
    quality_test = quality["partitions"]["test"]
    assert quality_test == {
        "row_count": len(splits.X_test),
        "membership_sha256": splits.hashes["test"],
        "outcome_summary_withheld": True,
    }

    result = validate_test_boundary(tmp_path, require_core_artifacts=True)
    assert result["passed"] is True
    assert result["final_test_outcomes_found"] is False
    assert result["final_test_row_identifiers_found"] is False


def test_validator_rejects_final_test_outcome_summary_in_json(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "split_manifest.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "splits": {
                    "test": {
                        "row_count": 2,
                        "membership_sha256": "a" * 64,
                        "target_distribution": {"0": 1, "1": 1},
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(FinalTestBoundaryViolation, match="final-test outcome field"):
        validate_test_boundary(tmp_path)


def test_validator_rejects_json_partition_alias_outcome_fields(
    tmp_path: Path,
) -> None:
    (tmp_path / "evidence.json").write_text(
        json.dumps({"partition": "final-test", "default_rate": 0.42}),
        encoding="utf-8",
    )

    with pytest.raises(FinalTestBoundaryViolation, match="final-test outcome field"):
        validate_test_boundary(tmp_path)


def test_validator_accepts_false_duplicate_group_id_attestation(
    tmp_path: Path,
) -> None:
    path = tmp_path / "sidecars.json"
    path.write_text(
        json.dumps(
            {
                "security_boundary": {
                    "test_duplicate_group_ids_written": False,
                }
            }
        ),
        encoding="utf-8",
    )
    assert validate_test_boundary(tmp_path)["passed"] is True

    path.write_text(
        json.dumps(
            {
                "security_boundary": {
                    "test_duplicate_group_ids_written": True,
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(
        FinalTestBoundaryViolation,
        match="test-boundary attestation is false",
    ):
        validate_test_boundary(tmp_path)


def test_validator_rejects_final_test_row_identifiers_in_json(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "data_quality_summary.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "partitions": {
                    "test": {
                        "row_count": 2,
                        "membership_sha256": "b" * 64,
                        "row_keys": ["synthetic-1", "synthetic-2"],
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(FinalTestBoundaryViolation, match="final-test row identifier"):
        validate_test_boundary(tmp_path)


def test_validator_rejects_final_test_row_identifiers_in_csv(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "split_indices.csv"
    path.parent.mkdir(parents=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["source_row_index", "row_key", "split", "duplicate_group_id"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "source_row_index": 5,
                "row_key": "synthetic-00005",
                "split": "test",
                "duplicate_group_id": "synthetic-group",
            }
        )

    with pytest.raises(FinalTestBoundaryViolation, match="final-test row identifier column"):
        validate_test_boundary(tmp_path)


def test_validator_rejects_final_test_outcome_value_in_csv(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "split_summary.csv"
    path.parent.mkdir(parents=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["split", "row_count", "default_count", "default_rate"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "split": "test",
                "row_count": 2,
                "default_count": 1,
                "default_rate": 0.5,
            }
        )

    with pytest.raises(FinalTestBoundaryViolation, match="final-test outcome value"):
        validate_test_boundary(tmp_path)


def test_validator_orders_nested_legacy_outcome_violations_deterministically(
    tmp_path: Path,
) -> None:
    earlier = tmp_path / "reports" / "a" / "target_distribution.png"
    later = tmp_path / "reports" / "z" / "target_distribution.png"
    earlier.parent.mkdir(parents=True)
    later.parent.mkdir(parents=True)
    earlier.write_bytes(b"synthetic fixture")
    later.write_bytes(b"synthetic fixture")

    messages: list[str] = []
    for _ in range(2):
        with pytest.raises(
            FinalTestBoundaryViolation,
            match="prohibited whole-source target/outcome export name",
        ) as raised:
            validate_test_boundary(tmp_path)
        messages.append(str(raised.value))

    assert messages[0] == messages[1]
    assert messages[0].index(str(earlier)) < messages[0].index(str(later))


def test_validator_rejects_false_test_boundary_attestation(tmp_path: Path) -> None:
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "test_boundary": {
                    "final_test_outcomes_exported": True,
                    "final_test_row_identifiers_exported": False,
                }
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(FinalTestBoundaryViolation, match="attestation is false"):
        validate_test_boundary(tmp_path)


def test_validator_requires_count_and_membership_hash_for_test_lineage(
    tmp_path: Path,
) -> None:
    for name in (
        "data_quality_summary.json",
        "split_indices.csv",
        "split_summary.csv",
        "duplicate_group_audit.csv",
        "seed_split_diagnostics.csv",
    ):
        (tmp_path / name).write_text("{}", encoding="utf-8")
    (tmp_path / "split_manifest.json").write_text(
        json.dumps(
            {
                "splits": {"test": {"row_count": 10}},
                "test_boundary": {
                    "final_test_outcomes_exported": False,
                    "final_test_row_identifiers_exported": False,
                },
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(FinalTestBoundaryViolation, match="membership SHA256"):
        validate_test_boundary(tmp_path, require_core_artifacts=True)

def test_validator_accepts_explicit_withheld_flag_and_rejects_false_flag(
    tmp_path: Path,
) -> None:
    withheld = tmp_path / "withheld.json"
    withheld.write_text(
        json.dumps({"splits": {"test": {"outcome_summary_withheld": True}}}),
        encoding="utf-8",
    )
    assert validate_test_boundary(tmp_path)["passed"] is True

    withheld.write_text(
        json.dumps({"splits": {"test": {"outcome_summary_withheld": False}}}),
        encoding="utf-8",
    )
    with pytest.raises(FinalTestBoundaryViolation, match="outcome-withheld attestation is false"):
        validate_test_boundary(tmp_path)


def test_validator_rejects_partition_alias_and_known_legacy_eda_export(
    tmp_path: Path,
) -> None:
    partitioned = tmp_path / "partitioned.csv"
    with partitioned.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["partition", "row_count", "default_rate"],
        )
        writer.writeheader()
        writer.writerow(
            {"partition": "final-test", "row_count": 2, "default_rate": 0.5}
        )

    with pytest.raises(FinalTestBoundaryViolation, match="final-test outcome value"):
        validate_test_boundary(tmp_path)

    partitioned.unlink()
    historical = tmp_path / "target_distribution.csv"
    historical.write_text("target_value,count,percentage\\n0,1,50\\n1,1,50\\n", encoding="utf-8")
    with pytest.raises(
        FinalTestBoundaryViolation,
        match="prohibited whole-source target/outcome export name",
    ):
        validate_test_boundary(tmp_path)

def test_validator_rejects_flattened_test_csv_fields_without_partition_column(
    tmp_path: Path,
) -> None:
    path = tmp_path / "aggregate.csv"
    path.write_text(
        "metric,test_default_rate,test_positive_count\\n"
        "candidate,0.42,20\\n",
        encoding="utf-8",
    )
    with pytest.raises(FinalTestBoundaryViolation, match="flattened final-test outcome field"):
        validate_test_boundary(tmp_path)


def test_validator_rejects_identifiers_in_test_only_csv_without_partition_column(
    tmp_path: Path,
) -> None:
    path = tmp_path / "final_test_rows.csv"
    path.write_text(
        "row_key,source_row_index,feature_count\\n"
        "synthetic-00001,1,21\\n",
        encoding="utf-8",
    )
    with pytest.raises(FinalTestBoundaryViolation, match="test-only CSV"):
        validate_test_boundary(tmp_path)

def test_validator_rejects_identifiers_in_test_rows_json_container(
    tmp_path: Path,
) -> None:
    (tmp_path / "evidence.json").write_text(
        json.dumps(
            {
                "test_rows": [
                    {
                        "row_key": "synthetic-00001",
                        "source_row_index": 1,
                        "feature_count": 21,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(FinalTestBoundaryViolation, match="final-test row identifier"):
        validate_test_boundary(tmp_path)


@pytest.mark.parametrize("invalid_value", [True, "false", 0, None])
def test_no_export_attestation_rejects_non_boolean_false_values(
    tmp_path: Path,
    invalid_value: object,
) -> None:
    path = tmp_path / "sidecars.json"
    path.write_text(
        json.dumps(
            {
                "security_boundary": {
                    "test_duplicate_group_ids_written": invalid_value,
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(
        FinalTestBoundaryViolation,
        match="test-boundary attestation is false",
    ):
        validate_test_boundary(tmp_path)



def make_prepared_boundary_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, dict[str, object]]:
    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True)
    make_splits(processed)
    (tmp_path / "reports" / "eda").mkdir(parents=True)
    monkeypatch.setattr(
        boundary_manifest_module,
        "source_revision",
        lambda _root: "a" * 40,
    )
    path = processed / "test_boundary_validation.json"
    manifest = create_test_boundary_manifest(
        tmp_path,
        Path("data/processed/test_boundary_validation.json"),
        scope="prepared",
    )
    return path, manifest


def test_validator_accepts_generated_prepared_summary_and_is_deterministic(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attestation_path, manifest = make_prepared_boundary_summary(tmp_path, monkeypatch)

    assert attestation_path.is_file()
    assert manifest["status"] == "PASS"
    assert manifest["checks"]["data/processed"]["final_test_row_identifiers_found"] is False
    assert manifest["checks"]["data/processed"]["final_test_outcomes_found"] is False

    result = validate_test_boundary(attestation_path.parent, require_core_artifacts=True)
    assert result["passed"] is True
    assert result["json_files_scanned"] == 3
    assert validate_test_boundary(attestation_path.parent, require_core_artifacts=True) == result


@pytest.mark.parametrize(
    ("field", "invalid_value"),
    [
        ("final_test_row_identifiers_found", True),
        ("final_test_outcomes_found", True),
        ("final_test_row_identifiers_found", "false"),
    ],
)
def test_validator_rejects_failed_or_malformed_scan_result_assertions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    invalid_value: object,
) -> None:
    attestation, manifest = make_prepared_boundary_summary(tmp_path, monkeypatch)
    manifest["checks"]["data/processed"][field] = invalid_value
    attestation.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(
        FinalTestBoundaryViolation,
        match="validator scan-result attestation must be the boolean false",
    ):
        validate_test_boundary(attestation.parent, require_core_artifacts=True)


def test_validator_does_not_trust_scan_result_fields_in_unrelated_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attestation, manifest = make_prepared_boundary_summary(tmp_path, monkeypatch)
    unrelated = attestation.parent / "unrelated.json"
    unrelated.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(
        FinalTestBoundaryViolation,
        match="flattened final-test metadata",
    ):
        validate_test_boundary(attestation.parent, require_core_artifacts=True)


def test_validator_does_not_trust_nested_scan_result_fields(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attestation, manifest = make_prepared_boundary_summary(tmp_path, monkeypatch)
    manifest["checks"]["data/processed"]["nested"] = {
        "final_test_row_identifiers_found": False,
    }
    attestation.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(
        FinalTestBoundaryViolation,
        match="flattened final-test metadata",
    ):
        validate_test_boundary(attestation.parent, require_core_artifacts=True)


def test_prepared_boundary_verifier_checks_attestation_claims_and_file_hashes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True)
    splits = make_splits(processed)
    eda = tmp_path / "reports" / "eda"
    eda.mkdir(parents=True)
    revision = "a" * 40
    monkeypatch.setattr(provenance_module, "source_revision", lambda _root: revision)

    evidence = {}
    for path in sorted(processed.rglob("*")):
        if path.is_file() and path.name != "test_boundary_validation.json":
            evidence[path.relative_to(tmp_path).as_posix()] = {
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
            }
    manifest = {
        "schema_version": 1,
        "status": "PASS",
        "scope": "prepared",
        "source_revision": revision,
        "checks": {
            "data/processed": {
                "passed": True,
                "final_test_outcomes_found": False,
                "final_test_row_identifiers_found": False,
            },
            "reports/eda": {
                "passed": True,
                "final_test_outcomes_found": False,
                "final_test_row_identifiers_found": False,
            },
        },
        "files": evidence,
        "test_partition": {
            "row_count": len(splits.X_test),
            "membership_sha256": splits.hashes["test"],
            "outcome_summary_withheld": True,
        },
        "final_test_outcomes_exported": False,
        "final_test_row_identifiers_exported": False,
        "test_data_accessed_for_performance": False,
        "strict_untouched_test_attestation": False,
    }
    attestation_path = processed / "test_boundary_validation.json"
    attestation_path.write_text(json.dumps(manifest), encoding="utf-8")

    verified_path, verified = verify_prepared_boundary(tmp_path)
    assert verified_path == attestation_path
    assert verified["status"] == "PASS"

    manifest["checks"]["data/processed"]["final_test_row_identifiers_found"] = True
    attestation_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(RuntimeError, match="boundary scan did not pass"):
        verify_prepared_boundary(tmp_path)
