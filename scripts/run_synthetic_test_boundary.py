#!/usr/bin/env python3
"""Generate synthetic split and EDA artifacts for MR-11 boundary verification.

This command deliberately does not download or open the UCI dataset. The
synthetic target is used only to exercise the deterministic split/export code.
No actual final-test labels, metrics or customer records are read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from common.data_audit import create_eda_figures, write_audit_tables  # noqa: E402
from common.data_schemas import SOURCE_COLUMNS, TARGET_COLUMN  # noqa: E402
from common.test_boundary import validate_test_boundary  # noqa: E402
from development.data import create_data_splits, prepare_dataset  # noqa: E402


def make_synthetic_source(rows: int = 240) -> pd.DataFrame:
    """Create deterministic source-shaped records with a synthetic target."""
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


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "reports" / "ci" / "mr11-synthetic-boundary",
        help="Directory for deterministic synthetic split, EDA and attestation files.",
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise SystemExit(
            f"Refusing to overwrite non-empty synthetic evidence directory: {output}"
        )

    data_dir = output / "data"
    tables_dir = output / "tables"
    figures_dir = output / "figures"
    data_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    synthetic = make_synthetic_source()
    prepared = prepare_dataset(synthetic)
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
    splits = create_data_splits(
        prepared,
        params=params,
        output_dir=data_dir,
    )
    write_audit_tables(synthetic, tables_dir)
    create_eda_figures(synthetic, figures_dir)

    data_check = validate_test_boundary(data_dir, require_core_artifacts=True)
    table_check = validate_test_boundary(tables_dir)
    figure_check = validate_test_boundary(figures_dir)

    manifest_path = data_dir / "split_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    test_partition = manifest["splits"]["test"]

    files = sorted(
        path
        for path in output.rglob("*")
        if path.is_file()
    )
    checksums = {
        str(path.relative_to(output)): sha256(path)
        for path in files
    }
    attestation = {
        "schema_version": 1,
        "purpose": "MR-11 synthetic exporter regression and boundary gate",
        "source_data": "deterministic synthetic fixture only",
        "synthetic_rows": len(synthetic),
        "synthetic_test_repeated_group_count": int(
            (splits.duplicate_group_ids_test.value_counts() > 1).sum()
        ),
        "test_duplicate_group_identifiers_exported": False,
        "real_dataset_downloaded_or_opened": False,
        "actual_final_test_outcomes_accessed": False,
        "actual_final_test_metrics_calculated": False,
        "synthetic_test_partition": {
            "row_count": test_partition["row_count"],
            "membership_sha256": test_partition["membership_sha256"],
            "outcome_summary_withheld": test_partition["outcome_summary_withheld"],
        },
        "validator_results": {
            "data_exports": data_check,
            "report_tables": table_check,
            "report_figures": figure_check,
        },
        "artifact_sha256": checksums,
    }
    attestation_path = output / "attestation.json"
    attestation_path.write_text(
        json.dumps(attestation, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(attestation, indent=2, sort_keys=True))
    print(f"MR-11 synthetic boundary evidence: {attestation_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
