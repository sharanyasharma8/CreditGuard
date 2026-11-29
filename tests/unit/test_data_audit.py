"""Tests for data audit helpers using small synthetic fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

pd = pytest.importorskip("pandas")

from src.common.data_audit import (  # noqa: E402
    BILL_COLUMNS,
    EXPECTED_COLUMNS,
    TARGET_COLUMN,
    make_audit_tables,
    write_audit_tables,
)


def make_frame() -> "pd.DataFrame":
    """Return a small synthetic frame containing all source columns."""
    rows = []
    for index in range(4):
        row = {column: 1 for column in EXPECTED_COLUMNS}
        row.update(
            {
                "ID": index + 1,
                "LIMIT_BAL": 50000 + index * 10000,
                "SEX": 1 if index % 2 == 0 else 2,
                "EDUCATION": 0 if index == 0 else 2,
                "MARRIAGE": 0 if index == 1 else 1,
                "AGE": 25 + index,
                "PAY_0": -2 if index == 0 else index,
                "PAY_2": -1,
                "PAY_3": 0,
                "PAY_4": 2,
                "PAY_5": 2,
                "PAY_6": 2,
                TARGET_COLUMN: index % 2,
            }
        )
        for column in BILL_COLUMNS:
            row[column] = -100 if index == 0 and column == "BILL_AMT1" else 100 * index
        rows.append(row)
    return pd.DataFrame(rows, columns=EXPECTED_COLUMNS)


def test_audit_detects_undocumented_codes_and_negative_bills() -> None:
    frame = make_frame()
    tables = make_audit_tables(frame)

    education_unknown = tables["out_of_domain_codes"]
    assert ((education_unknown["column"] == "EDUCATION") &
            (education_unknown["observed_value"] == "0")).any()

    marriage_unknown = tables["out_of_domain_codes"]
    assert ((marriage_unknown["column"] == "MARRIAGE") &
            (marriage_unknown["observed_value"] == "0")).any()

    pay_unknown = tables["out_of_domain_codes"]
    assert ((pay_unknown["column"] == "PAY_0") &
            (pay_unknown["observed_value"] == "-2")).any()

    bill_one = tables["negative_bill_amounts"].set_index("column").loc["BILL_AMT1"]
    assert int(bill_one["negative_count"]) == 1


def test_audit_reports_target_and_does_not_modify_input() -> None:
    frame = make_frame()
    original = frame.copy(deep=True)

    tables = make_audit_tables(frame)

    assert int(tables["dataset_overview"].loc[
        tables["dataset_overview"]["metric"] == "rows", "value"
    ].iloc[0]) == 4
    assert frame.equals(original)
    assert "target_distribution" not in tables
    assert "repayment_default_rates" not in tables
    assert TARGET_COLUMN not in set(tables["missing_values"]["column"])
    assert TARGET_COLUMN not in set(tables["column_types"]["column"])
    assert TARGET_COLUMN not in set(tables["numeric_summary"]["column"])


def test_duplicates_are_counted_after_excluding_id() -> None:
    frame = make_frame()
    duplicate = frame.iloc[[0]].copy()
    duplicate.loc[:, "ID"] = 999
    frame = pd.concat([frame, duplicate], ignore_index=True)

    tables = make_audit_tables(frame)
    summary = tables["dataset_overview"].set_index("metric")["value"]

    assert int(summary["duplicate_rows_after_first_excluding_ID"]) == 1
    assert int(summary["rows_belonging_to_duplicate_groups_excluding_ID"]) == 2


def test_write_audit_tables_creates_csv_files(tmp_path: Path) -> None:
    written = write_audit_tables(make_frame(), tmp_path)

    assert "target_distribution" not in written
    assert "repayment_default_rates" not in written
    assert all(path.is_file() for path in written.values())
    assert len(list(tmp_path.glob("*.csv"))) >= 7



def test_audit_does_not_export_target_derived_summaries() -> None:
    frame = make_frame()
    frame.loc[0, TARGET_COLUMN] = 2

    tables = make_audit_tables(frame)

    assert "target_distribution" not in tables
    assert "repayment_default_rates" not in tables
    assert "invalid_target_values" not in tables


def test_create_eda_figures_generates_required_categories_and_amounts(
    tmp_path: Path,
) -> None:
    pytest.importorskip("matplotlib")
    from src.common.data_audit import create_eda_figures

    paths = create_eda_figures(make_frame(), tmp_path)
    names = {path.name for path in paths}

    assert "sex_distribution.png" in names
    assert "education_distribution.png" in names
    assert "marriage_distribution.png" in names
    assert "bill_amount_distribution.png" in names
    assert "payment_amount_distribution.png" in names
    assert "target_distribution.png" not in names
    assert not any(name.startswith("default_rate_by_") for name in names)
    assert len(paths) >= 9
    assert all(path.is_file() for path in paths)
