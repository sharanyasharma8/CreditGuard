"""Run the official-dataset audit and generate reproducible EDA outputs."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from common.data_audit import (  # noqa: E402
    create_eda_figures,
    load_uci_excel,
    make_audit_tables,
    write_audit_tables,
)
from common.test_boundary import validate_test_boundary  # noqa: E402

LOGGER = logging.getLogger(__name__)


def run_eda(
    dataset_path: Path,
    table_dir: Path,
    figure_dir: Path,
) -> dict[str, Path]:
    """Load the original workbook, generate audit tables and create EDA figures."""
    frame = load_uci_excel(dataset_path)
    tables = make_audit_tables(frame)
    written_tables = write_audit_tables(frame, table_dir)
    written_figures = create_eda_figures(frame, figure_dir)

    # EDA tables are upstream report inputs. Validate them before downstream
    # report generation or CI artifact upload.
    validate_test_boundary(table_dir)
    validate_test_boundary(figure_dir)

    overview = tables["dataset_overview"].set_index("metric")["value"]
    LOGGER.info(
        "Dataset dimensions: %s rows x %s columns",
        frame.shape[0],
        frame.shape[1],
    )
    LOGGER.info("Source dtypes:\n%s", frame.dtypes.to_string())
    LOGGER.info(
        "Duplicate rows after first, excluding ID: %s",
        overview["duplicate_rows_after_first_excluding_ID"],
    )
    LOGGER.info(
        "Rows in duplicate groups, excluding ID: %s",
        overview["rows_belonging_to_duplicate_groups_excluding_ID"],
    )
    LOGGER.info("Missing values across all columns: %s", int(frame.isna().sum().sum()))
    for code_column in (
        "SEX",
        "EDUCATION",
        "MARRIAGE",
        "PAY_0",
        "PAY_2",
        "PAY_3",
        "PAY_4",
        "PAY_5",
        "PAY_6",
    ):
        frequencies = tables["code_frequencies"]
        frequencies = frequencies.loc[frequencies["column"] == code_column]
        LOGGER.info(
            "%s code frequencies:\n%s",
            code_column,
            frequencies[["value", "count", "percentage"]].to_string(index=False),
        )

    LOGGER.info(
        "Out-of-domain source codes:\n%s",
        tables["out_of_domain_codes"].to_string(index=False),
    )
    LOGGER.info(
        "Negative bill amounts:\n%s",
        tables["negative_bill_amounts"].to_string(index=False),
    )
    LOGGER.info(
        "Generated %d tables and %d figures.",
        len(written_tables),
        len(written_figures),
    )

    figure_outputs = {
        f"figure_{index}": path
        for index, path in enumerate(written_figures)
    }
    return {**written_tables, **figure_outputs}


def main() -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "default of credit card clients.xls",
    )
    parser.add_argument(
        "--tables",
        type=Path,
        default=PROJECT_ROOT / "reports" / "tables",
    )
    parser.add_argument(
        "--figures",
        type=Path,
        default=PROJECT_ROOT / "reports" / "figures",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    run_eda(args.dataset, args.tables, args.figures)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
