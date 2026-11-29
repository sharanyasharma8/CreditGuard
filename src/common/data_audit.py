"""Reusable dataset loading, data-quality audit tables and exploratory figures."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

LOGGER = logging.getLogger(__name__)

TARGET_COLUMN = "default payment next month"
ID_COLUMN = "ID"
REPAYMENT_COLUMNS = ("PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6")
BILL_COLUMNS = tuple(f"BILL_AMT{month}" for month in range(1, 7))
PAYMENT_COLUMNS = tuple(f"PAY_AMT{month}" for month in range(1, 7))
CATEGORICAL_COLUMNS = ("SEX", "EDUCATION", "MARRIAGE")
CODE_COLUMNS = CATEGORICAL_COLUMNS + REPAYMENT_COLUMNS

EXPECTED_COLUMNS = (
    ID_COLUMN,
    "LIMIT_BAL",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    *REPAYMENT_COLUMNS,
    *BILL_COLUMNS,
    *PAYMENT_COLUMNS,
    TARGET_COLUMN,
)

DOCUMENTED_CODES: dict[str, set[int]] = {
    "SEX": {1, 2},
    "EDUCATION": {1, 2, 3, 4},
    "MARRIAGE": {1, 2, 3},
    **{
        column: {-1, 1, 2, 3, 4, 5, 6, 7, 8, 9}
        for column in REPAYMENT_COLUMNS
    },
}

TARGET_ALIASES = {
    "default.payment.next.month": TARGET_COLUMN,
    "default_payment_next_month": TARGET_COLUMN,
}


def normalise_column_names(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with whitespace and known target-name aliases normalised."""
    result = frame.copy()
    result.columns = [str(column).strip() for column in result.columns]
    rename = {
        column: TARGET_ALIASES[column]
        for column in result.columns
        if column in TARGET_ALIASES
    }
    if rename:
        result = result.rename(columns=rename)
    return result


def load_uci_excel(path: Path) -> pd.DataFrame:
    """Load the original UCI XLS workbook without modifying source values.

    The legacy workbook may contain a descriptive row before the column header.
    Both common header positions are checked against the expected source schema.
    """
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run python scripts/download_data.py first."
        )
    try:
        import xlrd  # noqa: F401
    except ImportError as error:
        raise ImportError(
            "Reading the UCI legacy .xls workbook requires xlrd. "
            "Install development dependencies with "
            "'python -m pip install -r requirements-dev.txt'."
        ) from error

    failures: list[str] = []
    for header_row in (1, 0):
        try:
            candidate = pd.read_excel(
                path,
                sheet_name=0,
                header=header_row,
                engine="xlrd",
            )
            candidate = normalise_column_names(candidate)
            missing = sorted(set(EXPECTED_COLUMNS) - set(candidate.columns))
            if not missing:
                return candidate
            failures.append(f"header={header_row}: missing {missing}")
        except (ValueError, OSError) as error:
            failures.append(f"header={header_row}: {error}")

    raise ValueError(
        "Could not identify the expected UCI source columns in the workbook. "
        + "; ".join(failures)
    )


def _value_counts_table(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    counts = frame[column].value_counts(dropna=False, sort=True)
    result = counts.rename_axis("value").reset_index(name="count")
    result.insert(0, "column", column)
    result["percentage"] = result["count"] / len(frame) * 100
    return result


def make_audit_tables(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Create measured audit tables without cleaning, recoding or changing input."""
    data = normalise_column_names(frame)
    missing_columns = sorted(set(EXPECTED_COLUMNS) - set(data.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing expected columns: {missing_columns}")
    if data.empty:
        raise ValueError("Dataset has no rows.")

    row_count, column_count = data.shape
    duplicate_subset = data.drop(columns=[ID_COLUMN])
    duplicate_extra = int(duplicate_subset.duplicated(keep="first").sum())
    duplicate_member_rows = int(duplicate_subset.duplicated(keep=False).sum())

    overview = pd.DataFrame(
        [
            {"metric": "rows", "value": row_count},
            {"metric": "columns_including_ID_and_target", "value": column_count},
            {
                "metric": "predictor_features_excluding_ID_and_target",
                "value": column_count - 2,
            },
            {
                "metric": "duplicate_rows_after_first_excluding_ID",
                "value": duplicate_extra,
            },
            {
                "metric": "rows_belonging_to_duplicate_groups_excluding_ID",
                "value": duplicate_member_rows,
            },
            {"metric": "observation_date_column_present", "value": False},
        ]
    )

    # Target-column missingness, frequencies and descriptive statistics are
    # intentionally withheld from shareable EDA outputs. The full source is
    # later partitioned into train/validation/final-test; an unsplit target
    # aggregate can disclose the held-out final-test class totals.
    audit_columns = [column for column in data.columns if column != TARGET_COLUMN]
    missing = pd.DataFrame(
        {
            "column": audit_columns,
            "missing_count": data[audit_columns].isna().sum().to_numpy(),
            "missing_percentage": (data[audit_columns].isna().mean() * 100).to_numpy(),
            "dtype": [str(data[column].dtype) for column in audit_columns],
        }
    )

    dtypes = pd.DataFrame(
        {
            "column": audit_columns,
            "dtype": [str(data[column].dtype) for column in audit_columns],
            "non_null_count": data[audit_columns].notna().sum().to_numpy(),
            "unique_non_null_values": data[audit_columns].nunique(dropna=True).to_numpy(),
        }
    )

    code_tables = [_value_counts_table(data, column) for column in CODE_COLUMNS]
    code_frequencies = pd.concat(code_tables, ignore_index=True)

    out_of_domain_rows: list[dict[str, Any]] = []
    for column, documented in DOCUMENTED_CODES.items():
        observed = data[column].dropna()
        numeric = pd.to_numeric(observed, errors="coerce")
        unknown_mask = numeric.isna() | ~numeric.isin(documented)
        unknown_counts = observed[unknown_mask].value_counts(dropna=False)
        for value, count in unknown_counts.items():
            out_of_domain_rows.append(
                {
                    "column": column,
                    "observed_value": str(value),
                    "count": int(count),
                    "interpretation": (
                        "Not specified in the UCI additional variable information; "
                        "investigate and document, do not silently recode."
                    ),
                }
            )
    out_of_domain = pd.DataFrame(
        out_of_domain_rows,
        columns=["column", "observed_value", "count", "interpretation"],
    )

    negative_bill_rows = []
    for column in BILL_COLUMNS:
        values = pd.to_numeric(data[column], errors="coerce")
        negative = values < 0
        negative_bill_rows.append(
            {
                "column": column,
                "negative_count": int(negative.sum()),
                "negative_percentage": float(negative.mean() * 100),
                "minimum_observed": values.min(),
                "maximum_observed": values.max(),
            }
        )
    negative_bills = pd.DataFrame(negative_bill_rows)

    # Target validity is enforced by the shared raw-data schema. Do not export
    # target value counts, subgroup target rates or any whole-source target
    # statistics before the final-test partition has been protected.

    numeric_summary = data.drop(columns=[TARGET_COLUMN]).select_dtypes(
        include="number"
    ).describe().transpose()
    numeric_summary.index.name = "column"
    numeric_summary = numeric_summary.reset_index()

    return {
        "dataset_overview": overview,
        "missing_values": missing,
        "column_types": dtypes,
        "code_frequencies": code_frequencies,
        "out_of_domain_codes": out_of_domain,
        "negative_bill_amounts": negative_bills,
        "numeric_summary": numeric_summary,
    }


def write_audit_tables(
    frame: pd.DataFrame, output_dir: Path
) -> dict[str, Path]:
    """Generate measured CSV audit tables and return their paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    tables = make_audit_tables(frame)
    written: dict[str, Path] = {}
    for name, table in tables.items():
        destination = output_dir / f"{name}.csv"
        table.to_csv(destination, index=False)
        written[name] = destination
    LOGGER.info("Wrote %d data audit tables to %s", len(written), output_dir)
    return written


def create_eda_figures(frame: pd.DataFrame, output_dir: Path) -> list[Path]:
    """Create descriptive EDA plots without cleaning or transforming source data."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise ImportError(
            "Generating EDA figures requires matplotlib. "
            "Install development dependencies with "
            "'python -m pip install -r requirements-dev.txt'."
        ) from error

    data = normalise_column_names(frame)
    missing_columns = sorted(set(EXPECTED_COLUMNS) - set(data.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing expected columns: {missing_columns}")

    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    def save_figure(figure: Any, filename: str) -> None:
        destination = output_dir / filename
        figure.tight_layout()
        figure.savefig(destination, dpi=180, bbox_inches="tight")
        plt.close(figure)
        written.append(destination)

    def bar_plot(
        values: pd.Series,
        *,
        title: str,
        xlabel: str,
        ylabel: str,
        filename: str,
    ) -> None:
        counts = values.value_counts(dropna=False).sort_index()
        figure, axis = plt.subplots(figsize=(8, 5))
        axis.bar(counts.index.astype(str), counts.values)
        axis.set(title=title, xlabel=xlabel, ylabel=ylabel)
        save_figure(figure, filename)

    for column in ("SEX", "EDUCATION", "MARRIAGE"):
        bar_plot(
            data[column],
            title=f"Observed {column} code distribution",
            xlabel=f"{column} source code",
            ylabel="Customers",
            filename=f"{column.lower()}_distribution.png",
        )

    age = pd.to_numeric(data["AGE"], errors="coerce").dropna()
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.hist(age, bins=30)
    axis.set(title="Customer age distribution", xlabel="Age (years)", ylabel="Customers")
    save_figure(figure, "age_distribution.png")

    limit = pd.to_numeric(data["LIMIT_BAL"], errors="coerce").dropna()
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.hist(limit, bins=40)
    axis.set(
        title="Credit-limit distribution",
        xlabel="Credit limit (NT dollars)",
        ylabel="Customers",
    )
    save_figure(figure, "credit_limit_distribution.png")

    repayment_values = pd.concat(
        [data[column].rename(column) for column in REPAYMENT_COLUMNS],
        axis=0,
        ignore_index=True,
    ).value_counts(dropna=False).sort_index()
    figure, axis = plt.subplots(figsize=(9, 5))
    axis.bar(repayment_values.index.astype(str), repayment_values.values)
    axis.set(
        title="Repayment-status code frequencies across six months",
        xlabel="Source repayment code",
        ylabel="Observations",
    )
    save_figure(figure, "repayment_status_distribution.png")

    bill_values = pd.concat(
        [
            pd.to_numeric(data[column], errors="coerce").rename(column)
            for column in BILL_COLUMNS
        ],
        axis=0,
        ignore_index=True,
    ).dropna()
    figure, axis = plt.subplots(figsize=(9, 5))
    axis.hist(bill_values, bins=60)
    axis.set(
        title="Bill-statement amount distribution",
        xlabel="Bill amount (NT dollars)",
        ylabel="Observations",
    )
    save_figure(figure, "bill_amount_distribution.png")

    payment_values = pd.concat(
        [
            pd.to_numeric(data[column], errors="coerce").rename(column)
            for column in PAYMENT_COLUMNS
        ],
        axis=0,
        ignore_index=True,
    ).dropna()
    figure, axis = plt.subplots(figsize=(9, 5))
    axis.hist(payment_values, bins=60)
    axis.set(
        title="Previous payment amount distribution",
        xlabel="Payment amount (NT dollars)",
        ylabel="Observations",
    )
    save_figure(figure, "payment_amount_distribution.png")

    numeric = data.select_dtypes(include="number").drop(
        columns=[ID_COLUMN, TARGET_COLUMN],
        errors="ignore",
    )
    correlation = numeric.corr()
    figure, axis = plt.subplots(figsize=(13, 10))
    image = axis.imshow(
        correlation,
        aspect="auto",
        vmin=-1,
        vmax=1,
        cmap="coolwarm",
    )
    axis.set_xticks(range(len(correlation.columns)), correlation.columns, rotation=90)
    axis.set_yticks(range(len(correlation.columns)), correlation.columns)
    axis.set_title("Pairwise correlations among numeric source columns")
    figure.colorbar(image, ax=axis, label="Pearson correlation")
    save_figure(figure, "correlation_matrix.png")

    LOGGER.info("Wrote %d EDA figures to %s", len(written), output_dir)
    return written
