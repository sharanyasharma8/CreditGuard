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

    missing = pd.DataFrame(
        {
            "column": data.columns,
            "missing_count": data.isna().sum().to_numpy(),
            "missing_percentage": (data.isna().mean() * 100).to_numpy(),
            "dtype": [str(data[column].dtype) for column in data.columns],
        }
    )

    dtypes = pd.DataFrame(
        {
            "column": data.columns,
            "dtype": [str(data[column].dtype) for column in data.columns],
            "non_null_count": data.notna().sum().to_numpy(),
            "unique_non_null_values": data.nunique(dropna=True).to_numpy(),
        }
    )

    target = _value_counts_table(data, TARGET_COLUMN).rename(
        columns={"value": "target_value"}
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

    invalid_target_values = data.loc[
        data[TARGET_COLUMN].notna()
        & ~pd.to_numeric(data[TARGET_COLUMN], errors="coerce").isin({0, 1}),
        TARGET_COLUMN,
    ].value_counts(dropna=False)
    invalid_target = pd.DataFrame(
        [
            {"observed_value": str(value), "count": int(count)}
            for value, count in invalid_target_values.items()
        ],
        columns=["observed_value", "count"],
    )

    repayment_default_rows = []
    for column in REPAYMENT_COLUMNS:
        grouped = data.groupby(column, dropna=False)[TARGET_COLUMN]
        for value, target_values in grouped:
            repayment_default_rows.append(
                {
                    "repayment_column": column,
                    "repayment_code": str(value),
                    "customer_count": int(target_values.notna().sum()),
                    "default_rate": float(target_values.mean()),
                }
            )
    repayment_default_rates = pd.DataFrame(repayment_default_rows)

    numeric_summary = data.select_dtypes(include="number").describe().transpose()
    numeric_summary.index.name = "column"
    numeric_summary = numeric_summary.reset_index()

    return {
        "dataset_overview": overview,
        "missing_values": missing,
        "column_types": dtypes,
        "target_distribution": target,
        "code_frequencies": code_frequencies,
        "out_of_domain_codes": out_of_domain,
        "negative_bill_amounts": negative_bills,
        "invalid_target_values": invalid_target,
        "repayment_default_rates": repayment_default_rates,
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

    target_counts = data[TARGET_COLUMN].value_counts(dropna=False).sort_index()
    figure, axis = plt.subplots(figsize=(7, 5))
    axis.bar(target_counts.index.astype(str), target_counts.values)
    axis.set(
        title="Observed target-class counts",
        xlabel="Default next month (0/1)",
        ylabel="Customers",
    )
    save_figure(figure, "target_distribution.png")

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
        columns=[ID_COLUMN],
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

    for column in REPAYMENT_COLUMNS:
        default_rates = data.groupby(column, dropna=False)[TARGET_COLUMN].mean().sort_index()
        figure, axis = plt.subplots(figsize=(9, 5))
        axis.bar(default_rates.index.astype(str), default_rates.values)
        axis.set(
            title=f"Observed default rate by {column} repayment code",
            xlabel=f"{column} source repayment code",
            ylabel="Default rate",
        )
        axis.set_ylim(0, 1)
        save_figure(figure, f"default_rate_by_{column.lower()}.png")

    LOGGER.info("Wrote %d EDA figures to %s", len(written), output_dir)
    return written
