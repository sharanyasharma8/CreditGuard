"""Pandera schemas for the raw source and prepared CreditGuard inputs."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import pandas as pd
import pandera.pandas as pa
from pandera.errors import SchemaError, SchemaErrors

TARGET_COLUMN = "default payment next month"
ID_COLUMN = "ID"
SENSITIVE_COLUMNS = ("SEX", "MARRIAGE")
REPAYMENT_SOURCE_COLUMNS = ("PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6")
REPAYMENT_MODEL_COLUMNS = ("PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6")
BILL_COLUMNS = tuple(f"BILL_AMT{month}" for month in range(1, 7))
PAYMENT_COLUMNS = tuple(f"PAY_AMT{month}" for month in range(1, 7))

SOURCE_COLUMNS = (
    ID_COLUMN,
    "LIMIT_BAL",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    *REPAYMENT_SOURCE_COLUMNS,
    *BILL_COLUMNS,
    *PAYMENT_COLUMNS,
    TARGET_COLUMN,
)

MODEL_FEATURE_COLUMNS = (
    "LIMIT_BAL",
    "EDUCATION",
    "AGE",
    *REPAYMENT_MODEL_COLUMNS,
    *BILL_COLUMNS,
    *PAYMENT_COLUMNS,
)


def _is_numeric(values: pd.Series) -> bool:
    return bool(pd.api.types.is_numeric_dtype(values))


def _numeric() -> pa.Check:
    return pa.Check(_is_numeric, error="must contain numeric values")


def _integer() -> pa.Check:
    return pa.Check(
        lambda values: _is_numeric(values) and values.mod(1).eq(0).all(),
        error="must contain integer-valued numbers",
    )


def _in_values(allowed: Iterable[int]) -> pa.Check:
    accepted = set(allowed)
    return pa.Check(
        lambda values: _is_numeric(values) and values.isin(accepted).all(),
        error=f"must contain only values from {sorted(accepted)}",
    )


def _positive() -> pa.Check:
    return pa.Check(
        lambda values: _is_numeric(values) and values.gt(0).all(),
        error="must be positive",
    )


def _between(minimum: int, maximum: int) -> pa.Check:
    return pa.Check(
        lambda values: (
            _is_numeric(values) and values.between(minimum, maximum).all()
        ),
        error=f"must be between {minimum} and {maximum}",
    )


def _column(
    checks: list[pa.Check],
    *,
    unique: bool = False,
) -> pa.Column:
    return pa.Column(
        checks=checks,
        nullable=False,
        unique=unique,
        coerce=False,
    )


def _raw_schema() -> pa.DataFrameSchema:
    integer_columns = {
        ID_COLUMN,
        "SEX",
        "EDUCATION",
        "MARRIAGE",
        "AGE",
        *REPAYMENT_SOURCE_COLUMNS,
        TARGET_COLUMN,
    }
    columns: dict[str, Any] = {}
    for name in SOURCE_COLUMNS:
        checks = [_numeric()]
        if name in integer_columns:
            checks.append(_integer())
        if name == ID_COLUMN:
            checks.append(_positive())
        elif name == "LIMIT_BAL":
            checks.append(_positive())
        elif name == "AGE":
            checks.append(_between(18, 100))
        elif name == "SEX":
            checks.append(_in_values({1, 2}))
        elif name == "EDUCATION":
            checks.append(_in_values({0, 1, 2, 3, 4, 5, 6}))
        elif name == "MARRIAGE":
            checks.append(_in_values({0, 1, 2, 3}))
        elif name in REPAYMENT_SOURCE_COLUMNS:
            checks.append(_in_values(range(-2, 10)))
        elif name == TARGET_COLUMN:
            checks.append(
                pa.Check(
                    lambda values: _is_numeric(values) and values.isin({0, 1}).all(),
                    error="target must be binary 0/1",
                )
            )
        columns[name] = _column(checks, unique=(name == ID_COLUMN))
    return pa.DataFrameSchema(columns, strict=True, coerce=False, name="RawCreditData")


def _model_schema() -> pa.DataFrameSchema:
    columns: dict[str, Any] = {}
    for name in MODEL_FEATURE_COLUMNS:
        checks = [_numeric()]
        if name in {"EDUCATION", "AGE", *REPAYMENT_MODEL_COLUMNS}:
            checks.append(_integer())
        if name == "LIMIT_BAL":
            checks.append(_positive())
        elif name == "AGE":
            checks.append(_between(18, 100))
        elif name == "EDUCATION":
            checks.append(_in_values({1, 2, 3, 4}))
        elif name in REPAYMENT_MODEL_COLUMNS:
            checks.append(_in_values(range(-2, 10)))
        columns[name] = _column(checks)
    return pa.DataFrameSchema(columns, strict=True, coerce=False, name="ModelInput")


RAW_DATA_SCHEMA = _raw_schema()
MODEL_INPUT_SCHEMA = _model_schema()
TARGET_SCHEMA = pa.DataFrameSchema(
    {
        TARGET_COLUMN: _column([_numeric(), _integer(), _in_values({0, 1})]),
    },
    strict=True,
    coerce=False,
    name="Target",
)
SENSITIVE_ATTRIBUTE_SCHEMA = pa.DataFrameSchema(
    {
        "SEX": _column([_numeric(), _integer(), _in_values({1, 2})]),
        "MARRIAGE": _column([_numeric(), _integer(), _in_values({1, 2, 3})]),
    },
    strict=True,
    coerce=False,
    name="SensitiveAttributes",
)


def _validate_index(frame: pd.DataFrame, schema_name: str) -> None:
    if not frame.index.is_unique:
        raise ValueError(f"{schema_name} requires a unique source-row index.")


def _validate_columns(
    frame: pd.DataFrame,
    expected: tuple[str, ...],
    schema_name: str,
) -> None:
    missing = [name for name in expected if name not in frame.columns]
    unexpected = [name for name in frame.columns if name not in expected]
    if missing or unexpected:
        raise ValueError(
            f"{schema_name} column mismatch; missing={missing}, unexpected={unexpected}."
        )


def _validate_schema(
    schema: pa.DataFrameSchema,
    frame: pd.DataFrame,
    schema_name: str,
) -> pd.DataFrame:
    try:
        return schema.validate(frame, lazy=True)
    except (SchemaError, SchemaErrors) as error:
        raise ValueError(f"{schema_name} data validation failed: {error}") from error


def validate_raw_dataset(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate the original source columns and return the unchanged DataFrame."""
    _validate_index(frame, "Raw dataset")
    _validate_columns(frame, SOURCE_COLUMNS, "Raw dataset")
    return _validate_schema(RAW_DATA_SCHEMA, frame, "Raw dataset")


def validate_model_input(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate the 21 predictive features, excluding ID and sensitive fields."""
    _validate_index(frame, "Model input")
    _validate_columns(frame, MODEL_FEATURE_COLUMNS, "Model input")
    return _validate_schema(MODEL_INPUT_SCHEMA, frame, "Model input")


def validate_target(target: pd.Series | pd.DataFrame) -> pd.Series:
    """Validate the binary target and preserve its source-row index."""
    frame = target.to_frame(name=TARGET_COLUMN) if isinstance(target, pd.Series) else target
    _validate_index(frame, "Target")
    _validate_columns(frame, (TARGET_COLUMN,), "Target")
    validated = _validate_schema(TARGET_SCHEMA, frame, "Target")
    return validated[TARGET_COLUMN]


def validate_sensitive_attributes(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate aligned SEX and MARRIAGE fields for subgroup assessment."""
    _validate_index(frame, "Sensitive attributes")
    _validate_columns(frame, SENSITIVE_COLUMNS, "Sensitive attributes")
    return _validate_schema(SENSITIVE_ATTRIBUTE_SCHEMA, frame, "Sensitive attributes")
