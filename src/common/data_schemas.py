"""Reusable schemas for the raw CreditGuard dataset and prepared model inputs.

Pandera is used whenever it is installed (it is a required development dependency).
A small pandas-only validation fallback keeps the data contracts testable in the
repository's intentionally minimal scaffold CI environment, which currently installs
pandas but not the complete development requirements.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pandas as pd

try:  # Pandera's pandas namespace is preferred by current releases.
    import pandera.pandas as pa
except ImportError:  # pragma: no cover - exercised only with older Pandera releases
    try:
        import pandera as pa  # type: ignore[no-redef]
    except ImportError:  # pragma: no cover - the minimal CI image uses this fallback
        pa = None  # type: ignore[assignment]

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


def _numeric(series: pd.Series) -> bool:
    return bool(pd.api.types.is_numeric_dtype(series) and series.notna().all())


def _integral(series: pd.Series) -> bool:
    if not _numeric(series):
        return False
    return bool((series % 1 == 0).all())


def _in_values(series: pd.Series, values: set[int]) -> bool:
    return bool(series.isin(values).all())


def _between(series: pd.Series, minimum: float, maximum: float) -> bool:
    return bool(series.between(minimum, maximum, inclusive="both").all())


def _positive(series: pd.Series) -> bool:
    return bool((series > 0).all())


class _FallbackDataFrameSchema:
    """Minimal validate-compatible wrapper used only when Pandera is unavailable."""

    def __init__(self, name: str, validator: Callable[[pd.DataFrame], None]) -> None:
        self.name = name
        self._validator = validator

    def validate(self, frame: pd.DataFrame, **_: Any) -> pd.DataFrame:
        self._validator(frame)
        return frame


def _validate_columns(
    frame: pd.DataFrame,
    expected: tuple[str, ...],
    schema_name: str,
) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{schema_name} expects a pandas DataFrame.")
    missing = [column for column in expected if column not in frame.columns]
    unexpected = [column for column in frame.columns if column not in expected]
    if missing or unexpected:
        raise ValueError(
            f"{schema_name} column mismatch; missing={missing}, unexpected={unexpected}."
        )
    if not frame.index.is_unique:
        raise ValueError(f"{schema_name} requires a unique source-row index.")


def _validate_numeric_columns(frame: pd.DataFrame, columns: tuple[str, ...]) -> None:
    for column in columns:
        if column not in frame:
            continue
        if not _numeric(frame[column]):
            raise ValueError(f"{column} must contain non-null numeric values.")


def _validate_integer_columns(frame: pd.DataFrame, columns: tuple[str, ...]) -> None:
    for column in columns:
        if column not in frame:
            continue
        if not _integral(frame[column]):
            raise ValueError(f"{column} must contain non-null integer-valued numbers.")


def _validate_raw_fallback(frame: pd.DataFrame) -> None:
    _validate_columns(frame, SOURCE_COLUMNS, "RawCreditDataSchema")
    numeric_columns = tuple(column for column in SOURCE_COLUMNS if column != TARGET_COLUMN)
    _validate_numeric_columns(frame, numeric_columns)
    _validate_integer_columns(
        frame,
        (
            ID_COLUMN,
            "SEX",
            "EDUCATION",
            "MARRIAGE",
            "AGE",
            *REPAYMENT_SOURCE_COLUMNS,
            TARGET_COLUMN,
        ),
    )
    if not _positive(frame[ID_COLUMN]):
        raise ValueError("ID values must be positive.")
    if not _positive(frame["LIMIT_BAL"]):
        raise ValueError("LIMIT_BAL values must be positive.")
    if not _between(frame["AGE"], 18, 100):
        raise ValueError("AGE values must be between 18 and 100.")
    allowed_codes = {
        "SEX": {1, 2},
        "EDUCATION": {0, 1, 2, 3, 4, 5, 6},
        "MARRIAGE": {0, 1, 2, 3},
        **{column: set(range(-2, 10)) for column in REPAYMENT_SOURCE_COLUMNS},
        TARGET_COLUMN: {0, 1},
    }
    for column, values in allowed_codes.items():
        if not _in_values(frame[column], values):
            raise ValueError(
                f"{column} contains values outside the allowed source codes {sorted(values)}."
            )
    if not frame[ID_COLUMN].is_unique:
        raise ValueError("ID values must be unique in the source workbook.")


def _validate_model_fallback(frame: pd.DataFrame) -> None:
    _validate_columns(frame, MODEL_FEATURE_COLUMNS, "ModelInputSchema")
    _validate_numeric_columns(frame, MODEL_FEATURE_COLUMNS)
    _validate_integer_columns(frame, ("EDUCATION", "AGE", *REPAYMENT_MODEL_COLUMNS))
    if not _positive(frame["LIMIT_BAL"]):
        raise ValueError("LIMIT_BAL values must be positive.")
    if not _between(frame["AGE"], 18, 100):
        raise ValueError("AGE values must be between 18 and 100.")
    if not _in_values(frame["EDUCATION"], {1, 2, 3, 4}):
        raise ValueError("EDUCATION must contain recoded values in {1, 2, 3, 4}.")
    for column in REPAYMENT_MODEL_COLUMNS:
        if not _in_values(frame[column], set(range(-2, 10))):
            raise ValueError(f"{column} contains repayment codes outside -2 through 9.")
    # BILL_AMT and PAY_AMT deliberately have no non-negative restriction.


def _validate_target_fallback(frame: pd.DataFrame) -> None:
    _validate_columns(frame, (TARGET_COLUMN,), "TargetSchema")
    _validate_integer_columns(frame, (TARGET_COLUMN,))
    if not _in_values(frame[TARGET_COLUMN], {0, 1}):
        raise ValueError("The target must contain only binary values 0 and 1.")


def _validate_sensitive_fallback(frame: pd.DataFrame) -> None:
    _validate_columns(frame, SENSITIVE_COLUMNS, "SensitiveAttributeSchema")
    _validate_integer_columns(frame, SENSITIVE_COLUMNS)
    if not _in_values(frame["SEX"], {1, 2}):
        raise ValueError("SEX contains values outside the documented source codes {1, 2}.")
    if not _in_values(frame["MARRIAGE"], {1, 2, 3}):
        raise ValueError("MARRIAGE must contain recoded values in {1, 2, 3}.")


def _pandera_schema(
    name: str,
    columns: dict[str, Any],
    fallback: Callable[[pd.DataFrame], None],
) -> Any:
    if pa is None:
        return _FallbackDataFrameSchema(name, fallback)
    return pa.DataFrameSchema(columns=columns, strict=True, coerce=False, name=name)


def _pandera_column(
    *,
    checks: list[Any] | None = None,
    unique: bool = False,
) -> Any:
    if pa is None:
        return None
    return pa.Column(
        dtype=None,
        checks=checks or [],
        nullable=False,
        unique=unique,
        coerce=False,
    )


def _check(function: Callable[[pd.Series], bool], description: str) -> Any:
    if pa is None:
        return None
    return pa.Check(function, error=description)


def _build_raw_schema() -> Any:
    numeric_cols = tuple(column for column in SOURCE_COLUMNS if column != TARGET_COLUMN)
    int_cols = {
        ID_COLUMN,
        "SEX",
        "EDUCATION",
        "MARRIAGE",
        "AGE",
        *REPAYMENT_SOURCE_COLUMNS,
        TARGET_COLUMN,
    }
    columns: dict[str, Any] = {}
    for column in SOURCE_COLUMNS:
        checks: list[Any] = []
        if column in numeric_cols:
            checks.append(_check(_numeric, "must contain non-null numeric values"))
        if column in int_cols:
            checks.append(_check(_integral, "must contain integer-valued numbers"))
        if column == ID_COLUMN:
            checks.extend(
                [
                    _check(_positive, "must be positive"),
                    _check(lambda s: bool(s.is_unique), "must be unique"),
                ]
            )
        elif column == "LIMIT_BAL":
            checks.append(_check(_positive, "must be positive"))
        elif column == "AGE":
            checks.append(_check(lambda s: _between(s, 18, 100), "must be between 18 and 100"))
        elif column == "SEX":
            checks.append(_check(lambda s: _in_values(s, {1, 2}), "must be in {1, 2}"))
        elif column == "EDUCATION":
            checks.append(
                _check(lambda s: _in_values(s, {0, 1, 2, 3, 4, 5, 6}), "invalid source code")
            )
        elif column == "MARRIAGE":
            checks.append(_check(lambda s: _in_values(s, {0, 1, 2, 3}), "invalid source code"))
        elif column in REPAYMENT_SOURCE_COLUMNS:
            checks.append(
                _check(lambda s: _in_values(s, set(range(-2, 10))), "must be in -2 through 9")
            )
        elif column == TARGET_COLUMN:
            checks.append(_check(lambda s: _in_values(s, {0, 1}), "must be binary 0/1"))
        columns[column] = _pandera_column(checks=checks, unique=(column == ID_COLUMN))
    return _pandera_schema("RawCreditDataSchema", columns, _validate_raw_fallback)


def _build_model_schema() -> Any:
    columns: dict[str, Any] = {}
    for column in MODEL_FEATURE_COLUMNS:
        checks: list[Any] = [_check(_numeric, "must contain non-null numeric values")]
        if column in {"EDUCATION", "AGE", *REPAYMENT_MODEL_COLUMNS}:
            checks.append(_check(_integral, "must contain integer-valued numbers"))
        if column == "LIMIT_BAL":
            checks.append(_check(_positive, "must be positive"))
        elif column == "AGE":
            checks.append(_check(lambda s: _between(s, 18, 100), "must be between 18 and 100"))
        elif column == "EDUCATION":
            checks.append(_check(lambda s: _in_values(s, {1, 2, 3, 4}), "must be in {1, 2, 3, 4}"))
        elif column in REPAYMENT_MODEL_COLUMNS:
            checks.append(
                _check(lambda s: _in_values(s, set(range(-2, 10))), "must be in -2 through 9")
            )
        columns[column] = _pandera_column(checks=checks)
    return _pandera_schema("ModelInputSchema", columns, _validate_model_fallback)


def _build_target_schema() -> Any:
    columns = {
        TARGET_COLUMN: _pandera_column(
            checks=[
                _check(_numeric, "must contain non-null numeric values"),
                _check(_integral, "must contain integer-valued numbers"),
                _check(lambda s: _in_values(s, {0, 1}), "must be binary 0/1"),
            ]
        )
    }
    return _pandera_schema("TargetSchema", columns, _validate_target_fallback)


def _build_sensitive_schema() -> Any:
    columns = {
        "SEX": _pandera_column(
            checks=[
                _check(_integral, "must contain integer-valued numbers"),
                _check(lambda s: _in_values(s, {1, 2}), "must be in {1, 2}"),
            ]
        ),
        "MARRIAGE": _pandera_column(
            checks=[
                _check(_integral, "must contain integer-valued numbers"),
                _check(lambda s: _in_values(s, {1, 2, 3}), "must be in {1, 2, 3}"),
            ]
        ),
    }
    return _pandera_schema("SensitiveAttributeSchema", columns, _validate_sensitive_fallback)


RAW_DATA_SCHEMA = _build_raw_schema()
MODEL_INPUT_SCHEMA = _build_model_schema()
TARGET_SCHEMA = _build_target_schema()
SENSITIVE_ATTRIBUTE_SCHEMA = _build_sensitive_schema()


def validate_raw_dataset(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate the unmodified UCI source columns and return the same frame."""
    _validate_raw_fallback(frame)
    return RAW_DATA_SCHEMA.validate(frame, lazy=True)


def validate_model_input(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate the 21 prepared model features, excluding ID and sensitive fields."""
    _validate_model_fallback(frame)
    return MODEL_INPUT_SCHEMA.validate(frame, lazy=True)


def validate_target(target: pd.Series | pd.DataFrame) -> pd.Series:
    """Validate a binary default target without changing its row index."""
    frame = target.to_frame(name=TARGET_COLUMN) if isinstance(target, pd.Series) else target
    _validate_target_fallback(frame)
    validated = TARGET_SCHEMA.validate(frame, lazy=True)
    return validated[TARGET_COLUMN]


def validate_sensitive_attributes(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate the separate, index-aligned SEX and MARRIAGE assessment fields."""
    _validate_sensitive_fallback(frame)
    return SENSITIVE_ATTRIBUTE_SCHEMA.validate(frame, lazy=True)
