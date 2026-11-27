"""Typed request and response contracts for CreditGuard prediction serving."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, RootModel, field_validator

FEATURE_COLUMNS = (
    "LIMIT_BAL",
    "EDUCATION",
    "AGE",
    "PAY_1",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "PAY_AMT4",
    "PAY_AMT5",
    "PAY_AMT6",
)
REPAYMENT_COLUMNS = ("PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6")
AMOUNT_COLUMNS = (
    "LIMIT_BAL",
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "PAY_AMT4",
    "PAY_AMT5",
    "PAY_AMT6",
)
INTEGER_COLUMNS = ("EDUCATION", "AGE", *REPAYMENT_COLUMNS)


class PredictionRequest(BaseModel):
    """One prepared observation; non-predictive reference metadata is optional."""

    model_config = ConfigDict(extra="forbid")

    LIMIT_BAL: float = Field(gt=0)
    EDUCATION: int = Field(strict=True, ge=1, le=4)
    AGE: int = Field(strict=True, ge=18, le=100)
    PAY_1: int = Field(strict=True, ge=-2, le=9)
    PAY_2: int = Field(strict=True, ge=-2, le=9)
    PAY_3: int = Field(strict=True, ge=-2, le=9)
    PAY_4: int = Field(strict=True, ge=-2, le=9)
    PAY_5: int = Field(strict=True, ge=-2, le=9)
    PAY_6: int = Field(strict=True, ge=-2, le=9)
    BILL_AMT1: float
    BILL_AMT2: float
    BILL_AMT3: float
    BILL_AMT4: float
    BILL_AMT5: float
    BILL_AMT6: float
    PAY_AMT1: float
    PAY_AMT2: float
    PAY_AMT3: float
    PAY_AMT4: float
    PAY_AMT5: float
    PAY_AMT6: float
    customer_reference: str | None = Field(default=None, min_length=1, max_length=256)

    @field_validator(*AMOUNT_COLUMNS, mode="before")
    @classmethod
    def numeric_amounts_only(cls, value: object) -> float:
        """Accept JSON numbers only and reject booleans, strings and non-finite values."""
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("must be a JSON number")
        if not math.isfinite(value):
            raise ValueError("must be finite")
        return float(value)

    @field_validator("customer_reference")
    @classmethod
    def clean_customer_reference(cls, value: str | None) -> str | None:
        """Reject blank references without disclosing their values."""
        if value is not None and not value.strip():
            raise ValueError("must not be blank")
        return value

    def feature_values(self) -> dict[str, int | float]:
        """Return only the 21 model inputs in the upstream training order."""
        values = self.model_dump(exclude={"customer_reference"})
        return {name: values[name] for name in FEATURE_COLUMNS}


class PredictionBatchRequest(RootModel[list[PredictionRequest]]):
    """A JSON array of prediction records.

    The API applies the 1,000-record limit after parsing so oversized batches
    receive HTTP 413 rather than a schema-validation response.
    """


class PredictionResponse(BaseModel):
    """One calibrated score and the configured operating decision."""

    model_config = ConfigDict(extra="forbid")

    probability_of_default: float = Field(ge=0.0, le=1.0)
    risk_band: Literal["Low", "Medium", "High"]
    decision: Literal["flag", "no_flag"]
    threshold: float = Field(ge=0.0, le=1.0)
    model_version: str
    request_id: str


class BatchPredictionResponse(BaseModel):
    """Typed response for a batch prediction request."""

    model_config = ConfigDict(extra="forbid")

    predictions: list[PredictionResponse]
    count: int = Field(ge=1, le=1000)
    request_id: str


class ModelInfoResponse(BaseModel):
    """Public model metadata without artifact paths, checksums or secrets."""

    model_name: str
    model_version: str
    calibration_method: str
    threshold: float = Field(ge=0.0, le=1.0)
    risk_band_configuration: Literal["provisional", "approved"]
    feature_names: list[str]
