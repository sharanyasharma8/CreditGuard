"""Typed request and response contracts for the CreditGuard prediction API."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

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


class PredictionRequest(BaseModel):
    """One observation with exactly the 21 model features and optional reference."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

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
        """Accept JSON integers or floats, but never coerce strings or booleans."""
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("must be a JSON number")
        return float(value)

    @field_validator(*AMOUNT_COLUMNS)
    @classmethod
    def finite_amounts(cls, value: float) -> float:
        """Reject NaN and infinite monetary inputs; negative bills remain valid."""
        if not math.isfinite(value):
            raise ValueError("must be a finite number")
        return value

    @field_validator("customer_reference")
    @classmethod
    def clean_customer_reference(cls, value: str | None) -> str | None:
        """Reject blank references without exposing them in API errors or logs."""
        if value is not None and not value.strip():
            raise ValueError("must not be blank")
        return value

    def feature_values(self) -> dict[str, int | float]:
        """Return only the canonical model fields, in the upstream feature order."""
        values = self.model_dump(exclude={"customer_reference"})
        return {name: values[name] for name in FEATURE_COLUMNS}


class PredictionResponse(BaseModel):
    """One calibrated prediction and the configured operating decision."""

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
    count: int = Field(ge=0, le=1000)
    request_id: str


class ModelInfoResponse(BaseModel):
    """Public model metadata that contains no paths or secrets."""

    model_name: str
    model_version: str
    calibration_method: str
    threshold: float
    risk_band_configuration: Literal["provisional", "approved"]
    feature_names: list[str]
