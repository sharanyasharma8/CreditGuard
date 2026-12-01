"""Train-fold-safe feature engineering challenge for the UCI credit-default data.

The frozen 21-column model contract is never changed. Candidate summaries are
appended only inside this isolated challenger. This module does not import or
modify the project's development, training, or independent-validation code.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_FEATURE_COLUMNS = (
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
BILL_COLUMNS = tuple(f"BILL_AMT{month}" for month in range(1, 7))
PAYMENT_COLUMNS = tuple(f"PAY_AMT{month}" for month in range(1, 7))

DELAY_COUNT = "documented_delay_month_count"
MAX_DELAY = "maximum_documented_delay_code"
RECENCY_CONTRAST = "recent_minus_older_delay_month_count"
MEAN_UTILISATION = "mean_statement_utilisation"
PEAK_UTILISATION = "peak_statement_utilisation"
UTILISATION_SD = "statement_utilisation_std"
MEAN_PAYMENT = "mean_signed_log_previous_payment"
PAYMENT_SD = "signed_log_previous_payment_std"

FEATURE_FAMILIES: dict[str, tuple[str, ...]] = {
    "repayment": (DELAY_COUNT, MAX_DELAY, RECENCY_CONTRAST),
    "utilisation": (MEAN_UTILISATION, PEAK_UTILISATION, UTILISATION_SD),
    "payment_activity": (MEAN_PAYMENT, PAYMENT_SD),
}
SCREENING_FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "baseline_21": (),
    "delay_count_only": (DELAY_COUNT,),
    "maximum_severity_only": (MAX_DELAY,),
    "recency_only": (RECENCY_CONTRAST,),
    "repayment_two_feature": (DELAY_COUNT, MAX_DELAY),
    "repayment_three_feature": FEATURE_FAMILIES["repayment"],
    "utilisation_only": FEATURE_FAMILIES["utilisation"],
    "payment_activity_only": FEATURE_FAMILIES["payment_activity"],
    "all_eight_candidate_summaries": tuple(
        feature
        for family in FEATURE_FAMILIES.values()
        for feature in family
    ),
}
FINAL_CHALLENGER_FEATURES = (DELAY_COUNT, MAX_DELAY)


class FeatureEngineeringError(ValueError):
    """Raised when a source-shaped feature matrix violates the challenge contract."""


def _validate_features(frame: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("FeatureEngineeringTransformer requires a pandas DataFrame.")
    if tuple(frame.columns) != BASE_FEATURE_COLUMNS:
        raise FeatureEngineeringError(
            "Input features must contain the exact original 21 columns in canonical order."
        )
    try:
        values = frame.to_numpy(dtype=float)
    except (TypeError, ValueError) as error:
        raise FeatureEngineeringError("All 21 source features must be numeric.") from error
    if not np.isfinite(values).all():
        raise FeatureEngineeringError("Missing and non-finite source feature values are rejected.")
    limit = frame["LIMIT_BAL"].to_numpy(dtype=float)
    if np.any(limit <= 0):
        raise FeatureEngineeringError("LIMIT_BAL must be strictly positive for utilisation ratios.")
    education = frame["EDUCATION"].to_numpy(dtype=float)
    if not np.isin(education, [1, 2, 3, 4]).all():
        invalid = np.unique(education[~np.isin(education, [1, 2, 3, 4])]).tolist()
        raise FeatureEngineeringError(
            f"Unexpected prepared EDUCATION categories; observed values: {invalid}."
        )
    repayment = frame.loc[:, list(REPAYMENT_COLUMNS)].to_numpy(dtype=float)
    allowed = np.asarray([-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=float)
    if not np.isin(repayment, allowed).all():
        bad = np.unique(repayment[~np.isin(repayment, allowed)]).tolist()
        raise FeatureEngineeringError(
            f"Unexpected repayment codes; observed invalid values: {bad}."
        )
    return frame


def build_engineered_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Create a bounded set of transparent, row-local candidate summaries.

    Positive repayment codes 1..9 are counted as documented delay codes. The
    source's -2 and 0 codes remain untouched in the original columns and are
    not assigned additional semantics by these summaries. Bill amounts are
    never clipped; negative balances can therefore yield negative utilisation.
    Payment amounts use a signed log transform so negative edge values are not
    silently truncated, even though the supplied UCI sample has non-negative
    payment amounts.
    """
    source = _validate_features(frame)
    result = pd.DataFrame(index=source.index)

    repayment = source.loc[:, list(REPAYMENT_COLUMNS)].to_numpy(dtype=float)
    delayed = (repayment >= 1) & (repayment <= 9)
    recent_delay_count = delayed[:, :3].sum(axis=1)
    older_delay_count = delayed[:, 3:].sum(axis=1)
    result[DELAY_COUNT] = delayed.sum(axis=1).astype(float)
    result[MAX_DELAY] = np.where(delayed, repayment, 0.0).max(axis=1)
    result[RECENCY_CONTRAST] = (recent_delay_count - older_delay_count).astype(float)

    bill = source.loc[:, list(BILL_COLUMNS)].to_numpy(dtype=float)
    limit = source["LIMIT_BAL"].to_numpy(dtype=float)
    utilisation = bill / limit[:, None]
    result[MEAN_UTILISATION] = utilisation.mean(axis=1)
    result[PEAK_UTILISATION] = utilisation.max(axis=1)
    result[UTILISATION_SD] = utilisation.std(axis=1, ddof=0)

    payment = source.loc[:, list(PAYMENT_COLUMNS)].to_numpy(dtype=float)
    signed_log_payment = np.sign(payment) * np.log1p(np.abs(payment))
    result[MEAN_PAYMENT] = signed_log_payment.mean(axis=1)
    result[PAYMENT_SD] = signed_log_payment.std(axis=1, ddof=0)
    if not np.isfinite(result.to_numpy(dtype=float)).all():
        raise FeatureEngineeringError("Engineered feature values must be finite.")
    return result


class FeatureEngineeringTransformer(BaseEstimator, TransformerMixin):
    """Append the requested deterministic summaries without changing baseline inputs."""

    def __init__(self, features: Sequence[str] = FINAL_CHALLENGER_FEATURES) -> None:
        self.features = tuple(features)

    def fit(self, X: pd.DataFrame, y: Any = None) -> FeatureEngineeringTransformer:
        del y
        _validate_features(X)
        unknown = sorted(set(self.features).difference(
            feature for family in FEATURE_FAMILIES.values() for feature in family
        ))
        if unknown:
            raise FeatureEngineeringError(f"Unknown engineered feature names: {unknown}.")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        _validate_features(X)
        engineered = build_engineered_features(X).loc[:, list(self.features)]
        transformed = pd.concat([X.copy(), engineered], axis=1)
        if tuple(transformed.columns[: len(BASE_FEATURE_COLUMNS)]) != BASE_FEATURE_COLUMNS:
            raise RuntimeError("The original 21-feature prefix was not preserved.")
        return transformed

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        del input_features
        return np.asarray([*BASE_FEATURE_COLUMNS, *self.features], dtype=object)


def build_logistic_pipeline(
    engineered_features: Sequence[str] = FINAL_CHALLENGER_FEATURES,
    *,
    regularization_c: float = 0.1,
    random_seed: int = 42,
) -> Pipeline:
    """Create an unfitted baseline/challenger pipeline.

    All numeric scaling and education one-hot encoding are fit only when the
    returned pipeline is fit on the current training fold. A zero-length feature
    tuple produces the original 21-feature baseline.
    """
    features = tuple(engineered_features)
    unknown = sorted(set(features).difference(
        feature for family in FEATURE_FAMILIES.values() for feature in family
    ))
    if unknown:
        raise FeatureEngineeringError(f"Unknown engineered feature names: {unknown}.")
    if not np.isfinite(regularization_c) or regularization_c <= 0:
        raise ValueError("regularization_c must be finite and strictly positive.")
    expanded_columns = (*BASE_FEATURE_COLUMNS, *features)
    numeric_columns = [column for column in expanded_columns if column != "EDUCATION"]
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_columns),
            ("education", OneHotEncoder(handle_unknown="ignore"), ["EDUCATION"]),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("feature_engineering", FeatureEngineeringTransformer(features)),
            ("preprocessor", preprocessor),
            (
                "model",
                LogisticRegression(
                    C=float(regularization_c),
                    max_iter=2_000,
                    solver="lbfgs",
                    random_state=int(random_seed),
                ),
            ),
        ]
    )
