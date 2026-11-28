"""Model-specific scikit-learn preprocessing pipelines for CreditGuard.

Factories return unfitted pipelines. The training account must call fit only with
X_train/y_train; the same fitted pipeline is then used for validation, test and
serving inputs. No transformation is fitted at module import time.
"""

from __future__ import annotations

from typing import Any

from common.data_schemas import MODEL_FEATURE_COLUMNS

MODEL_NAMES = ("logistic_regression", "random_forest", "xgboost")
EDUCATION_COLUMN = ("EDUCATION",)
NUMERIC_FEATURE_COLUMNS = tuple(
    column for column in MODEL_FEATURE_COLUMNS if column != "EDUCATION"
)


def build_preprocessor(model_name: str) -> Any:
    """Build an unfitted ColumnTransformer for one of the three candidate models.

    Logistic Regression scales numeric fields and one-hot encodes EDUCATION with
    handle_unknown='ignore'. Random Forest and XGBoost pass all 21 model inputs
    through unchanged and in the canonical order. ID, SEX and MARRIAGE are never
    selected by any preprocessor.
    """
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Unknown model_name {model_name!r}; expected one of {MODEL_NAMES}.")
    try:
        from sklearn.compose import ColumnTransformer
        from sklearn.preprocessing import OneHotEncoder, StandardScaler
    except ImportError as error:  # pragma: no cover - dependency installation issue
        raise ImportError(
            "scikit-learn is required to build CreditGuard feature pipelines. "
            "Install the project development requirements."
        ) from error

    if model_name == "logistic_regression":
        return ColumnTransformer(
            transformers=[
                ("numeric", StandardScaler(), list(NUMERIC_FEATURE_COLUMNS)),
                (
                    "education",
                    OneHotEncoder(handle_unknown="ignore"),
                    list(EDUCATION_COLUMN),
                ),
            ],
            remainder="drop",
        )

    return ColumnTransformer(
        transformers=[
            ("model_inputs", "passthrough", list(MODEL_FEATURE_COLUMNS)),
        ],
        remainder="drop",
    )


def build_feature_pipeline(model_name: str) -> Any:
    """Return an unfitted preprocessing-only sklearn Pipeline for inspection/use."""
    try:
        from sklearn.pipeline import Pipeline
    except ImportError as error:  # pragma: no cover - dependency installation issue
        raise ImportError("scikit-learn is required to build feature pipelines.") from error
    return Pipeline(steps=[("preprocessor", build_preprocessor(model_name))])


def build_model_pipeline(model_name: str, estimator: Any) -> Any:
    """Return the complete unfitted preprocessing-plus-estimator Pipeline.

    The final step is named model so the training account can use standard
    scikit-learn search parameters such as model__C or model__max_depth.
    Fit the returned object on the training split only.
    """
    if estimator is None:
        raise ValueError("An unfitted scikit-learn estimator must be supplied.")
    try:
        from sklearn.pipeline import Pipeline
    except ImportError as error:  # pragma: no cover - dependency installation issue
        raise ImportError("scikit-learn is required to build model pipelines.") from error
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(model_name)),
            ("model", estimator),
        ]
    )


def transformed_feature_names(fitted_pipeline: Any) -> tuple[str, ...]:
    """Return the fitted preprocessor's output feature names in model order."""
    if not hasattr(fitted_pipeline, "named_steps"):
        raise TypeError("Expected a fitted scikit-learn Pipeline.")
    preprocessor = fitted_pipeline.named_steps.get("preprocessor")
    if preprocessor is None or not hasattr(preprocessor, "get_feature_names_out"):
        raise ValueError("Pipeline does not contain a fitted compatible preprocessor.")
    return tuple(str(name) for name in preprocessor.get_feature_names_out())
