"""Independent effective-challenge utilities; no development package imports."""
from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score

from validation.explainability import independent_logistic_regression

def compare_logistic_predictions(
    X_train: pd.DataFrame,
    y_train: Sequence[int],
    X_validation: pd.DataFrame,
    development_probabilities: Sequence[float],
) -> dict[str, float]:
    """Compare independent statsmodels LR scores against frozen development scores."""
    fitted, _, _ = independent_logistic_regression(X_train, y_train)

    def encode(frame: pd.DataFrame) -> pd.DataFrame:
        result = frame.copy(deep=True)
        if "EDUCATION" in result:
            result["EDUCATION"] = result["EDUCATION"].astype("category")
            result = pd.get_dummies(
                result, columns=["EDUCATION"], prefix="EDUCATION",
                drop_first=True, dtype=float,
            )
        return result

    train_design = encode(X_train)
    validation_design = encode(X_validation)
    columns = list(fitted.model.exog_names)
    feature_columns = [name for name in columns if name != "const"]
    train_design = train_design.reindex(columns=feature_columns, fill_value=0).astype(float)
    validation_design = validation_design.reindex(
        columns=feature_columns, fill_value=0
    ).astype(float)
    means = train_design.mean()
    scales = train_design.std(ddof=0).replace(0, 1)
    validation_design = (validation_design - means) / scales
    validation_design = sm.add_constant(validation_design, has_constant="add")
    independent = np.asarray(fitted.predict(validation_design), dtype=float)
    development = np.asarray(development_probabilities, dtype=float)
    if len(independent) != len(development) or not np.isfinite(development).all():
        raise ValueError(\n            "Development and independent probability vectors must align and be finite."\n        )
    difference = np.abs(independent - development)
    return {
        "mean_absolute_probability_difference": float(difference.mean()),
        "maximum_absolute_probability_difference": float(difference.max()),
    }


def replicate_from_manifest(
    manifest_path: str | Path,
    estimator_factory: Callable[[Mapping[str, Any]], Any],
    X_train: pd.DataFrame, y_train: Sequence[int],
    X_validation: pd.DataFrame, y_validation: Sequence[int],
    *, tolerance: float = 1e-6,
) -> dict[str, float | bool]:
    """Recreate declared candidate from a manifest using train/validation only."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if manifest.get("test_data_accessed") is not False:
        raise ValueError("Training manifest does not attest that test data remained untouched.")
    parameters = manifest.get("best_hyperparameters")
    if not isinstance(parameters, dict):
        raise ValueError("Manifest has no best_hyperparameters mapping.")
    estimator = estimator_factory(parameters)
    estimator.fit(X_train, np.asarray(y_train, dtype=int))
    probability = estimator.predict_proba(X_validation)[:, 1]
    auc = float(roc_auc_score(y_validation, probability))
    recorded = manifest.get("validation_metrics", {}).get("roc_auc")
    if recorded is None:
        recorded = manifest.get("metrics", {}).get("validation_roc_auc")
    if recorded is None:
        raise ValueError("Manifest does not record validation ROC-AUC for replication.")
    difference = abs(auc - float(recorded))
    return {
        "replicated_validation_auc": auc,
        "recorded_validation_auc": float(recorded),
        "absolute_auc_difference": difference,
        "tolerance": float(tolerance),
        "within_tolerance": bool(difference <= tolerance),
    }
