"""Independent, group-aware Logistic Regression challenger.

The challenger learns preprocessing and coefficients from training sidecars only.
Validation labels are used for scoring only. No development package is imported.
"""
from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def _binary_target(values: Sequence[int], rows: int, name: str) -> np.ndarray:
    target = np.asarray(values)
    if (
        target.ndim != 1
        or len(target) != rows
        or pd.isna(target).any()
        or not set(np.unique(target)).issubset({0, 1})
        or set(np.unique(target)) != {0, 1}
    ):
        raise ValueError(f"{name} labels must align and contain both binary classes.")
    return target.astype(int)


def _pipeline(feature_columns: Sequence[str], random_seed: int) -> Pipeline:
    """Build a simple fixed LR pipeline; no hyperparameter search is performed."""
    columns = list(feature_columns)
    if "EDUCATION" not in columns:
        raise ValueError("The model feature schema must contain EDUCATION.")
    numeric = [column for column in columns if column != "EDUCATION"]
    transformer = ColumnTransformer(
        transformers=[
            (
                "education",
                OneHotEncoder(drop="first", handle_unknown="ignore"),
                ["EDUCATION"],
            ),
            ("numeric", StandardScaler(), numeric),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline(
        [
            ("preprocessor", transformer),
            (
                "logistic_regression",
                LogisticRegression(
                    C=1.0,
                    max_iter=2000,
                    solver="lbfgs",
                    random_state=random_seed,
                ),
            ),
        ]
    )


def fit_independent_logistic_challenger(
    X_train: pd.DataFrame,
    y_train: Sequence[int],
    X_validation: pd.DataFrame,
    y_validation: Sequence[int],
    duplicate_group_ids_train: Sequence[str],
    *,
    n_splits: int = 5,
    random_seed: int = 42,
) -> dict[str, Any]:
    """Run StratifiedGroupKFold and a final train-only LR fit.

    Each repeated-feature group is wholly assigned to one CV fold. Validation rows
    and labels are never used for fitting or CV. The fixed C=1 baseline is a
    deliberately simple independent challenger, not a tuning or champion search.
    """
    if not isinstance(X_train, pd.DataFrame) or not isinstance(X_validation, pd.DataFrame):
        raise ValueError("Training and validation features must be DataFrames.")
    if X_train.empty or X_validation.empty:
        raise ValueError("Training and validation feature frames must be non-empty.")
    if not X_train.columns.equals(X_validation.columns):
        raise ValueError("Training and validation feature columns must match in exact order.")
    if not X_train.columns.is_unique:
        raise ValueError("Predictive feature columns must be unique.")
    if {"ID", "SEX", "MARRIAGE"}.intersection(X_train.columns):
        raise ValueError("ID, SEX and MARRIAGE must remain outside the predictor matrix.")
    if X_train.isna().any().any() or X_validation.isna().any().any():
        raise ValueError("Training and validation predictors must be complete.")
    if not np.isfinite(X_train.to_numpy(dtype=float)).all():
        raise ValueError("Training predictors must be finite.")
    if not np.isfinite(X_validation.to_numpy(dtype=float)).all():
        raise ValueError("Validation predictors must be finite.")
    if isinstance(y_train, pd.Series) and not X_train.index.equals(y_train.index):
        raise ValueError("Training features and labels must align by index.")
    if isinstance(y_validation, pd.Series) and not X_validation.index.equals(
        y_validation.index
    ):
        raise ValueError("Validation features and labels must align by index.")
    if isinstance(duplicate_group_ids_train, pd.Series) and not X_train.index.equals(
        duplicate_group_ids_train.index
    ):
        raise ValueError("Training features and duplicate-group IDs must align by index.")

    train_target = _binary_target(y_train, len(X_train), "Training")
    validation_target = _binary_target(y_validation, len(X_validation), "Validation")
    groups = np.asarray(duplicate_group_ids_train, dtype=object)
    if groups.ndim != 1 or len(groups) != len(X_train):
        raise ValueError("Training duplicate-group IDs must align with training rows.")
    if pd.isna(groups).any() or any(not str(value).strip() for value in groups):
        raise ValueError("Training duplicate-group IDs must be present and non-blank.")
    if len(pd.unique(groups)) < n_splits:
        raise ValueError("There are too few independent training groups for grouped CV.")
    if n_splits < 2:
        raise ValueError("n_splits must be at least two.")

    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_seed,
    )
    folds = []
    for fold_number, (fit_positions, heldout_positions) in enumerate(
        splitter.split(X_train, train_target, groups),
        start=1,
    ):
        fit_groups = set(groups[fit_positions])
        heldout_groups = set(groups[heldout_positions])
        if fit_groups.intersection(heldout_groups):
            raise RuntimeError("A duplicate group crossed independent CV folds.")
        y_fit = train_target[fit_positions]
        y_heldout = train_target[heldout_positions]
        if len(np.unique(y_fit)) != 2 or len(np.unique(y_heldout)) != 2:
            raise ValueError(
                f"Grouped CV fold {fold_number} does not contain both target classes."
            )
        model = _pipeline(X_train.columns, random_seed)
        model.fit(X_train.iloc[fit_positions], y_fit)
        probability = model.predict_proba(X_train.iloc[heldout_positions])[:, 1]
        folds.append(
            {
                "fold": fold_number,
                "fit_rows": int(len(fit_positions)),
                "heldout_rows": int(len(heldout_positions)),
                "fit_groups": int(len(fit_groups)),
                "heldout_groups": int(len(heldout_groups)),
                "group_overlap": False,
                "roc_auc": float(roc_auc_score(y_heldout, probability)),
                "log_loss": float(log_loss(y_heldout, probability, labels=[0, 1])),
                "brier_score": float(brier_score_loss(y_heldout, probability)),
            }
        )
    fold_frame = pd.DataFrame(folds)

    final_model = _pipeline(X_train.columns, random_seed)
    final_model.fit(X_train, train_target)
    validation_probability = final_model.predict_proba(X_validation)[:, 1]
    if (
        not np.isfinite(validation_probability).all()
        or ((validation_probability < 0) | (validation_probability > 1)).any()
    ):
        raise RuntimeError("Independent challenger produced invalid probabilities.")

    preprocessor = final_model.named_steps["preprocessor"]
    estimator = final_model.named_steps["logistic_regression"]
    feature_names = preprocessor.get_feature_names_out()
    coefficients = pd.DataFrame(
        {
            "feature": feature_names,
            "coefficient": estimator.coef_[0],
            "odds_ratio": np.exp(np.clip(estimator.coef_[0], -50, 50)),
        }
    )
    metrics = {
        "training_rows": int(len(X_train)),
        "training_groups": int(len(pd.unique(groups))),
        "validation_rows": int(len(X_validation)),
        "validation_default_rate": float(validation_target.mean()),
        "validation_roc_auc": float(roc_auc_score(validation_target, validation_probability)),
        "validation_log_loss": float(
            log_loss(validation_target, validation_probability, labels=[0, 1])
        ),
        "validation_brier_score": float(
            brier_score_loss(validation_target, validation_probability)
        ),
        "cv_folds": int(len(fold_frame)),
        "cv_roc_auc_mean": float(fold_frame["roc_auc"].mean()),
        "cv_roc_auc_std": float(fold_frame["roc_auc"].std(ddof=1)),
        "cv_log_loss_mean": float(fold_frame["log_loss"].mean()),
        "cv_log_loss_std": float(fold_frame["log_loss"].std(ddof=1)),
        "cv_brier_score_mean": float(fold_frame["brier_score"].mean()),
        "fit_method": "sklearn LogisticRegression(C=1.0); independent fixed baseline",
        "cross_validation": "StratifiedGroupKFold with duplicate_group_id",
        "preprocessing_fit_inside_each_cv_fold": True,
        "validation_used_for_fit": False,
        "test_data_used": False,
        "hyperparameter_search_performed": False,
        "champion_selected": False,
    }
    return {
        "model": final_model,
        "coefficients": coefficients,
        "cv_folds": fold_frame,
        "validation_probability": validation_probability,
        "metrics": metrics,
    }


def compare_logistic_predictions(
    X_train: pd.DataFrame,
    y_train: Sequence[int],
    X_validation: pd.DataFrame,
    development_probabilities: Sequence[float],
) -> dict[str, float]:
    """Compare independent statsmodels LR scores against frozen development scores."""
    import statsmodels.api as sm

    from validation.explainability import independent_logistic_regression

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
        raise ValueError(
            "Development and independent probability vectors must align and be finite."
        )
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


def fit_statsmodels_logistic_challenger(
    X_train: pd.DataFrame,
    y_train: Sequence[int],
    X_validation: pd.DataFrame,
    y_validation: Sequence[int],
) -> dict[str, Any]:
    """Fit an independently preprocessed statsmodels Logit on training rows only.

    EDUCATION is one-hot encoded from training-observed categories. All other
    numeric features are standardized using training means/stds only. Unseen
    validation education codes are mapped to an all-zero dummy vector and are
    counted explicitly. No development package is imported or called.
    """
    import statsmodels.api as sm
    from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    from validation.explainability import _binary_target

    if not isinstance(X_train, pd.DataFrame) or not isinstance(X_validation, pd.DataFrame):
        raise ValueError("Training and validation features must be DataFrames.")
    if X_train.empty or X_validation.empty:
        raise ValueError("Training and validation features must be non-empty.")
    if not X_train.columns.equals(X_validation.columns) or not X_train.columns.is_unique:
        raise ValueError("Training and validation features must have identical ordered columns.")
    if {"ID", "SEX", "MARRIAGE"}.intersection(X_train.columns):
        raise ValueError("ID, SEX and MARRIAGE must be excluded from the challenger.")
    if X_train.isna().any().any() or X_validation.isna().any().any():
        raise ValueError("Challenger predictors must be complete.")
    if not np.isfinite(X_train.to_numpy(dtype=float)).all():
        raise ValueError("Training predictors must be finite.")
    if not np.isfinite(X_validation.to_numpy(dtype=float)).all():
        raise ValueError("Validation predictors must be finite.")
    train_target = _binary_target(y_train, len(X_train))
    validation_target = _binary_target(y_validation, len(X_validation))

    train_design = X_train.copy(deep=True)
    validation_design = X_validation.copy(deep=True)
    education_categories: list[int] = []
    unseen_education_rows = 0
    if "EDUCATION" in train_design:
        education_categories = sorted(
            int(value) for value in pd.unique(train_design["EDUCATION"])
        )
        unknown = ~validation_design["EDUCATION"].isin(education_categories)
        unseen_education_rows = int(unknown.sum())
        train_design["EDUCATION"] = pd.Categorical(
            train_design["EDUCATION"], categories=education_categories
        )
        validation_design["EDUCATION"] = pd.Categorical(
            validation_design["EDUCATION"], categories=education_categories
        )
        train_design = pd.get_dummies(
            train_design, columns=["EDUCATION"], prefix="EDUCATION",
            drop_first=True, dtype=float,
        )
        validation_design = pd.get_dummies(
            validation_design, columns=["EDUCATION"], prefix="EDUCATION",
            drop_first=True, dtype=float,
        )
    validation_design = validation_design.reindex(
        columns=train_design.columns, fill_value=0
    ).astype(float)
    numeric_columns = list(train_design.select_dtypes(include=np.number).columns)
    means = train_design[numeric_columns].mean()
    scales = train_design[numeric_columns].std(ddof=0).replace(0, 1)
    train_design[numeric_columns] = (train_design[numeric_columns] - means) / scales
    validation_design[numeric_columns] = (
        validation_design[numeric_columns] - means
    ) / scales
    train_design = sm.add_constant(train_design, has_constant="add")
    validation_design = sm.add_constant(validation_design, has_constant="add")

    fitted = sm.Logit(train_target, train_design).fit(disp=False, maxiter=300)
    probability = np.asarray(fitted.predict(validation_design), dtype=float)
    if not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
        raise RuntimeError("Independent statsmodels challenger produced invalid probabilities.")

    confidence = fitted.conf_int()
    coefficients = pd.DataFrame(
        {
            "feature": fitted.params.index.astype(str),
            "coefficient": fitted.params.to_numpy(dtype=float),
            "odds_ratio": np.exp(np.clip(fitted.params.to_numpy(dtype=float), -50, 50)),
            "p_value": fitted.pvalues.to_numpy(dtype=float),
            "ci_lower": confidence[0].to_numpy(dtype=float),
            "ci_upper": confidence[1].to_numpy(dtype=float),
        }
    )
    design_matrix = train_design.to_numpy(dtype=float)
    vif_rows = []
    for position, name in enumerate(train_design.columns):
        if name == "const":
            continue
        try:
            vif = float(variance_inflation_factor(design_matrix, position))
        except (ValueError, np.linalg.LinAlgError, ZeroDivisionError):
            vif = float("inf")
        vif_rows.append({"feature": str(name), "vif": vif})

    metrics = {
        "training_rows": int(len(X_train)),
        "validation_rows": int(len(X_validation)),
        "validation_roc_auc": float(roc_auc_score(validation_target, probability)),
        "validation_log_loss": float(
            log_loss(validation_target, probability, labels=[0, 1])
        ),
        "validation_brier_score": float(
            brier_score_loss(validation_target, probability)
        ),
        "fit_converged": bool(fitted.mle_retvals.get("converged", False)),
        "iterations": int(fitted.mle_retvals.get("iterations", -1)),
        "unseen_validation_education_rows": unseen_education_rows,
        "training_education_categories": education_categories,
        "validation_used_for_fit": False,
        "development_code_imported": False,
        "test_data_used": False,
        "hyperparameter_search_performed": False,
        "champion_selected": False,
    }
    return {
        "model": fitted,
        "coefficients": coefficients,
        "vif": pd.DataFrame(vif_rows),
        "validation_probability": probability,
        "metrics": metrics,
        "design_columns": list(train_design.columns),
    }

