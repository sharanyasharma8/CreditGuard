"""Independent explainability and conceptual-soundness checks.

Explanations describe fitted model behaviour; they are not causal effects.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score
from statsmodels.stats.outliers_influence import variance_inflation_factor


def _binary_target(y: Sequence[int], expected_length: int) -> np.ndarray:
    """Validate binary labels before conversion so fractional labels are not truncated."""
    target = np.asarray(y)
    if (
        target.ndim != 1
        or len(target) != expected_length
        or pd.isna(target).any()
        or not set(np.unique(target)).issubset({0, 1})
        or set(np.unique(target)) != {0, 1}
    ):
        raise ValueError("y must align with the data and contain both binary classes.")
    return target.astype(int)


def independent_logistic_regression(
    X: pd.DataFrame, y: Sequence[int]
) -> tuple[Any, pd.DataFrame, pd.DataFrame]:
    """Fit a separate statsmodels logit using independently coded scaling and dummies."""
    if not isinstance(X, pd.DataFrame) or X.empty or not X.columns.is_unique:
        raise ValueError("X must be a non-empty DataFrame with unique columns.")
    target = _binary_target(y, len(X))
    numeric_input = X.select_dtypes(include=np.number)
    if numeric_input.isna().any().any() or not np.isfinite(
        numeric_input.to_numpy(dtype=float)
    ).all():
        raise ValueError("Numeric predictors must be complete and finite.")
    if X.isna().any().any():
        raise ValueError("Predictors must not contain missing values.")
    design = X.copy(deep=True)
    if "EDUCATION" in design:
        design["EDUCATION"] = design["EDUCATION"].astype("category")
        design = pd.get_dummies(
            design, columns=["EDUCATION"], prefix="EDUCATION", drop_first=True,
            dtype=float,
        )
    numeric = list(design.select_dtypes(include=np.number).columns)
    means = design[numeric].mean()
    scales = design[numeric].std(ddof=0).replace(0, 1)
    design[numeric] = (design[numeric] - means) / scales
    design = sm.add_constant(design.astype(float), has_constant="add")
    fitted = sm.Logit(target, design).fit(disp=False, maxiter=300)
    confidence = fitted.conf_int()
    summary = pd.DataFrame({
        "feature": fitted.params.index,
        "coefficient": fitted.params.to_numpy(),
        "odds_ratio": np.exp(np.clip(fitted.params.to_numpy(), -50, 50)),
        "p_value": fitted.pvalues.to_numpy(),
        "ci_lower": confidence[0].to_numpy(),
        "ci_upper": confidence[1].to_numpy(),
    })
    matrix = design.to_numpy(dtype=float)
    vif_rows = []
    for position, name in enumerate(design.columns):
        if name == "const":
            continue
        try:
            value = float(variance_inflation_factor(matrix, position))
        except (ValueError, np.linalg.LinAlgError):
            value = float("inf")
        vif_rows.append({"feature": name, "vif": value})
    return fitted, summary, pd.DataFrame(vif_rows)


def grouped_permutation_importance(
    estimator: Any,
    X: pd.DataFrame,
    y: Sequence[int],
    feature_groups: Mapping[str, Sequence[str]],
    *,
    n_repeats: int = 10,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Permute all columns in each correlated group together on supplied validation data."""
    if n_repeats < 1:
        raise ValueError("n_repeats must be positive.")
    target = _binary_target(y, len(X))
    if isinstance(y, pd.Series) and not X.index.equals(y.index):
        raise ValueError("Permutation importance features and labels must align by index.")
    if X.empty or X.isna().any().any():
        raise ValueError("Permutation importance requires complete non-empty features.")

    baseline = roc_auc_score(target, estimator.predict_proba(X)[:, 1])
    rng = np.random.default_rng(random_seed)
    rows = []
    for group_name, columns in feature_groups.items():
        selected = list(columns)
        missing = set(selected) - set(X.columns)
        if not selected or missing:
            raise ValueError(f"Invalid feature group {group_name}: missing {sorted(missing)}")
        drops = []
        for _ in range(n_repeats):
            shuffled = X.copy(deep=True)
            order = rng.permutation(len(shuffled))
            shuffled.loc[:, selected] = X.iloc[order][selected].to_numpy()
            score = roc_auc_score(target, estimator.predict_proba(shuffled)[:, 1])
            drops.append(float(baseline - score))
        rows.append({
            "feature_group": group_name,
            "baseline_auc": float(baseline),
            "importance_mean": float(np.mean(drops)),
            "importance_std": float(np.std(drops, ddof=1)) if n_repeats > 1 else 0.0,
            "repeats": int(n_repeats),
        })
    return pd.DataFrame(rows).sort_values("importance_mean", ascending=False)


def partial_dependence_table(
    estimator: Any,
    X: pd.DataFrame,
    features: Sequence[str],
    *,
    grid_size: int = 20,
) -> pd.DataFrame:
    """Calculate one-way average partial dependence by replacing one feature at a time."""
    if grid_size < 2:
        raise ValueError("grid_size must be at least 2.")
    if X.empty or X.isna().any().any():
        raise ValueError("Partial dependence requires complete non-empty features.")
    rows = []
    for feature in features:
        if feature not in X:
            raise ValueError(f"Feature not found: {feature}")
        observed = pd.to_numeric(X[feature], errors="coerce").dropna()
        if observed.empty or not np.isfinite(observed.to_numpy(dtype=float)).all():
            raise ValueError(f"Feature {feature} has no finite numeric observations.")
        grid = np.unique(np.quantile(observed, np.linspace(0, 1, grid_size)))
        for value in grid:
            sample = X.copy(deep=True)
            sample[feature] = value
            risk = estimator.predict_proba(sample)[:, 1]
            rows.append({
                "feature": feature,
                "feature_value": float(value),
                "mean_predicted_probability": float(np.mean(risk)),
            })
    return pd.DataFrame(rows)


def repayment_direction_checks(
    estimator: Any,
    X: pd.DataFrame,
    repayment_columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Probe whether increasing ordinal repayment-status codes ever lower risk."""
    columns = list(repayment_columns or [
        name for name in X.columns if name.startswith("PAY_")
    ])
    rows = []
    for column in columns:
        if column not in X:
            raise ValueError(f"Repayment feature not found: {column}")
        values = pd.to_numeric(X[column], errors="raise")
        if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
            raise ValueError(f"Repayment feature {column} must be complete and finite.")
        levels = np.sort(values.unique())
        for lower, upper in zip(levels[:-1], levels[1:], strict=True):
            low_frame = X.copy(deep=True)
            high_frame = X.copy(deep=True)
            low_frame[column] = lower
            high_frame[column] = upper
            low_risk = float(estimator.predict_proba(low_frame)[:, 1].mean())
            high_risk = float(estimator.predict_proba(high_frame)[:, 1].mean())
            rows.append({
                "feature": column, "lower_code": float(lower), "higher_code": float(upper),
                "mean_risk_lower": low_risk, "mean_risk_higher": high_risk,
                "risk_change": high_risk - low_risk,
                "directional_violation": bool(high_risk + 1e-12 < low_risk),
                "interpretation": "Ordinal-code probe only; not a literal month count.",
            })
    return pd.DataFrame(rows)


def feature_group_ablation(
    X_train: pd.DataFrame,
    y_train: Sequence[int],
    X_validation: pd.DataFrame,
    y_validation: Sequence[int],
    feature_groups: Mapping[str, Sequence[str]],
    estimator_factory: Callable[[Sequence[str]], Any],
) -> pd.DataFrame:
    """Refit on training rows and measure validation AUC after dropping each group."""
    if not X_train.columns.equals(X_validation.columns):
        raise ValueError("Training and validation features must have identical ordered columns.")
    if X_train.empty or X_validation.empty:
        raise ValueError("Training and validation features must be non-empty.")
    if X_train.isna().any().any() or X_validation.isna().any().any():
        raise ValueError("Ablation features must not contain missing values.")
    if isinstance(y_train, pd.Series) and not X_train.index.equals(y_train.index):
        raise ValueError("Training ablation features and labels must align by index.")
    if (
        isinstance(y_validation, pd.Series)
        and not X_validation.index.equals(y_validation.index)
    ):
        raise ValueError("Validation ablation features and labels must align by index.")
    train_target = _binary_target(y_train, len(X_train))
    validation_target = _binary_target(y_validation, len(X_validation))
    rows = []
    for group_name, group_columns in feature_groups.items():
        dropped = set(group_columns)
        missing = dropped - set(X_train.columns)
        if not dropped or missing:
            raise ValueError(
                f"Ablation {group_name} has empty or unknown features: {sorted(missing)}"
            )
        retained = [name for name in X_train.columns if name not in dropped]
        if not retained:
            raise ValueError(f"Ablation {group_name} removes every feature.")
        model = estimator_factory(retained)
        model.fit(X_train[retained], train_target)
        score = roc_auc_score(
            validation_target,
            model.predict_proba(X_validation[retained])[:, 1],
        )
        rows.append({
            "ablation": group_name, "dropped_features": ";".join(sorted(dropped)),
            "validation_auc": float(score), "features_retained": len(retained),
        })
    return pd.DataFrame(rows)


def shap_summary(
    estimator: Any, X: pd.DataFrame, output_dir: str | Path, model_name: str
) -> list[str]:
    """Write optional tree SHAP plots; SHAP describes the model, not causality."""
    import matplotlib.pyplot as plt
    import shap

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    explainer = shap.TreeExplainer(estimator)
    values = explainer.shap_values(X)
    if isinstance(values, list):
        values = values[-1]
    shap.summary_plot(values, X, show=False)
    summary_path = destination / f"shap_summary_{model_name}.png"
    plt.savefig(summary_path, bbox_inches="tight", dpi=160)
    plt.close()
    created = [str(summary_path)]
    for feature in ("PAY_1", "LIMIT_BAL", "AGE"):
        if feature in X:
            shap.dependence_plot(feature, values, X, show=False)
            path = destination / f"shap_dependence_{model_name}_{feature}.png"
            plt.savefig(path, bbox_inches="tight", dpi=160)
            plt.close()
            created.append(str(path))
    return created


def permutation_importance_table(
    estimator: Any,
    X: pd.DataFrame,
    y: Sequence[int],
    *,
    n_repeats: int = 10,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Return row-wise single-feature permutation importance on the supplied holdout.

    Correlated features can share predictive information, so individual importance
    is not additive and must be read beside grouped permutation results.
    """
    if not isinstance(X, pd.DataFrame) or X.empty or not X.columns.is_unique:
        raise ValueError("X must be a non-empty DataFrame with unique columns.")
    if n_repeats < 1:
        raise ValueError("n_repeats must be positive.")
    target = _binary_target(y, len(X))
    if isinstance(y, pd.Series) and not X.index.equals(y.index):
        raise ValueError("Permutation importance features and labels must align by index.")
    if X.isna().any().any():
        raise ValueError("Permutation importance requires complete features.")
    numeric = X.select_dtypes(include=np.number)
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("Permutation importance features must be finite.")

    baseline = float(roc_auc_score(target, estimator.predict_proba(X)[:, 1]))
    rng = np.random.default_rng(random_seed)
    rows = []
    for feature in X.columns:
        drops = []
        for _ in range(n_repeats):
            shuffled = X.copy(deep=True)
            order = rng.permutation(len(X))
            shuffled[feature] = X.iloc[order][feature].to_numpy()
            score = roc_auc_score(target, estimator.predict_proba(shuffled)[:, 1])
            drops.append(float(baseline - score))
        rows.append(
            {
                "feature": str(feature),
                "baseline_auc": baseline,
                "importance_mean": float(np.mean(drops)),
                "importance_std": float(np.std(drops, ddof=1)) if n_repeats > 1 else 0.0,
                "importance_min": float(np.min(drops)),
                "importance_max": float(np.max(drops)),
                "repeats": int(n_repeats),
                "random_seed": int(random_seed),
            }
        )
    return pd.DataFrame(rows).sort_values("importance_mean", ascending=False).reset_index(drop=True)


def partial_dependence_ice_table(
    estimator: Any,
    X: pd.DataFrame,
    features: Sequence[str],
    *,
    grid_size: int = 20,
    max_ice_rows: int = 200,
    random_seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Produce average partial-dependence and sampled ICE tables in batched inference."""
    if not isinstance(X, pd.DataFrame) or X.empty or not X.columns.is_unique:
        raise ValueError("X must be a non-empty DataFrame with unique columns.")
    if grid_size < 2 or max_ice_rows < 1:
        raise ValueError("grid_size must be at least 2 and max_ice_rows must be positive.")
    if X.isna().any().any():
        raise ValueError("Partial dependence requires complete features.")
    numeric = X.select_dtypes(include=np.number)
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("Partial-dependence features must be finite.")

    rng = np.random.default_rng(random_seed)
    ice_positions = np.sort(rng.choice(len(X), size=min(max_ice_rows, len(X)), replace=False))
    full_frames: list[pd.DataFrame] = []
    ice_frames: list[pd.DataFrame] = []
    scenario_meta: list[tuple[str, float, int]] = []
    for feature in features:
        if feature not in X:
            raise ValueError(f"Feature not found: {feature}")
        observed = pd.to_numeric(X[feature], errors="coerce").dropna()
        if observed.empty or not np.isfinite(observed.to_numpy(dtype=float)).all():
            raise ValueError(f"Feature {feature} has no finite numeric observations.")
        if feature == "PAY_1" or pd.api.types.is_integer_dtype(observed.dtype):
            grid = np.sort(observed.unique())
            if len(grid) > grid_size:
                grid = np.unique(np.quantile(observed, np.linspace(0, 1, grid_size)))
        else:
            grid = np.unique(np.quantile(observed, np.linspace(0, 1, grid_size)))
        for grid_position, value in enumerate(grid):
            full_frame = X.copy(deep=True)
            full_frame[feature] = value
            full_frames.append(full_frame)
            ice_frame = X.iloc[ice_positions].copy(deep=True)
            ice_frame[feature] = value
            ice_frames.append(ice_frame)
            scenario_meta.append((str(feature), float(value), int(grid_position)))

    combined = pd.concat([*full_frames, *ice_frames], ignore_index=True)
    all_probability = np.asarray(estimator.predict_proba(combined)[:, 1], dtype=float)
    full_rows = []
    ice_rows = []
    cursor = 0
    n_full = len(X)
    n_ice = len(ice_positions)
    for feature, value, grid_position in scenario_meta:
        probability = all_probability[cursor:cursor + n_full]
        cursor += n_full
        full_rows.append({
            "feature": feature,
            "feature_value": value,
            "mean_predicted_probability": float(np.mean(probability)),
            "prediction_p05": float(np.quantile(probability, 0.05)),
            "prediction_p95": float(np.quantile(probability, 0.95)),
            "validation_rows": int(len(X)),
            "grid_position": grid_position,
            "grid_support_min": float(pd.to_numeric(X[feature]).min()),
            "grid_support_max": float(pd.to_numeric(X[feature]).max()),
        })
    for feature, value, grid_position in scenario_meta:
        probability = all_probability[cursor:cursor + n_ice]
        cursor += n_ice
        for sample_position, score in zip(ice_positions, probability, strict=True):
            ice_rows.append({
                "feature": feature,
                "feature_value": value,
                "ice_sample_index": int(sample_position),
                "predicted_probability": float(score),
                "grid_position": grid_position,
            })
    if cursor != len(all_probability):
        raise RuntimeError("PDP/ICE batched prediction cursor mismatch.")
    return pd.DataFrame(full_rows), pd.DataFrame(ice_rows)


def repayment_delay_monotonicity(
    estimator: Any,
    X: pd.DataFrame,
    repayment_columns: Sequence[str] | None = None,
    *,
    tolerance: float = 1e-12,
) -> pd.DataFrame:
    """Test adjacent positive repayment delay codes using a single batched prediction."""
    columns = list(repayment_columns or [name for name in X.columns if name.startswith("PAY_")])
    scenario_frames: list[pd.DataFrame] = []
    scenario_labels: list[tuple[str, float]] = []
    observed_levels: dict[str, list[float]] = {}
    for column in columns:
        if column not in X:
            raise ValueError(f"Repayment feature not found: {column}")
        values = pd.to_numeric(X[column], errors="raise")
        if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
            raise ValueError(f"Repayment feature {column} must be complete and finite.")
        levels = np.sort(values.loc[values >= 1].unique())
        observed_levels[column] = [float(level) for level in levels]
        for level in levels:
            scenario = X.copy(deep=True)
            scenario[column] = level
            scenario_frames.append(scenario)
            scenario_labels.append((str(column), float(level)))
    if not scenario_frames:
        return pd.DataFrame(columns=[
            "feature", "lower_delay_code", "higher_delay_code", "mean_risk_lower",
            "mean_risk_higher", "risk_change", "directional_violation", "validation_rows",
            "tested_code_domain", "excluded_codes",
        ])
    combined = pd.concat(scenario_frames, ignore_index=True)
    probability = np.asarray(estimator.predict_proba(combined)[:, 1], dtype=float)
    mean_risk: dict[tuple[str, float], float] = {}
    cursor = 0
    for label in scenario_labels:
        mean_risk[label] = float(np.mean(probability[cursor:cursor + len(X)]))
        cursor += len(X)
    if cursor != len(probability):
        raise RuntimeError("Repayment-direction batched prediction cursor mismatch.")
    rows = []
    for column in columns:
        levels = observed_levels[column]
        for lower, upper in zip(levels[:-1], levels[1:], strict=True):
            lower_risk = mean_risk[(str(column), lower)]
            higher_risk = mean_risk[(str(column), upper)]
            delta = higher_risk - lower_risk
            rows.append({
                "feature": str(column),
                "lower_delay_code": int(lower),
                "higher_delay_code": int(upper),
                "mean_risk_lower": lower_risk,
                "mean_risk_higher": higher_risk,
                "risk_change": float(delta),
                "directional_violation": bool(delta < -tolerance),
                "validation_rows": int(len(X)),
                "tested_code_domain": "documented positive delay codes only",
                "excluded_codes": "-2;0 (semantics undocumented by UCI additional information)",
            })
    return pd.DataFrame(rows)


def shap_attribution_tables(
    estimator: Any,
    X: pd.DataFrame | np.ndarray,
    *,
    feature_names: Sequence[str],
    model_name: str,
    output_dir: str | Path,
    max_rows: int = 500,
    random_seed: int = 42,
    dependence_features: Sequence[str] = ("PAY_1", "LIMIT_BAL", "AGE"),
) -> dict[str, Any]:
    """Create model-output SHAP summary/dependence tables and simple figures.

    SHAP values are model attributions, not causal effects. The caller supplies
    the already-transformed model matrix and its corresponding feature names.
    """
    import matplotlib.pyplot as plt
    import shap

    matrix = np.asarray(X, dtype=float)
    names = [str(name) for name in feature_names]
    if matrix.ndim != 2 or matrix.shape[1] != len(names) or not len(matrix):
        raise ValueError("SHAP matrix and feature_names must be aligned 2D inputs.")
    if not np.isfinite(matrix).all():
        raise ValueError("SHAP matrix must be finite.")
    rng = np.random.default_rng(random_seed)
    positions = np.sort(rng.choice(len(matrix), size=min(max_rows, len(matrix)), replace=False))
    sample = matrix[positions]
    explainer = shap.TreeExplainer(estimator)
    values = explainer.shap_values(sample, check_additivity=False)
    if isinstance(values, list):
        values = values[-1]
    values = np.asarray(values, dtype=float)
    if values.ndim == 3:
        values = values[:, :, -1]
    if values.shape != sample.shape or not np.isfinite(values).all():
        raise ValueError(
            f"Unsupported SHAP value shape {values.shape}; expected {sample.shape}."
        )

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(
        {
            "feature": names,
            "mean_abs_shap_value": np.mean(np.abs(values), axis=0),
            "mean_shap_value": np.mean(values, axis=0),
            "median_abs_shap_value": np.median(np.abs(values), axis=0),
            "sample_rows": int(len(sample)),
            "model_output_space": str(getattr(explainer, "model_output", "raw")),
        }
    ).sort_values("mean_abs_shap_value", ascending=False).reset_index(drop=True)

    name_to_position = {name: position for position, name in enumerate(names)}
    dependence_rows = []
    for feature in dependence_features:
        if feature not in name_to_position:
            continue
        position = name_to_position[feature]
        for row_position, original_position in enumerate(positions):
            dependence_rows.append(
                {
                    "feature": feature,
                    "sample_index": int(original_position),
                    "feature_value": float(sample[row_position, position]),
                    "shap_value": float(values[row_position, position]),
                }
            )
    dependence = pd.DataFrame(dependence_rows)

    summary_path = destination / f"shap_summary_{model_name}.png"
    plot_data = summary.sort_values("mean_abs_shap_value", ascending=True)
    fig, axis = plt.subplots(figsize=(9, max(5, 0.28 * len(plot_data))))
    axis.barh(plot_data["feature"], plot_data["mean_abs_shap_value"])
    axis.set_xlabel("Mean absolute SHAP value (model output units)")
    axis.set_title(f"{model_name}: SHAP summary")
    fig.tight_layout()
    fig.savefig(summary_path, dpi=160)
    plt.close(fig)

    dependence_paths = []
    for feature in dependence_features:
        subset = dependence.loc[dependence["feature"] == feature]
        if subset.empty:
            continue
        path = destination / f"shap_dependence_{model_name}_{feature}.png"
        fig, axis = plt.subplots(figsize=(7, 5))
        axis.scatter(subset["feature_value"], subset["shap_value"], alpha=0.35, s=12)
        axis.set_xlabel(feature)
        axis.set_ylabel("SHAP value (model output units)")
        axis.set_title(f"{model_name}: SHAP dependence for {feature}")
        fig.tight_layout()
        fig.savefig(path, dpi=160)
        plt.close(fig)
        dependence_paths.append(str(path))

    return {
        "summary": summary,
        "dependence": dependence,
        "summary_plot": str(summary_path),
        "dependence_plots": dependence_paths,
        "sample_rows": int(len(sample)),
        "feature_names": names,
        "model_output_space": str(getattr(explainer, "model_output", "raw")),
    }

