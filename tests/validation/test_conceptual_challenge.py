"""Tests for the integrated conceptual-soundness challenger workstream."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from scripts.run_conceptual_challenge import (
    DATASET_SHA,
    FEATURES,
    RAW_DATASET_SHA,
    attach_ablation_auc_impact,
    high_vif_summary,
    load_models,
    load_sidecars,
    sensitive_feature_association_screen,
    write_json,
)
from serving.schemas import PredictionRequest
from validation.challenge import fit_statsmodels_logistic_challenger
from validation.explainability import (
    grouped_permutation_importance,
    partial_dependence_ice_table,
    permutation_importance_table,
    repayment_delay_monotonicity,
    shap_attribution_tables,
)
from validation.sensitivity import (
    bounded_numeric_input_sensitivity,
    missingness_policy_scenarios,
    prior_shift_probability_scenarios,
)


class _ProbabilityProbe:
    """Small deterministic model with an inspectable predict_proba input contract."""

    def __init__(self) -> None:
        self.seen: list[pd.DataFrame] = []

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        self.seen.append(frame.copy(deep=True))
        linear = (
            -0.5
            + 0.55 * frame["PAY_1"].to_numpy(dtype=float)
            + 0.15 * frame["PAY_2"].to_numpy(dtype=float)
            - 0.000001 * frame["LIMIT_BAL"].to_numpy(dtype=float)
        )
        probability = 1.0 / (1.0 + np.exp(-linear))
        return np.column_stack([1.0 - probability, probability])


def _synthetic_features(rows: int = 360, seed: int = 42) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "LIMIT_BAL": rng.normal(180_000, 50_000, rows).clip(20_000, 600_000),
            "EDUCATION": rng.choice([1, 2, 3, 4], rows, p=[0.2, 0.45, 0.25, 0.1]),
            "AGE": rng.integers(21, 70, rows),
            **{f"PAY_{i}": rng.choice([-2, -1, 0, 1, 2, 3, 4], rows) for i in range(1, 7)},
            **{f"BILL_AMT{i}": rng.normal(50_000, 30_000, rows) for i in range(1, 3)},
            **{f"PAY_AMT{i}": rng.gamma(2.0, 10_000.0, rows) for i in range(1, 3)},
        }
    )
    logit = (
        -2.0
        + 0.48 * frame["PAY_1"].clip(lower=0)
        + 0.15 * frame["PAY_2"].clip(lower=0)
        - 0.000004 * frame["LIMIT_BAL"]
        + 0.18 * (frame["EDUCATION"] == 3).astype(float)
    )
    probability = 1.0 / (1.0 + np.exp(-logit))
    return frame, rng.binomial(1, probability)


def test_permutation_importance_runs_exactly_ten_reproducible_repeats() -> None:
    X, y = _synthetic_features()
    model = LogisticRegression(max_iter=1000, random_state=12).fit(X, y)
    groups = {"repayment": [f"PAY_{i}" for i in range(1, 7)], "credit": ["LIMIT_BAL", "AGE"]}
    individual_a = permutation_importance_table(model, X, y, n_repeats=10, random_seed=9)
    individual_b = permutation_importance_table(model, X, y, n_repeats=10, random_seed=9)
    grouped_a = grouped_permutation_importance(model, X, y, groups, n_repeats=10, random_seed=9)
    grouped_b = grouped_permutation_importance(model, X, y, groups, n_repeats=10, random_seed=9)
    pd.testing.assert_frame_equal(individual_a, individual_b)
    pd.testing.assert_frame_equal(grouped_a, grouped_b)
    assert individual_a["repeats"].eq(10).all()
    assert grouped_a["repeats"].eq(10).all()
    assert set(grouped_a["feature_group"]) == set(groups)


def test_partial_dependence_and_ice_is_bounded_and_reproducible() -> None:
    X, y = _synthetic_features(160, seed=8)
    model = LogisticRegression(max_iter=1000, random_state=7).fit(X, y)
    first = partial_dependence_ice_table(
        model, X, ["PAY_1", "LIMIT_BAL", "AGE"], grid_size=8, max_ice_rows=30, random_seed=11
    )
    second = partial_dependence_ice_table(
        model, X, ["PAY_1", "LIMIT_BAL", "AGE"], grid_size=8, max_ice_rows=30, random_seed=11
    )
    pd.testing.assert_frame_equal(first[0], second[0])
    pd.testing.assert_frame_equal(first[1], second[1])
    assert set(first[0]["feature"]) == {"PAY_1", "LIMIT_BAL", "AGE"}
    assert first[1]["ice_sample_index"].nunique() == 30
    assert first[0]["validation_rows"].eq(160).all()


def test_repayment_direction_only_interrogates_ordinal_PAY_columns_not_PAY_AMT() -> None:
    X, _ = _synthetic_features(120, seed=21)
    X["PAY_AMT1"] = 100_000.0
    result = repayment_delay_monotonicity(_ProbabilityProbe(), X)
    assert set(result["feature"]) == {f"PAY_{i}" for i in range(1, 7)}
    assert not any(name.startswith("PAY_AMT") for name in result["feature"])
    assert result["tested_code_domain"].eq("documented positive delay codes only").all()
    assert result["excluded_codes"].eq(
        "-2;0 (semantics undocumented by UCI additional information)"
    ).all()


def test_prior_shift_targets_are_explicit_and_rank_auc_is_preserved() -> None:
    X, y = _synthetic_features(260, seed=5)
    model = LogisticRegression(max_iter=1000).fit(X, y)
    p = model.predict_proba(X)[:, 1]
    result = prior_shift_probability_scenarios(y, p, (0.15, 0.22, 0.30))
    assert result["assumed_target_prevalence"].tolist() == [0.15, 0.22, 0.30]
    assert result["monotone_rank_order_preserved"].all()
    np.testing.assert_allclose(
        result["rank_auc_after_monotone_prior_adjustment"],
        result["reference_validation_auc"],
        atol=1e-12,
    )
    assert not result["target_population_outcomes_observed"].any()


def test_missingness_uses_serving_schema_and_never_predicts_or_imputes() -> None:
    rng = np.random.default_rng(71)
    rows = 120
    X = pd.DataFrame(
        {
            "LIMIT_BAL": rng.integers(20_000, 500_000, rows).astype(float),
            "EDUCATION": rng.integers(1, 5, rows),
            "AGE": rng.integers(21, 70, rows),
            **{f"PAY_{i}": rng.integers(-2, 10, rows) for i in range(1, 7)},
            **{f"BILL_AMT{i}": rng.normal(40_000, 20_000, rows) for i in range(1, 7)},
            **{f"PAY_AMT{i}": rng.normal(12_000, 8_000, rows) for i in range(1, 7)},
        }
    )
    result = missingness_policy_scenarios(
        X, PredictionRequest, missing_rates=(0.05, 0.10), sample_rows=100, random_seed=17
    )
    assert result["rows_accepted_with_missing_features"].eq(0).all()
    assert result["rows_rejected_by_serving_schema"].eq(
        result["rows_with_at_least_one_missing_feature"]
    ).all()
    assert result["predictions_produced"].eq(0).all()
    assert not result["imputation_applied"].any()


def test_continuous_input_perturbation_does_not_change_ordinal_or_category_codes() -> None:
    X, y = _synthetic_features(100, seed=12)
    original = X.copy(deep=True)
    estimator = _ProbabilityProbe()
    result = bounded_numeric_input_sensitivity(
        estimator,
        X,
        y,
        continuous_columns=["LIMIT_BAL", "BILL_AMT1", "BILL_AMT2", "PAY_AMT1", "PAY_AMT2"],
        integer_columns=["AGE"],
        integer_bounds={"AGE": (18, 100)},
        noise_levels=(0.05, 0.10),
        n_repeats=2,
        random_seed=4,
    )
    assert result["noise_bound"].tolist() == [0.05, 0.10]
    assert result["integer_columns_perturbed"].eq("AGE").all()
    assert not result["ordinal_and_categorical_codes_perturbed"].any()
    pd.testing.assert_frame_equal(X, original)
    for scored in estimator.seen[1:]:
        pd.testing.assert_series_equal(scored["EDUCATION"], original["EDUCATION"], check_names=True)
        for column in [f"PAY_{i}" for i in range(1, 7)]:
            pd.testing.assert_series_equal(scored[column], original[column], check_names=True)
        assert scored["AGE"].between(18, 100).all()


def test_statsmodels_challenger_preprocessing_is_train_only() -> None:
    rng = np.random.default_rng(2026)
    rows = 900
    X = pd.DataFrame(
        {
            "LIMIT_BAL": rng.normal(180_000, 60_000, rows),
            "EDUCATION": rng.choice([1, 2, 3, 4], rows),
            "AGE": rng.integers(21, 70, rows),
            "PAY_1": rng.choice([-2, -1, 0, 1, 2, 3], rows),
            "BILL_AMT1": rng.normal(50_000, 20_000, rows),
        }
    )
    logit = (
        -1.8 + 0.5 * X.PAY_1.clip(lower=0)
        - 0.000003 * X.LIMIT_BAL
        + 0.15 * (X.EDUCATION == 3).astype(float)
    )
    p = 1.0 / (1.0 + np.exp(-logit))
    y = rng.binomial(1, p)
    X_train, X_val = X.iloc[:700].copy(), X.iloc[700:].copy()
    y_train, y_val = y[:700], y[700:]
    first = fit_statsmodels_logistic_challenger(X_train, y_train, X_val, y_val)
    second = fit_statsmodels_logistic_challenger(X_train, y_train, X_val, 1 - y_val)
    np.testing.assert_allclose(first["model"].params, second["model"].params, rtol=0, atol=0)
    np.testing.assert_allclose(
        first["validation_probability"],
        second["validation_probability"],
        rtol=0,
        atol=0,
    )
    assert first["metrics"]["development_code_imported"] is False
    assert first["metrics"]["validation_used_for_fit"] is False
    assert first["metrics"]["test_data_used"] is False


def test_independent_challenger_contains_no_development_imports() -> None:
    source_root = Path(__file__).resolve().parents[2]
    target = source_root / "src" / "validation" / "challenge.py"
    tree = ast.parse(target.read_text(encoding="utf-8"))
    imported = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.append(node.module or "")
    assert not any(name == "development" or name.startswith("development.") for name in imported)



def test_repayment_direction_detects_counter_directional_model_response() -> None:
    class InverseProbe:
        def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
            risk = 1.0 / (1.0 + np.exp(frame["PAY_1"].to_numpy(dtype=float)))
            return np.column_stack([1.0 - risk, risk])

    X = pd.DataFrame({"PAY_1": [1, 2, 3, 4], "PAY_AMT1": [100, 200, 300, 400]})
    result = repayment_delay_monotonicity(InverseProbe(), X)
    assert len(result) == 3
    assert result["directional_violation"].all()
    assert (result["risk_change"] < 0).all()


def test_grouped_permutation_rejects_empty_and_unknown_groups() -> None:
    X, y = _synthetic_features(160, seed=15)
    model = LogisticRegression(max_iter=1000).fit(X, y)
    with pytest.raises(ValueError, match="Invalid feature group"):
        grouped_permutation_importance(model, X, y, {"empty": []}, n_repeats=2)
    with pytest.raises(ValueError, match="missing"):
        grouped_permutation_importance(model, X, y, {"unknown": ["DOES_NOT_EXIST"]}, n_repeats=2)


def test_shap_linear_explainer_creates_svg_assets(monkeypatch, tmp_path) -> None:
    import sys
    import types

    class FakeExplainer:
        model_output = "raw"

        def __init__(self, estimator, background):
            self.background = np.asarray(background)

        def shap_values(self, sample):
            return np.asarray(sample, dtype=float) * 0.1

    monkeypatch.setitem(sys.modules, "shap", types.SimpleNamespace(
        LinearExplainer=FakeExplainer,
        TreeExplainer=FakeExplainer,
    ))
    matrix = np.arange(30, dtype=float).reshape(10, 3)
    result = shap_attribution_tables(
        object(), matrix,
        feature_names=["PAY_1", "LIMIT_BAL", "AGE"],
        model_name="linear_test",
        output_dir=tmp_path,
        max_rows=8,
        explainer_kind="linear",
    )
    assert result["explainer_type"] == "linear"
    assert result["model_output_space"] == "raw_log_odds"
    assert Path(result["summary_plot"]).suffix == ".svg"
    assert Path(result["summary_plot"]).read_text(encoding="utf-8").lstrip().startswith("<?xml")
    assert all(Path(path).suffix == ".svg" for path in result["dependence_plots"])


def _write_sidecar_fixture(directory: Path, *, unexpected: bool = False) -> Path:
    import hashlib
    import json

    directory.mkdir(parents=True)
    rng = np.random.default_rng(121)
    sizes = {"train": 40, "validation": 24}
    file_records = {}
    for split, count in sizes.items():
        frame = pd.DataFrame({
            "row_key": [f"{split}-{i}" for i in range(count)],
            "LIMIT_BAL": rng.integers(20_000, 300_000, count),
            "EDUCATION": rng.integers(1, 5, count),
            "AGE": rng.integers(21, 70, count),
            **{f"PAY_{i}": rng.integers(-2, 6, count) for i in range(1, 7)},
            **{f"BILL_AMT{i}": rng.normal(30_000, 5_000, count) for i in range(1, 7)},
            **{f"PAY_AMT{i}": rng.normal(10_000, 2_000, count) for i in range(1, 7)},
        })
        labels = pd.DataFrame({
            "row_key": frame["row_key"],
            "target": np.tile([0, 1], count // 2),
        })
        sensitive = pd.DataFrame({
            "row_key": frame["row_key"],
            "SEX": rng.integers(1, 3, count),
            "MARRIAGE": rng.integers(1, 4, count),
        })
        groups = pd.DataFrame({
            "row_key": frame["row_key"],
            "duplicate_group_id": [f"{split}-group-{i}" for i in range(count)],
        })
        tables = {
            f"{split}_features.csv": frame,
            f"{split}_labels.csv": labels,
            f"{split}_sensitive_attributes.csv": sensitive,
            f"{split}_duplicate_groups.csv": groups,
        }
        for filename, table in tables.items():
            file_path = directory / filename
            table.to_csv(file_path, index=False)
            file_records[filename] = {
                "sha256": hashlib.sha256(file_path.read_bytes()).hexdigest(),
                "row_count": count,
            }
    schema = list(FEATURES)
    manifest = {
        "source_dataset_sha256": DATASET_SHA,
        "feature_schema": {"columns_in_order": schema},
        "partitions": {
            split: {
                "row_count": count,
                "unique_row_key_count": count,
                "feature_columns": schema,
            }
            for split, count in sizes.items()
        },
        "security_boundary": {
            "exported_splits": ["train", "validation"],
            "test_data_exported": False,
            "test_rows_written": False,
            "test_features_written": False,
            "test_labels_written": False,
            "test_sensitive_attributes_written": False,
            "test_duplicate_group_ids_written": False,
        },
        "files": file_records,
    }
    (directory / "validation_sidecar_manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    (directory / "dq01_large_training_groups.csv").write_text(
        "group_id,count\n", encoding="utf-8"
    )
    (directory / "dq01_training_group_summary.json").write_text(
        "{}", encoding="utf-8"
    )
    if unexpected:
        (directory / "unapproved_test_labels.csv").write_text(
            "target\n1\n", encoding="utf-8"
        )
    return directory


def test_sidecar_loader_checks_train_validation_and_named_audit_extras(tmp_path) -> None:
    sidecar_dir = _write_sidecar_fixture(tmp_path / "sidecars")
    X_train, y_train, X_val, y_val, provenance = load_sidecars(sidecar_dir)
    assert len(X_train) == 40 and len(X_val) == 24
    assert set(np.unique(y_train)) == {0, 1}
    assert set(np.unique(y_val)) == {0, 1}
    assert set(provenance["_train_sensitive"].columns) == {"SEX", "MARRIAGE"}
    assert set(provenance["_validation_sensitive"].columns) == {"SEX", "MARRIAGE"}


def test_sidecar_loader_rejects_unapproved_files_and_tampering(tmp_path) -> None:
    sidecar_dir = _write_sidecar_fixture(tmp_path / "sidecars", unexpected=True)
    with pytest.raises(RuntimeError, match="Unexpected sidecar directory"):
        load_sidecars(sidecar_dir)
    (sidecar_dir / "unapproved_test_labels.csv").unlink()
    with (sidecar_dir / "validation_features.csv").open("a", encoding="utf-8") as stream:
        stream.write("\n")
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        load_sidecars(sidecar_dir)


def test_nested_model_loader_does_not_open_prediction_archive_members(tmp_path) -> None:
    import hashlib
    import json

    import joblib
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline

    root = tmp_path / "training"
    model_dir = root / "models"
    report_dir = root / "reports"
    raw_dir = root / "data" / "raw"
    model_dir.mkdir(parents=True)
    report_dir.mkdir()
    raw_dir.mkdir(parents=True)
    X, y = _synthetic_features(180, seed=77)
    model_records = []
    for name in ("logistic_regression", "random_forest", "xgboost"):
        estimator = LogisticRegression(max_iter=1000).fit(X, y)
        fitted = Pipeline([
            ("preprocessor", ColumnTransformer([
                ("inputs", "passthrough", list(X.columns)),
            ])),
            ("model", estimator),
        ]).fit(X, y)
        model_path = model_dir / f"{name}.joblib"
        joblib.dump(fitted, model_path)
        artifact_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
        (model_dir / f"{name}.manifest.json").write_text(json.dumps({
            "artifact_sha256": artifact_hash,
            "feature_names_and_order": FEATURES,
        }), encoding="utf-8")
        model_records.append({
            "model_name": name,
            "artifact_sha256": artifact_hash,
        })
    (report_dir / "training_run_provenance.json").write_text(json.dumps({
        "dataset": {
            "raw_file_sha256": RAW_DATASET_SHA,
            "source_dataframe_sha256": DATASET_SHA,
        },
        "models": model_records,
    }), encoding="utf-8")
    (raw_dir / "dataset_manifest.json").write_text(
        json.dumps({"dataset_sha256": RAW_DATASET_SHA}), encoding="utf-8"
    )
    # The loader must leave this malformed, unneeded prediction artifact unread.
    (root / "validation_predictions.parquet").write_bytes(b"must not be opened")
    models, metadata = load_models(root)
    assert set(models) == {"logistic_regression", "random_forest", "xgboost"}
    assert metadata["training"]["dataset"]["source_dataframe_sha256"] == DATASET_SHA


def test_model_loader_rejects_mismatched_source_dataframe_hash(tmp_path) -> None:
    import json

    root = tmp_path / "training"
    model_dir = root / "models"
    report_dir = root / "reports"
    raw_dir = root / "data" / "raw"
    model_dir.mkdir(parents=True)
    report_dir.mkdir()
    raw_dir.mkdir(parents=True)
    for name in ("logistic_regression", "random_forest", "xgboost"):
        (model_dir / f"{name}.joblib").write_bytes(b"unread")
        (model_dir / f"{name}.manifest.json").write_text("{}", encoding="utf-8")
    (report_dir / "training_run_provenance.json").write_text(json.dumps({
        "dataset": {
            "raw_file_sha256": RAW_DATASET_SHA,
            "source_dataframe_sha256": "incorrect",
        },
        "models": [],
    }), encoding="utf-8")
    (raw_dir / "dataset_manifest.json").write_text(
        json.dumps({"dataset_sha256": RAW_DATASET_SHA}), encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="checksum"):
        load_models(root)


def test_archive_verification_does_not_crc_scan_unrelated_members(monkeypatch, tmp_path) -> None:
    import hashlib
    import zipfile

    import scripts.run_conceptual_challenge as runner

    archive_path = tmp_path / "artifact.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("models/approved.joblib", b"approved")
        archive.writestr("predictions/opaque.parquet", b"not read by the challenge")
    monkeypatch.setattr(
        zipfile.ZipFile,
        "testzip",
        lambda self: (_ for _ in ()).throw(AssertionError("CRC scan should not run")),
    )
    expected = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    assert runner.verify_archive(archive_path, expected, "test") == expected



def test_ablation_auc_impact_is_signed_against_frozen_full_model_auc() -> None:
    ablation = pd.DataFrame({
        "model": ["candidate", "candidate"],
        "ablation": ["repayment_status", "statement_amounts"],
        "validation_auc": [0.70, 0.80],
    })
    baseline = pd.DataFrame({"model": ["candidate"], "roc_auc": [0.82]})
    result = attach_ablation_auc_impact(ablation, baseline)
    np.testing.assert_allclose(result["baseline_validation_auc"], [0.82, 0.82])
    np.testing.assert_allclose(result["auc_drop_vs_full_model"], [0.12, 0.02])
    np.testing.assert_allclose(result["auc_change_vs_full_model"], [-0.12, -0.02])
    assert result["interpretation"].str.contains("not a causal effect").all()


def test_ablation_auc_impact_rejects_duplicate_or_missing_baseline() -> None:
    ablation = pd.DataFrame({
        "model": ["candidate"], "ablation": ["repayment_status"], "validation_auc": [0.70],
    })
    with pytest.raises(ValueError, match="exactly one row"):
        attach_ablation_auc_impact(
            ablation,
            pd.DataFrame({"model": ["candidate", "candidate"], "roc_auc": [0.82, 0.81]}),
        )
    with pytest.raises(ValueError, match="without a frozen baseline"):
        attach_ablation_auc_impact(
            ablation, pd.DataFrame({"model": ["other"], "roc_auc": [0.82]}),
        )


def test_sensitive_feature_association_is_train_only_aligned_and_descriptive() -> None:
    X, _ = _synthetic_features(200, seed=33)
    sensitive = pd.DataFrame({
        "SEX": np.where(np.arange(len(X)) % 2, 1, 2),
        "MARRIAGE": np.where(np.arange(len(X)) % 3, 1, 2),
    }, index=X.index)
    original_X = X.copy(deep=True)
    original_sensitive = sensitive.copy(deep=True)
    result = sensitive_feature_association_screen(X, sensitive)
    assert len(result) == len(X.columns) * 2
    assert set(result["sensitive_attribute"]) == {"SEX", "MARRIAGE"}
    assert result["association_strength"].between(0, 1).all()
    assert result["partition"].eq("train").all()
    assert result["interpretation"].str.contains("not proof").all()
    pd.testing.assert_frame_equal(X, original_X)
    pd.testing.assert_frame_equal(sensitive, original_sensitive)


def test_high_vif_summary_uses_maximum_not_first_row() -> None:
    vif = pd.DataFrame({
        "feature": ["BILL_AMT1", "BILL_AMT2", "BILL_AMT3"],
        "vif": [13.50, 26.43, 22.24],
    })
    result = high_vif_summary(vif)
    assert result == {"high_vif_terms": 3, "maximum_vif": 26.43}


def test_write_json_serializes_nonfinite_diagnostics_as_null(tmp_path: Path) -> None:
    payload = {
        "finite_numpy": np.float64(0.75),
        "nan_value": np.nan,
        "positive_infinity": np.inf,
        "negative_infinity": -np.inf,
        "nested": [pd.NA, {"also_nan": np.float32(np.nan)}],
    }
    target = tmp_path / "strict-summary.json"
    write_json(target, payload)
    actual = json.loads(target.read_text(encoding="utf-8"))
    assert actual == {
        "finite_numpy": 0.75,
        "nan_value": None,
        "positive_infinity": None,
        "negative_infinity": None,
        "nested": [None, {"also_nan": None}],
    }


def test_sensitive_feature_association_rejects_misaligned_or_incomplete_inputs() -> None:
    X, _ = _synthetic_features(80, seed=44)
    sensitive = pd.DataFrame({
        "SEX": [1, 2] * 40,
        "MARRIAGE": [1, 2, 3, 1] * 20,
    }, index=np.arange(1, 81))
    with pytest.raises(ValueError, match="align by index"):
        sensitive_feature_association_screen(X, sensitive)
    sensitive.index = X.index
    sensitive.loc[X.index[0], "SEX"] = np.nan
    with pytest.raises(ValueError, match="complete"):
        sensitive_feature_association_screen(X, sensitive)


def test_reference_repayment_ablation_auc_drops_match_verified_run() -> None:
    baseline = pd.DataFrame(
        {
            "model": ["logistic_regression", "random_forest", "xgboost"],
            "roc_auc": [0.7161714484481794, 0.7835756113742287, 0.7884165493347841],
        }
    )
    ablation = pd.DataFrame(
        {
            "model": ["logistic_regression", "random_forest", "xgboost"],
            "ablation": ["repayment_status"] * 3,
            "validation_auc": [
                0.6536295101281697,
                0.7402413228295563,
                0.7363117596944141,
            ],
        }
    )
    result = attach_ablation_auc_impact(ablation, baseline).set_index("model")
    actual = result.loc[
        ["logistic_regression", "random_forest", "xgboost"],
        "auc_drop_vs_full_model",
    ]
    np.testing.assert_allclose(
        actual,
        [0.06254193832000965, 0.04333428854467236, 0.05210478964037002],
        rtol=0,
        atol=1e-12,
    )
    assert result["interpretation"].str.contains("not a causal effect").all()


def test_reference_vif_summary_counts_bill_terms_and_uses_true_maximum() -> None:
    vif = pd.DataFrame(
        {
            "feature": [
                "LIMIT_BAL", "AGE", "PAY_1", "PAY_2", "PAY_3", "PAY_4",
                "PAY_5", "PAY_6", "BILL_AMT1", "BILL_AMT2", "BILL_AMT3",
                "BILL_AMT4", "BILL_AMT5", "BILL_AMT6", "PAY_AMT1",
                "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
                "EDUCATION_2", "EDUCATION_3", "EDUCATION_4",
            ],
            "vif": [
                1.55732160139, 1.10097953698, 1.93706811484, 3.16470910442,
                3.67671826894, 4.41291036853, 4.77943328478, 3.22871735568,
                13.5003790652, 26.4318558621, 22.2376982096, 20.4296323658,
                24.3991789612, 14.7548739763, 1.68488481852, 2.60227799993,
                1.80480407064, 1.76032102393, 1.73587838311, 1.18813075335,
                1.34160172405, 1.39501099288, 1.0411297345,
            ],
        }
    )
    result = high_vif_summary(vif)
    assert result is not None
    assert result["high_vif_terms"] == 6
    assert result["maximum_vif"] == pytest.approx(26.4318558621)
