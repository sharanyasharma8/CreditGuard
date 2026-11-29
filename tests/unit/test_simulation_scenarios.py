"""Reproducibility and expected outcomes of the monitoring simulations."""

from datetime import datetime, timezone

import pandas as pd
import pytest

from monitoring.distribution import jensen_shannon_divergence
from monitoring.psi import population_stability_index
from scripts.simulate_drift import (
    FEATURE_COLUMNS,
    SCENARIOS,
    create_scenario,
    generate_synthetic_reference,
    load_reference,
)


@pytest.fixture(scope="module")
def reference() -> pd.DataFrame:
    return generate_synthetic_reference(rows=3000, seed=42)


def test_all_seven_scenarios_are_defined() -> None:
    assert set(SCENARIOS) == {
        "stable",
        "mild_shift",
        "strong_shift",
        "prior_shift",
        "pipeline_break",
        "delayed_labels",
        "categorical_shift",
    }


def test_stable_scenario_is_identical_and_reproducible(reference: pd.DataFrame) -> None:
    current = create_scenario(reference, "stable")
    pd.testing.assert_frame_equal(
        current.loc[:, list(FEATURE_COLUMNS)],
        reference.loc[:, list(FEATURE_COLUMNS)],
    )
    assert population_stability_index(
        reference["LIMIT_BAL"], current["LIMIT_BAL"]
    ) == pytest.approx(0.0)


def test_mild_shift_has_amber_sized_limit_bal_psi(reference: pd.DataFrame) -> None:
    current = create_scenario(reference, "mild_shift", seed=43)
    value = population_stability_index(reference["LIMIT_BAL"], current["LIMIT_BAL"])
    assert current["LIMIT_BAL"].mean() > reference["LIMIT_BAL"].mean()
    assert 0.10 <= value < 0.25


def test_strong_shift_moves_repayment_and_score_distributions(reference: pd.DataFrame) -> None:
    current = create_scenario(reference, "strong_shift", seed=44)
    assert (current["PAY_1"] >= 1).all()
    assert population_stability_index(reference["PAY_1"], current["PAY_1"]) >= 0.25
    assert population_stability_index(
        reference["predicted_probability"],
        current["predicted_probability"],
    ) >= 0.25


def test_categorical_shift_changes_ordinal_composition(reference: pd.DataFrame) -> None:
    current = create_scenario(reference, "categorical_shift", seed=48)
    divergence, _, _ = jensen_shannon_divergence(
        reference["EDUCATION"], current["EDUCATION"]
    )
    assert divergence > 0.05
    assert "y_true" not in current
    assert "label_available_at" not in current


def test_prior_shift_has_thirty_percent_defaults_after_labels(reference: pd.DataFrame) -> None:
    current = create_scenario(reference, "prior_shift", seed=45)
    assert float(current["y_true"].mean()) == pytest.approx(0.30, abs=1 / len(current))
    available = pd.to_datetime(current["label_available_at"], utc=True)
    assert (available < datetime.now(timezone.utc)).all()


def test_pipeline_break_exposes_scale_and_constant_column(reference: pd.DataFrame) -> None:
    current = create_scenario(reference, "pipeline_break", seed=46)
    assert current["AGE"].nunique() == 1
    assert (current["LIMIT_BAL"] > reference["LIMIT_BAL"].max() * 10).all()
    assert population_stability_index(reference["LIMIT_BAL"], current["LIMIT_BAL"]) >= 0.25


def test_delayed_labels_are_not_yet_available(reference: pd.DataFrame) -> None:
    current = create_scenario(reference, "delayed_labels", seed=47)
    available = pd.to_datetime(current["label_available_at"], utc=True)
    assert (available > datetime.now(timezone.utc) + pd.Timedelta(days=29)).all()
    assert current["y_true"].notna().all()


def test_scenario_generation_does_not_mutate_reference(reference: pd.DataFrame) -> None:
    before = reference.copy(deep=True)
    for scenario in SCENARIOS:
        create_scenario(reference, scenario)
    pd.testing.assert_frame_equal(reference, before)



def test_reference_loader_does_not_invent_label_availability(tmp_path) -> None:
    source = generate_synthetic_reference(rows=100, seed=42).drop(
        columns=["label_available_at"]
    )
    batch_path = tmp_path / "scored_reference.csv"
    source.to_csv(batch_path, index=False)

    loaded = load_reference(batch_path)

    assert loaded["y_true"].notna().all()
    assert "label_available_at" not in loaded.columns
