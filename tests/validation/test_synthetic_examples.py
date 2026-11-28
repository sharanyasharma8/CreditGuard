"""Tests for the deterministic, synthetic-only example runner."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from scripts.run_validation_examples import SYNTHETIC_LABEL, run_synthetic_examples


def test_synthetic_example_runner_labels_all_outputs_and_is_reproducible(
    tmp_path: Path,
) -> None:
    output = tmp_path / "synthetic"
    manifest = run_synthetic_examples(
        output,
        random_seed=73,
        n_observations=300,
        n_resamples=40,
    )
    assert manifest["evidence_source"] == SYNTHETIC_LABEL
    assert manifest["not_a_real_model_validation"] is True
    assert manifest["optional_modules"]["calibration"].startswith(
        ("executed", "not_run:")
    )
    assert manifest["optional_modules"]["fairness"].startswith(
        ("executed", "not_run:")
    )

    outputs = list(manifest["outputs"])
    for filename in outputs:
        frame = pd.read_csv(output / filename)
        assert "evidence_source" in frame.columns or "source" in frame.columns
        if "evidence_source" in frame:
            assert frame["evidence_source"].eq(SYNTHETIC_LABEL).all()
        elif "source" in frame:
            assert frame["source"].eq(SYNTHETIC_LABEL).all()

    persisted_manifest = json.loads(
        (output / "synthetic_run_manifest.json").read_text(encoding="utf-8")
    )
    assert persisted_manifest == manifest
    intervals = pd.read_csv(output / "synthetic_bootstrap_intervals.csv")
    assert intervals["resamples"].eq(40).all()



def test_synthetic_example_runner_runs_core_checks_without_optional_extras(
    tmp_path: Path,
) -> None:
    output = tmp_path / "core_only"
    manifest = run_synthetic_examples(
        output,
        random_seed=101,
        n_observations=200,
        n_resamples=25,
    )
    assert manifest["evidence_source"] == SYNTHETIC_LABEL
    assert {
        "synthetic_performance.csv",
        "synthetic_bootstrap_intervals.csv",
        "synthetic_gains_lift.csv",
        "synthetic_psi.csv",
    }.issubset(set(manifest["outputs"]))
    metrics = pd.read_csv(output / "synthetic_performance.csv")
    assert metrics.loc[0, "evidence_source"] == SYNTHETIC_LABEL
    assert metrics.loc[0, "n"] == 200
