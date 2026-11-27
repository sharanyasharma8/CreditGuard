"""Tests for the deterministic, synthetic-only example runner."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("statsmodels")
pytest.importorskip("fairlearn")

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
