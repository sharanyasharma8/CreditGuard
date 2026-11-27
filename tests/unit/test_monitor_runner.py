"""End-to-end operational alert tests with report generation isolated."""

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from monitoring import run_monitor as monitor_module
from scripts.simulate_drift import SCENARIOS, create_scenario, generate_synthetic_reference


@pytest.fixture(autouse=True)
def require_yaml():
    pytest.importorskip("yaml")


@pytest.fixture(scope="module")
def reference() -> pd.DataFrame:
    return generate_synthetic_reference(rows=3000, seed=42)


@pytest.fixture(autouse=True)
def stub_evidently_report(monkeypatch):
    def write_report(reference, current, output_path):
        output_path.write_text("<html>simulated monitoring report</html>", encoding="utf-8")
    monkeypatch.setattr(monitor_module, "_write_evidently_report", write_report)


def monitor(reference, scenario, tmp_path):
    current = create_scenario(reference, scenario, seed=42 + SCENARIOS.index(scenario))
    return monitor_module.run_monitor(
        reference,
        current,
        output_dir=tmp_path / scenario,
        scenario=scenario,
        simulated=True,
        as_of=datetime.now(timezone.utc),
    )


def _alert(result, metric):
    payload = json.loads(Path(result["alerts_file"]).read_text(encoding="utf-8"))
    alerts = payload["alerts"]
    return next(item for item in alerts if item["metric"] == metric)


def test_stable_scenario_produces_no_alerts(reference, tmp_path):
    result = monitor(reference, "stable", tmp_path)
    assert result["red"] == 0
    assert result["amber"] == 0


def test_mild_limit_shift_produces_amber_not_red(reference, tmp_path):
    result = monitor(reference, "mild_shift", tmp_path)
    alert = _alert(result, "feature_psi:LIMIT_BAL")
    assert alert["status"] == "amber"
    assert result["red"] == 0


def test_strong_delayed_pay_1_shift_produces_red_score_alert(reference, tmp_path):
    result = monitor(reference, "strong_shift", tmp_path)
    assert _alert(result, "feature_psi:PAY_1")["status"] == "red"
    assert _alert(result, "score_psi")["status"] == "red"


def test_prior_shift_triggers_labelled_calibration_alert(reference, tmp_path):
    result = monitor(reference, "prior_shift", tmp_path)
    alert = _alert(result, "labelled_prevalence_calibration_gap")
    assert alert["status"] in {"amber", "red"}


def test_pipeline_break_produces_red_quality_alert(reference, tmp_path):
    result = monitor(reference, "pipeline_break", tmp_path)
    assert _alert(result, "missing_or_out_of_range_input_share")["status"] == "red"
    assert result["red"] > 0


def test_delayed_labels_do_not_produce_labelled_metrics(reference, tmp_path):
    result = monitor(reference, "delayed_labels", tmp_path)
    payload = json.loads(Path(result["alerts_file"]).read_text(encoding="utf-8"))
    metric_names = {item["metric"] for item in payload["alerts"]}
    assert "labelled_prevalence_calibration_gap" not in metric_names
    assert "labelled_calibration_slope" not in metric_names
