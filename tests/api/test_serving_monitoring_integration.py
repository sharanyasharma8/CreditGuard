"""Serving-score handoff into the separately governed monitoring batch contract.

This integration test is active when the PR is evaluated against the integrated
release branch containing PR #12. It is skipped when run on the serving branch
alone, where the monitoring package is intentionally not a serving dependency.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
import pytest
from fastapi.testclient import TestClient

monitor_module = pytest.importorskip("monitoring.run_monitor")

from conftest import RecordingLogger, valid_record  # noqa: E402
from serving.app import AppSettings, create_app  # noqa: E402
from serving.schemas import FEATURE_COLUMNS  # noqa: E402


def test_serving_batch_scores_satisfy_governed_monitor_input_contract(
    test_bundle,
    tmp_path,
    monkeypatch,
):
    def write_report(reference, current, output_path):
        output_path.write_text(
            "<html><body>synthetic serving/monitor compatibility</body></html>",
            encoding="utf-8",
        )

    monkeypatch.setattr(monitor_module, "_write_evidently_report", write_report)
    records = [valid_record(seed) for seed in (9701, 9702, 9703, 9704, 9705, 9706)]
    app = create_app(
        model_bundle=test_bundle,
        settings=AppSettings(api_key="serving-monitor-integration-key"),
        prediction_logger=RecordingLogger(),
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/predict/batch",
            json=records,
            headers={"X-API-Key": "serving-monitor-integration-key"},
        )

    assert response.status_code == 200
    predictions = response.json()["predictions"]
    assert len(predictions) == len(records)

    scored_at = datetime.now(timezone.utc).isoformat()
    rows = []
    for features, prediction in zip(records, predictions, strict=True):
        row = dict(features)
        row["predicted_probability"] = prediction["probability_of_default"]
        row["model_version"] = prediction["model_version"]
        row["scored_at_utc"] = scored_at
        rows.append(row)

    batch = pd.DataFrame(rows)
    required = set(FEATURE_COLUMNS) | {
        "predicted_probability",
        "model_version",
        "scored_at_utc",
    }
    assert set(batch.columns) == required
    assert batch["model_version"].nunique() == 1
    assert pd.to_datetime(batch["scored_at_utc"], utc=True).notna().all()

    result = monitor_module.run_monitor(
        batch,
        batch.copy(),
        output_dir=tmp_path / "monitor-output",
        scenario="synthetic_api_handoff",
        simulated=True,
    )
    assert result["red"] == 0
    assert result["amber"] == 0
    assert result["simulated"] is True
