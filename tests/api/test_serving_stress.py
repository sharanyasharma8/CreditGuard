"""Concurrency, boundary, rate-limit, reload and failure-recovery tests."""

from __future__ import annotations

import asyncio
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

pydantic = pytest.importorskip("pydantic")
if int(pydantic.__version__.split(".")[0]) < 2:
    pytest.skip("CreditGuard serving requires Pydantic v2.", allow_module_level=True)

pytest.importorskip("sklearn")
pytest.importorskip("slowapi")
pytest.importorskip("httpx")
pytest.importorskip("fastapi")

from conftest import RecordingLogger, valid_record  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from serving.app import AppSettings, create_app  # noqa: E402
from serving.prediction_log import PredictionLogger  # noqa: E402


class _ClientAddressOverride:
    """Inject a deterministic ASGI peer address for per-client rate-limit tests."""

    def __init__(self, app, host: str, port: int) -> None:
        self.app = app
        self.client = (host, port)

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] == "http":
            scope = {**scope, "client": self.client}
        await self.app(scope, receive, send)


def test_concurrent_authenticated_predictions_are_isolated(api_client) -> None:
    client, logger, bundle = api_client
    count = 48

    def score(index: int):
        record = valid_record(20_000 + index)
        record["customer_reference"] = f"synthetic-concurrent-{index}"
        response = client.post("/v1/predict", json=record)
        return index, record, response

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(score, range(count)))

    request_ids = [response.headers["X-Request-ID"] for _, _, response in results]
    assert len(set(request_ids)) == count
    assert all(response.status_code == 200 for _, _, response in results)

    expected_ids = set()
    for index, record, response in results:
        payload = response.json()
        assert payload["request_id"] == response.headers["X-Request-ID"]
        expected_ids.add(payload["request_id"])
        expected = bundle.predict(
            {key: value for key, value in record.items() if key != "customer_reference"}
        )
        assert payload["probability_of_default"] == pytest.approx(expected, abs=1e-12)

    assert len(logger.rows) == count
    assert {row["request_id"] for row in logger.rows} == expected_ids
    assert len({row["customer_reference"] for row in logger.rows}) == count


@pytest.mark.parametrize("size", [1, 999])
def test_valid_batch_boundary_sizes_are_accepted(api_client, size: int) -> None:
    client, _, _ = api_client
    records = [valid_record(30_000 + index) for index in range(size)]
    response = client.post("/v1/predict/batch", json=records)
    assert response.status_code == 200
    assert response.json()["count"] == size
    assert len(response.json()["predictions"]) == size


@pytest.mark.parametrize(
    ("payload", "expected_code"),
    [
        ([], "empty_batch"),
        ({}, "validation_error"),
        ([{}], "validation_error"),
        ("not-json", "validation_error"),
    ],
)
def test_empty_and_malformed_batches_are_rejected(
    api_client,
    payload,
    expected_code: str,
) -> None:
    client, _, _ = api_client
    if payload == "not-json":
        response = client.post(
            "/v1/predict/batch",
            content="[",
            headers={"Content-Type": "application/json"},
        )
    else:
        response = client.post("/v1/predict/batch", json=payload)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == expected_code


def test_rate_limits_are_isolated_per_authenticated_client(test_bundle) -> None:
    app = create_app(
        model_bundle=test_bundle,
        settings=AppSettings(api_key="per-client-key", rate_limit="2/minute"),
        prediction_logger=RecordingLogger(),
    )
    app_a = _ClientAddressOverride(app, "198.51.100.10", 41001)
    with TestClient(app_a) as client_a:
        headers = {"X-API-Key": "per-client-key"}
        first = client_a.post("/v1/predict", json=valid_record(31), headers=headers)
        second = client_a.post("/v1/predict", json=valid_record(32), headers=headers)
        assert first.status_code == 200
        assert second.status_code == 200
        limited = client_a.post("/v1/predict", json=valid_record(33), headers=headers)
        assert limited.status_code == 429
        assert limited.json()["error"]["code"] == "rate_limit_exceeded"

    app_b = _ClientAddressOverride(app, "198.51.100.11", 41002)
    with TestClient(app_b) as client_b:
        independent = client_b.post(
            "/v1/predict",
            json=valid_record(34),
            headers={"X-API-Key": "per-client-key"},
        )
        assert independent.status_code == 200


@pytest.mark.parametrize(
    "credential",
    [
        "",
        "incorrect-static-key",
        "Bearer eyJhbGciOiJIUzI1NiJ9.eyJleHAiOjF9.invalid",
    ],
)
def test_missing_invalid_and_expired_looking_credentials_are_rejected(
    test_bundle,
    credential: str,
) -> None:
    app = create_app(
        model_bundle=test_bundle,
        settings=AppSettings(api_key="only-valid-static-key"),
        prediction_logger=RecordingLogger(),
    )
    with TestClient(app) as client:
        response = client.post(
            "/v1/predict",
            json=valid_record(35),
            headers={"X-API-Key": credential},
        )
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "invalid_api_key"


def test_concurrent_prediction_log_remains_metadata_only(tmp_path: Path, test_bundle) -> None:
    database = tmp_path / "concurrent-predictions.sqlite3"
    logger = PredictionLogger(database, workers=4)
    app = create_app(
        model_bundle=test_bundle,
        settings=AppSettings(api_key="concurrent-log-key", rate_limit="500/minute"),
        prediction_logger=logger,
    )
    references = {f"private-synthetic-ref-{index}" for index in range(36)}

    with TestClient(app) as client:
        def submit(reference: str):
            record = valid_record(abs(hash(reference)) % 1_000_000 + 40)
            record["customer_reference"] = reference
            return client.post(
                "/v1/predict",
                json=record,
                headers={"X-API-Key": "concurrent-log-key"},
            )

        with ThreadPoolExecutor(max_workers=8) as pool:
            responses = list(pool.map(submit, references))

    assert all(response.status_code == 200 for response in responses)
    assert len({response.headers["X-Request-ID"] for response in responses}) == len(references)

    with sqlite3.connect(database) as connection:
        rows = connection.execute(
            "SELECT request_id, customer_reference_hmac FROM predictions"
        ).fetchall()

    assert len(rows) == len(references)
    assert len({row[0] for row in rows}) == len(references)
    assert all(row[1] and len(row[1]) == 64 for row in rows)
    database_files = tmp_path.glob("concurrent-predictions.sqlite3*")
    stored_bytes = b"".join(path.read_bytes() for path in database_files)
    assert all(reference.encode("utf-8") not in stored_bytes for reference in references)


def test_metrics_track_errors_without_unbounded_path_labels(api_client) -> None:
    client, _, _ = api_client
    invalid = client.post("/v1/predict", json={})
    assert invalid.status_code == 422
    missing_auth = client.post(
        "/v1/predict",
        json=valid_record(50),
        headers={"X-API-Key": "wrong-metrics-key"},
    )
    assert missing_auth.status_code == 401

    random_paths = ["/synthetic-customer/alpha-123", "/synthetic-customer/beta-456"]
    for path in random_paths:
        assert client.get(path).status_code == 404

    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    assert 'path="unmatched"' in metrics.text
    assert "creditguard_http_errors_total" in metrics.text
    assert 'status="422"' in metrics.text
    assert 'status="401"' in metrics.text
    assert all(path not in metrics.text for path in random_paths)


def test_transient_inference_dependency_failure_recovers(api_client, monkeypatch) -> None:
    client, _, bundle = api_client
    original = bundle.pipeline.predict_proba
    state = {"fail_once": True}

    def predict_proba(frame):
        if state["fail_once"]:
            state["fail_once"] = False
            raise RuntimeError("synthetic dependency interruption")
        return original(frame)

    monkeypatch.setattr(bundle.pipeline, "predict_proba", predict_proba)
    failed = client.post("/v1/predict", json=valid_record(51))
    recovered = client.post("/v1/predict", json=valid_record(52))

    assert failed.status_code == 500
    assert failed.json()["error"]["code"] == "internal_error"
    assert recovered.status_code == 200
    assert client.get("/health").status_code == 200
    assert client.get("/ready").status_code == 200


def test_model_reload_failure_fails_closed_then_recovers(test_bundle) -> None:
    attempts = [test_bundle, RuntimeError("synthetic model reload failure"), test_bundle]

    def loader():
        outcome = attempts.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    app = create_app(
        settings=AppSettings(api_key="reload-test-key"),
        model_loader=loader,
        prediction_logger=RecordingLogger(),
    )
    with TestClient(app) as client:
        assert client.get("/ready").status_code == 200
        assert asyncio.run(app.state.reload_model()) is False
        assert client.get("/ready").status_code == 503
        unavailable = client.post(
            "/v1/predict",
            json=valid_record(53),
            headers={"X-API-Key": "reload-test-key"},
        )
        assert unavailable.status_code == 503

        assert asyncio.run(app.state.reload_model()) is True
        assert client.get("/ready").status_code == 200
        restored = client.post(
            "/v1/predict",
            json=valid_record(54),
            headers={"X-API-Key": "reload-test-key"},
        )
        assert restored.status_code == 200
