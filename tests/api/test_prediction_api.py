"""FastAPI contract tests using the synthetic fixture from conftest."""

import json

import pytest

pydantic = pytest.importorskip("pydantic")
if int(pydantic.__version__.split(".")[0]) < 2:
    pytest.skip("CreditGuard serving requires Pydantic v2.", allow_module_level=True)

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")
pytest.importorskip("slowapi")
pytest.importorskip("httpx")
pytest.importorskip("fastapi")

from conftest import RecordingLogger, valid_record  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from serving.app import AppSettings, create_app  # noqa: E402
from serving.schemas import FEATURE_COLUMNS  # noqa: E402


def test_health_and_readiness_are_public(api_client) -> None:
    client, _, _ = api_client
    del client.headers["X-API-Key"]

    health = client.get("/health")
    ready = client.get("/ready")

    assert health.status_code == 200
    assert health.json() == {"status": "ok"}
    assert ready.status_code == 200
    assert ready.json()["status"] == "ready"
    assert health.headers["X-Request-ID"]


def test_model_is_loaded_once_during_application_startup(test_bundle) -> None:
    calls = {"count": 0}

    def loader():
        calls["count"] += 1
        return test_bundle

    app = create_app(
        settings=AppSettings(api_key="unit-test-key"),
        model_loader=loader,
        prediction_logger=RecordingLogger(),
    )
    with TestClient(app) as client:
        assert client.get("/ready").status_code == 200
        assert client.get("/ready").status_code == 200
    assert calls["count"] == 1


def test_valid_prediction_is_typed_and_request_id_is_logged(api_client) -> None:
    client, logger, _ = api_client
    response = client.post("/v1/predict", json=valid_record(7))

    assert response.status_code == 200
    payload = response.json()
    assert 0.0 <= payload["probability_of_default"] <= 1.0
    assert payload["risk_band"] in {"Low", "Medium", "High"}
    assert payload["decision"] in {"flag", "no_flag"}
    assert payload["threshold"] == pytest.approx(0.38)
    assert payload["model_version"] == "test-fixture-1"
    assert payload["request_id"] == response.headers["X-Request-ID"]
    assert len(logger.rows) == 1
    assert logger.rows[0]["request_id"] == payload["request_id"]
    assert logger.rows[0]["model_version"] == payload["model_version"]
    assert logger.rows[0]["decision"] == payload["decision"]


@pytest.mark.parametrize(
    ("mutation", "case"),
    [
        (lambda row: row.pop("PAY_AMT6"), "missing"),
        (lambda row: row.update({"LIMIT_BAL": "one hundred"}), "wrong_type"),
        (lambda row: row.update({"AGE": 17}), "age_too_low"),
        (lambda row: row.update({"AGE": 101}), "age_too_high"),
        (lambda row: row.update({"EDUCATION": 0}), "education_out_of_range"),
        (lambda row: row.update({"PAY_1": 10}), "repayment_out_of_range"),
        (lambda row: row.update({"PAY_1": 1.5}), "repayment_not_integer"),
        (lambda row: row.update({"UNEXPECTED_FIELD": 1}), "unexpected"),
        (lambda row: row.update({"BILL_AMT1": True}), "boolean_amount"),
    ],
)
def test_invalid_prediction_inputs_return_422(api_client, mutation, case) -> None:
    client, _, _ = api_client
    record = valid_record(11)
    mutation(record)

    response = client.post("/v1/predict", json=record)

    assert response.status_code == 422, case
    assert response.json()["error"]["code"] == "validation_error"


def test_non_finite_json_number_returns_422(api_client) -> None:
    client, _, _ = api_client
    record = valid_record(12)
    record["BILL_AMT1"] = float("inf")
    response = client.post(
        "/v1/predict",
        content=json.dumps(record, allow_nan=True),
        headers={"Content-Type": "application/json", "X-API-Key": "unit-test-key"},
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_negative_bill_amounts_are_preserved(api_client) -> None:
    client, _, _ = api_client
    record = valid_record(13)
    record["BILL_AMT1"] = -12_500.0
    response = client.post("/v1/predict", json=record)
    assert response.status_code == 200


def test_missing_and_invalid_api_keys_return_401(api_client) -> None:
    client, _, _ = api_client
    record = valid_record(14)
    del client.headers["X-API-Key"]
    missing = client.post("/v1/predict", json=record)
    invalid = client.post(
        "/v1/predict",
        json=record,
        headers={"X-API-Key": "incorrect-key"},
    )

    assert missing.status_code == 401
    assert invalid.status_code == 401
    assert missing.json()["error"]["code"] == "invalid_api_key"


def test_batch_of_one_thousand_records_is_accepted(api_client) -> None:
    client, logger, _ = api_client
    records = [valid_record(index + 1000) for index in range(1000)]

    response = client.post("/v1/predict/batch", json=records)

    assert response.status_code == 200
    assert response.json()["count"] == 1000
    assert len(response.json()["predictions"]) == 1000
    assert response.json()["request_id"] == response.headers["X-Request-ID"]
    assert len(logger.rows) == 1000


def test_batch_above_one_thousand_returns_413(api_client) -> None:
    client, _, _ = api_client
    records = [valid_record(index + 3000) for index in range(1001)]

    response = client.post("/v1/predict/batch", json=records)

    assert response.status_code == 413
    assert response.json()["error"]["code"] == "batch_too_large"
    assert response.headers["X-Request-ID"]


def test_api_predictions_match_offline_sklearn_fixture(api_client) -> None:
    client, _, bundle = api_client
    records = [valid_record(index + 5000) for index in range(100)]
    frame = pd.DataFrame(records, columns=list(FEATURE_COLUMNS))
    raw_probabilities = bundle.pipeline.predict_proba(frame)[:, 1]
    offline_probabilities = bundle.calibration.transform(raw_probabilities)

    response = client.post("/v1/predict/batch", json=records)

    assert response.status_code == 200
    api_probabilities = np.asarray(
        [
            row["probability_of_default"]
            for row in response.json()["predictions"]
        ],
        dtype=float,
    )
    assert api_probabilities.shape == (100,)
    assert np.max(np.abs(api_probabilities - offline_probabilities)) <= 1e-9


def test_model_info_and_metrics_require_api_key(api_client) -> None:
    client, _, _ = api_client
    info = client.get("/v1/model/info")
    metrics = client.get("/metrics")

    assert info.status_code == 200
    assert info.json()["model_name"] == "logistic_regression"
    assert info.json()["feature_names"] == list(FEATURE_COLUMNS)
    assert metrics.status_code == 200
    assert "creditguard_http_requests_total" in metrics.text
    assert "creditguard_prediction_probability" in metrics.text


def test_request_body_limit_returns_413(test_bundle) -> None:
    app = create_app(
        model_bundle=test_bundle,
        settings=AppSettings(api_key="unit-test-key", max_body_bytes=32),
        prediction_logger=RecordingLogger(),
    )
    with TestClient(app) as client:
        response = client.post(
            "/v1/predict",
            content="{" + ('"field":"' + ("x" * 100) + '"}'),
            headers={
                "X-API-Key": "unit-test-key",
                "Content-Type": "application/json",
            },
        )
    assert response.status_code == 413
    assert response.headers["X-Request-ID"]



def test_configured_rate_limit_returns_429(test_bundle):
    app = create_app(
        model_bundle=test_bundle,
        settings=AppSettings(api_key="rate-test-key", rate_limit="1/minute"),
        prediction_logger=RecordingLogger(),
    )
    with TestClient(app) as client:
        headers = {"X-API-Key": "rate-test-key"}
        first = client.post("/v1/predict", json=valid_record(9901), headers=headers)
        second = client.post("/v1/predict", json=valid_record(9902), headers=headers)

    assert first.status_code == 200
    assert second.status_code == 429
    assert second.json()["error"]["code"] == "rate_limit_exceeded"
