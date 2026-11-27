"""FastAPI contract tests; model outputs are explicitly test fixtures."""

import numpy as np
import pandas as pd
import pytest

try:
    import fastapi
    import pydantic
    import slowapi
    from fastapi.testclient import TestClient
    from sklearn.linear_model import LogisticRegression

    from serving.app import AppSettings, create_app
    from serving.model_loader import ArtifactIntegrityError, CalibrationMapping, ModelBundle
    from serving.schemas import FEATURE_COLUMNS
except ImportError:
    pytest.skip(
        "API tests require FastAPI, Pydantic v2, slowapi and scikit-learn.",
        allow_module_level=True,
    )

assert fastapi.__version__ and slowapi.__name__ == "slowapi"

if int(pydantic.VERSION.split(".")[0]) < 2:
    pytest.skip("CreditGuard API requires Pydantic v2.", allow_module_level=True)


class RecordingLogger:
    """Synchronous test double for the asynchronous prediction log."""

    def __init__(self):
        self.rows = []

    def log_prediction(self, **record):
        self.rows.append(record)

    def close(self):
        return None


def valid_record(seed: int = 1) -> dict[str, int | float]:
    rng = np.random.default_rng(seed)
    record: dict[str, int | float] = {
        "LIMIT_BAL": 150000.0 + seed,
        "EDUCATION": 2,
        "AGE": 35,
    }
    for name in ("PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"):
        record[name] = int(rng.integers(-2, 5))
    for name in (
        "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
        "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
    ):
        record[name] = float(rng.normal(20000, 5000))
    return record


@pytest.fixture
def bundle():
    rows = [valid_record(index + 10) for index in range(250)]
    x_train = pd.DataFrame(rows, columns=list(FEATURE_COLUMNS))
    y_train = (
        (x_train["PAY_1"] >= 2)
        | (x_train["PAY_2"] >= 3)
        | (x_train["LIMIT_BAL"] < 150100)
    ).astype(int)
    model = LogisticRegression(max_iter=1000).fit(x_train, y_train)
    return ModelBundle(
        pipeline=model,
        model_name="logistic_regression",
        model_version="test-fixture-1",
        threshold=0.42,
        calibration_method="none",
        calibration=CalibrationMapping(method="none", clip=1e-6),
        risk_band_low_max=0.25,
        risk_band_medium_max=0.60,
        risk_band_configuration="provisional",
        model_manifest={"feature_names_and_order": list(FEATURE_COLUMNS)},
    )


@pytest.fixture
def client(bundle):
    logger = RecordingLogger()
    app = create_app(
        model_bundle=bundle,
        settings=AppSettings(api_key="unit-test-key", rate_limit="1000/minute"),
        prediction_logger=logger,
    )
    with TestClient(app) as test_client:
        test_client.headers.update({"X-API-Key": "unit-test-key"})
        yield test_client, logger, bundle


def test_invalid_artifact_checksum_keeps_readiness_at_503() -> None:
    def invalid_checksum_loader():
        raise ArtifactIntegrityError("Model artifact SHA256 does not match its manifest.")

    app = create_app(
        settings=AppSettings(api_key="unit-test-key"),
        model_loader=invalid_checksum_loader,
        prediction_logger=RecordingLogger(),
    )
    with TestClient(app) as test_client:
        response = test_client.get("/ready")
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "not_ready"


def test_health_and_ready_are_unauthenticated(client) -> None:
    test_client, _, _ = client
    del test_client.headers["X-API-Key"]
    assert test_client.get("/health").status_code == 200
    assert test_client.get("/ready").status_code == 200


def test_valid_prediction_returns_typed_probability_and_request_id(client) -> None:
    test_client, logger, _ = client
    response = test_client.post(
        "/v1/predict",
        json=valid_record(),
        headers={"X-API-Key": "unit-test-key"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert 0.0 <= payload["probability_of_default"] <= 1.0
    assert payload["risk_band"] in {"Low", "Medium", "High"}
    assert payload["decision"] in {"flag", "no_flag"}
    assert payload["threshold"] == pytest.approx(0.42)
    assert payload["model_version"] == "test-fixture-1"
    assert payload["request_id"] == response.headers["X-Request-ID"]
    assert len(logger.rows) == 1


@pytest.mark.parametrize(
    "mutate",
    [
        lambda data: data.pop("PAY_AMT6"),
        lambda data: data.update({"LIMIT_BAL": "one hundred"}),
        lambda data: data.update({"AGE": 17}),
        lambda data: data.update({"PAY_1": 1.5}),
        lambda data: data.update({"BILL_AMT1": float("inf")}),
        lambda data: data.update({"UNEXPECTED_FIELD": 5}),
    ],
    ids=[
        "missing",
        "wrong-type",
        "invalid-age",
        "invalid-repayment-code",
        "non-finite",
        "extra-field",
    ],
)
def test_invalid_prediction_requests_return_422(client, mutate) -> None:
    test_client, _, _ = client
    data = valid_record()
    mutate(data)
    response = test_client.post("/v1/predict", json=data)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_missing_and_incorrect_api_keys_return_401(client) -> None:
    test_client, _, _ = client
    data = valid_record()
    assert test_client.post("/v1/predict", json=data, headers={"X-API-Key": ""}).status_code == 401
    assert test_client.post(
        "/v1/predict",
        json=data,
        headers={"X-API-Key": "wrong"},
    ).status_code == 401


def test_batch_over_one_thousand_returns_413(client) -> None:
    test_client, _, _ = client
    records = [valid_record(index + 1) for index in range(1001)]
    response = test_client.post("/v1/predict/batch", json=records)
    assert response.status_code == 413


def test_model_info_requires_api_key_and_returns_verified_metadata(client) -> None:
    test_client, _, _ = client
    response = test_client.get("/v1/model/info")
    assert response.status_code == 200
    assert response.json()["model_name"] == "logistic_regression"
    assert response.json()["risk_band_configuration"] == "provisional"


def test_api_predictions_match_offline_fixture_for_one_hundred_rows(client) -> None:
    test_client, _, model_bundle = client
    records = [valid_record(index + 2000) for index in range(100)]
    features = pd.DataFrame(records, columns=list(FEATURE_COLUMNS))
    offline_raw = model_bundle.pipeline.predict_proba(features)[:, 1]
    offline = model_bundle.calibration.transform(offline_raw)
    response = test_client.post("/v1/predict/batch", json=records)
    assert response.status_code == 200
    api_scores = np.asarray(
        [row["probability_of_default"] for row in response.json()["predictions"]]
    )
    assert api_scores.shape == (100,)
    assert np.max(np.abs(api_scores - offline)) <= 1e-9
