"""Privacy and asynchronous persistence tests for prediction logging."""

import hashlib
import sqlite3

from serving.prediction_log import PredictionLogger


def test_prediction_is_logged_with_hashed_reference_and_features(tmp_path) -> None:
    database = tmp_path / "prediction.sqlite3"
    logger = PredictionLogger(database)
    reference = "customer-reference-that-must-not-be-stored"
    logger.log_prediction(
        request_id="req-test-1",
        model_version="fixture-1",
        customer_reference=reference,
        features={"LIMIT_BAL": 100000.0, "PAY_1": 2},
        probability=0.75,
        decision="flag",
    )
    logger.close()

    with sqlite3.connect(database) as connection:
        row = connection.execute(
            """
            SELECT request_id, model_version, customer_reference_sha256,
                   input_features_json, probability, decision
            FROM predictions
            """
        ).fetchone()

    assert row is not None
    assert row[0] == "req-test-1"
    assert row[1] == "fixture-1"
    assert row[2] == hashlib.sha256(reference.encode("utf-8")).hexdigest()
    assert reference not in database.read_bytes().decode("latin1")
    assert '"PAY_1":2' in row[3]
    assert row[4:] == (0.75, "flag")
