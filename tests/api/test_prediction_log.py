"""Privacy and failure-isolation tests for the SQLite prediction log."""

import sqlite3

from serving.prediction_log import PredictionLogger


def test_prediction_log_stores_hmac_reference_and_prediction_fields(tmp_path) -> None:
    database = tmp_path / "predictions.sqlite3"
    reference = "private-customer-reference"
    logger = PredictionLogger(database)
    logger.log_prediction(
        request_id="request-123",
        model_version="test-model-1",
        customer_reference=reference,
        probability=0.73,
        decision="flag",
    )
    logger.close()

    with sqlite3.connect(database) as connection:
        row = connection.execute(
            """
            SELECT timestamp_utc, request_id, model_version,
                   customer_reference_hmac, probability, decision
            FROM predictions
            """
        ).fetchone()

    assert row is not None
    assert row[0]
    assert row[1] == "request-123"
    assert row[2] == "test-model-1"
    assert isinstance(row[3], str) and len(row[3]) == 64
    assert row[4:] == (0.73, "flag")
    assert reference.encode("utf-8") not in database.read_bytes()


def test_log_write_failure_does_not_raise_to_prediction_caller(tmp_path, monkeypatch) -> None:
    logger = PredictionLogger(tmp_path / "predictions.sqlite3")

    def fail_write(*args, **kwargs):
        raise OSError("synthetic write failure")

    monkeypatch.setattr(logger, "_write_record", fail_write)
    logger.log_prediction(
        request_id="request-fail",
        model_version="test-model-1",
        customer_reference=None,
        probability=0.1,
        decision="no_flag",
    )
    logger.close()
