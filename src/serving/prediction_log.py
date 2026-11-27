"""Asynchronous SQLite prediction logging with keyed customer-reference hashes."""

from __future__ import annotations

import concurrent.futures
import hmac
import logging
import os
import secrets
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)


class PredictionLogger:
    """Queue minimal prediction records so SQLite writes do not block inference."""

    def __init__(self, path: Path | str, workers: int = 1) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        configured_salt = os.getenv("CUSTOMER_REF_HASH_SALT", "").strip()
        self._hash_key = (
            configured_salt.encode("utf-8")
            if configured_salt
            else secrets.token_bytes(32)
        )
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=workers,
            thread_name_prefix="creditguard-prediction-log",
        )
        self._closed = False
        self._initialise()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=10)
        connection.execute("PRAGMA journal_mode=WAL")
        return connection

    def _initialise(self) -> None:
        with closing(self._connect()) as connection:
            with connection:
                connection.execute(
                    """
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_utc TEXT NOT NULL,
                    request_id TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    customer_reference_hmac TEXT,
                    probability REAL NOT NULL,
                    decision TEXT NOT NULL
                )
                    """
                )
                connection.execute(
                    "CREATE INDEX IF NOT EXISTS idx_predictions_timestamp "
                    "ON predictions(timestamp_utc)"
                )
                connection.execute(
                    "CREATE INDEX IF NOT EXISTS idx_predictions_request_id "
                    "ON predictions(request_id)"
                )

    def _hash_customer_reference(self, value: str | None) -> str | None:
        """Return an HMAC digest; an unset salt is ephemeral for this process."""
        if value is None:
            return None
        return hmac.new(
            self._hash_key,
            value.encode("utf-8"),
            digestmod="sha256",
        ).hexdigest()

    def log_prediction(
        self,
        *,
        request_id: str,
        model_version: str,
        customer_reference: str | None,
        probability: float,
        decision: str,
    ) -> None:
        """Submit a prediction record; a logging failure never raises to the caller."""
        if self._closed:
            LOGGER.error("Prediction log is closed; record was not queued.")
            return
        try:
            future = self._executor.submit(
                self._write_record,
                request_id,
                model_version,
                self._hash_customer_reference(customer_reference),
                float(probability),
                decision,
            )
            future.add_done_callback(self._log_failure)
        except Exception:
            LOGGER.exception("Could not queue prediction record.")

    @staticmethod
    def _log_failure(future: concurrent.futures.Future[Any]) -> None:
        try:
            error = future.exception()
        except concurrent.futures.CancelledError:
            LOGGER.error("Prediction log write was cancelled.")
            return
        if error is not None:
            LOGGER.error("Prediction log write failed: %s", error)

    def _write_record(
        self,
        request_id: str,
        model_version: str,
        customer_reference_hash: str | None,
        probability: float,
        decision: str,
    ) -> None:
        with closing(self._connect()) as connection:
            with connection:
                connection.execute(
                    """
                    INSERT INTO predictions (
                    timestamp_utc,
                    request_id,
                    model_version,
                    customer_reference_hmac,
                    probability,
                    decision
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        datetime.now(timezone.utc).isoformat(),
                        request_id,
                        model_version,
                        customer_reference_hash,
                        probability,
                        decision,
                    ),
                )

    def close(self) -> None:
        """Flush queued records and release the worker pool."""
        if not self._closed:
            self._closed = True
            self._executor.shutdown(wait=True, cancel_futures=False)
