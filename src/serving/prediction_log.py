"""Asynchronous SQLite prediction logging with pseudonymised customer references."""

from __future__ import annotations

import concurrent.futures
import hmac
import json
import logging
import os
import secrets
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

LOGGER = logging.getLogger(__name__)


class PredictionLogger:
    """Queue prediction records to SQLite without blocking successful inference."""

    def __init__(self, path: Path | str, workers: int = 1) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        configured_salt = os.getenv("CUSTOMER_REF_HASH_SALT")
        self._hash_key = (
            configured_salt.encode("utf-8") if configured_salt else secrets.token_bytes(32)
        )
        self.executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=workers,
            thread_name_prefix="creditguard-log",
        )
        self._initialise()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=10)
        connection.execute("PRAGMA journal_mode=WAL")
        return connection

    def _initialise(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_utc TEXT NOT NULL,
                    request_id TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    customer_reference_sha256 TEXT,
                    input_features_json TEXT NOT NULL,
                    probability REAL NOT NULL,
                    decision TEXT NOT NULL
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_predictions_timestamp "
                "ON predictions(timestamp_utc)"
            )

    def _hash_customer_reference(self, value: str | None) -> str | None:
        """Create a keyed digest; without a configured salt it is process-scoped."""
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
        features: Mapping[str, int | float],
        probability: float,
        decision: str,
    ) -> None:
        """Submit a record asynchronously; log worker failures but never raise them."""
        try:
            future = self.executor.submit(
                self._write_record,
                request_id,
                model_version,
                self._hash_customer_reference(customer_reference),
                dict(features),
                float(probability),
                decision,
            )
            future.add_done_callback(self._log_failure)
        except Exception:
            LOGGER.exception("Could not queue prediction record.")

    @staticmethod
    def _log_failure(future: concurrent.futures.Future[Any]) -> None:
        error = future.exception()
        if error is not None:
            LOGGER.error("Prediction log write failed: %s", error)

    def _write_record(
        self,
        request_id: str,
        model_version: str,
        customer_hash: str | None,
        features: Mapping[str, int | float],
        probability: float,
        decision: str,
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO predictions (
                    timestamp_utc, request_id, model_version,
                    customer_reference_sha256, input_features_json,
                    probability, decision
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.now(timezone.utc).isoformat(),
                    request_id,
                    model_version,
                    customer_hash,
                    json.dumps(features, sort_keys=True, separators=(",", ":")),
                    probability,
                    decision,
                ),
            )

    def close(self) -> None:
        """Flush queued records and release the worker pool."""
        self.executor.shutdown(wait=True, cancel_futures=False)
