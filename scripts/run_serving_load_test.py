"""Run a bounded in-process synthetic API workload and emit latency evidence."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests" / "api"))
from conftest import RecordingLogger, valid_record  # noqa: E402

from serving.app import AppSettings, create_app  # noqa: E402
from serving.model_loader import CalibrationMapping, ModelBundle  # noqa: E402
from serving.schemas import FEATURE_COLUMNS  # noqa: E402


def build_synthetic_bundle() -> ModelBundle:
    """Fit a disposable classifier using deterministic generated feature rows."""
    records = [valid_record(index + 80_000) for index in range(320)]
    frame = pd.DataFrame(records, columns=list(FEATURE_COLUMNS))
    labels = (
        (frame["PAY_1"] >= 2)
        | (frame["PAY_2"] >= 3)
        | (frame["LIMIT_BAL"] < 175_000)
    ).astype(int)
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=2000, random_state=42)),
        ]
    ).fit(frame, labels)
    return ModelBundle(
        pipeline=pipeline,
        model_name="logistic_regression",
        model_version="synthetic-load-test",
        threshold=0.38,
        calibration_method="none",
        calibration=CalibrationMapping(method="none", clip=1e-6),
        risk_band_low_max=0.25,
        risk_band_medium_max=0.60,
        risk_band_configuration="provisional",
        model_manifest={
            "feature_names_and_order": list(FEATURE_COLUMNS),
            "excluded_columns": ["ID", "SEX", "MARRIAGE"],
        },
    )


def percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(quantile * len(ordered)) - 1)]


def run_load(requests: int, concurrency: int) -> dict[str, Any]:
    bundle = build_synthetic_bundle()
    app = create_app(
        model_bundle=bundle,
        settings=AppSettings(
            api_key="synthetic-load-test-key",
            rate_limit=f"{max(1000, requests * 2)}/minute",
            inference_timeout_seconds=30.0,
        ),
        prediction_logger=RecordingLogger(),
    )
    lock = threading.Lock()
    active = 0
    peak_active = 0
    latencies: list[float] = []
    results: list[dict[str, Any]] = []

    with TestClient(app) as client:
        def request_one(index: int) -> dict[str, Any]:
            nonlocal active, peak_active
            payload = valid_record(index + 90_000)
            payload["customer_reference"] = f"load-synthetic-{index}"
            with lock:
                active += 1
                peak_active = max(peak_active, active)
            started = time.perf_counter()
            try:
                response = client.post(
                    "/v1/predict",
                    json=payload,
                    headers={"X-API-Key": "synthetic-load-test-key"},
                )
                elapsed_ms = (time.perf_counter() - started) * 1000
                with lock:
                    latencies.append(elapsed_ms)
                return {"status": response.status_code, "latency_ms": elapsed_ms}
            except Exception as error:
                elapsed_ms = (time.perf_counter() - started) * 1000
                with lock:
                    latencies.append(elapsed_ms)
                return {"status": 0, "latency_ms": elapsed_ms, "error": type(error).__name__}
            finally:
                with lock:
                    active -= 1

        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            results = list(pool.map(request_one, range(requests)))
        duration = time.perf_counter() - started

    errors = sum(result["status"] != 200 for result in results)
    successes = requests - errors
    return {
        "workload": "synthetic in-process FastAPI TestClient; disposable sklearn model",
        "requests": requests,
        "configured_concurrency": concurrency,
        "observed_peak_concurrency": peak_active,
        "duration_seconds": round(duration, 6),
        "throughput_requests_per_second": round(successes / duration, 3) if duration else 0.0,
        "error_count": errors,
        "error_rate_percent": round(errors * 100.0 / requests, 3),
        "latency_ms": {
            "p50": round(percentile(latencies, 0.50), 3),
            "p95": round(percentile(latencies, 0.95), 3),
            "p99": round(percentile(latencies, 0.99), 3),
        },
        "production_slo_claim": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=int, default=160)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.requests < 1 or args.requests > 2000:
        parser.error("--requests must be between 1 and 2000")
    if args.concurrency < 1 or args.concurrency > 32:
        parser.error("--concurrency must be between 1 and 32")
    result = run_load(args.requests, args.concurrency)
    payload = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print("SYNTHETIC_SERVING_LOAD=" + json.dumps(result, sort_keys=True))
    if result["error_count"]:
        raise SystemExit("Synthetic serving workload had non-200 responses.")


if __name__ == "__main__":
    main()
