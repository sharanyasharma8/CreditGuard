"""Prometheus metrics for API traffic, latency, errors and prediction scores."""

from __future__ import annotations

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Histogram,
    generate_latest,
)

REQUEST_COUNT = Counter(
    "creditguard_http_requests_total",
    "HTTP requests handled by the prediction service.",
    ("method", "path", "status"),
)
ERROR_COUNT = Counter(
    "creditguard_http_errors_total",
    "HTTP errors returned by the prediction service.",
    ("method", "path", "status"),
)
REQUEST_LATENCY = Histogram(
    "creditguard_http_request_duration_seconds",
    "HTTP request duration in seconds.",
    ("method", "path"),
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.5, 5.0, 10.0),
)
SCORE_HISTOGRAM = Histogram(
    "creditguard_prediction_probability",
    "Calibrated model probability scores.",
    buckets=(
        0.01,
        0.025,
        0.05,
        0.1,
        0.2,
        0.3,
        0.4,
        0.5,
        0.6,
        0.7,
        0.8,
        0.9,
        0.95,
        0.99,
    ),
)


def record_request(method: str, path: str, status: int, elapsed_seconds: float) -> None:
    """Record a completed request using only bounded-cardinality labels."""
    REQUEST_COUNT.labels(method, path, str(status)).inc()
    REQUEST_LATENCY.labels(method, path).observe(elapsed_seconds)
    if status >= 400:
        ERROR_COUNT.labels(method, path, str(status)).inc()


def record_score(probability: float) -> None:
    """Observe one calibrated probability."""
    SCORE_HISTOGRAM.observe(probability)


def render_metrics() -> tuple[bytes, str]:
    """Return the Prometheus exposition payload and content type."""
    return generate_latest(), CONTENT_TYPE_LATEST
