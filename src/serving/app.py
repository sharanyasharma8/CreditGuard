"""FastAPI application factory for the authenticated CreditGuard prediction API."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, Callable

from fastapi import Body, Depends, FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from starlette.concurrency import run_in_threadpool

from serving.metrics import record_request, record_score, render_metrics
from serving.model_loader import (
    ModelBundle,
    load_model_bundle_from_environment,
)
from serving.prediction_log import PredictionLogger
from serving.schemas import (
    BatchPredictionResponse,
    ModelInfoResponse,
    PredictionRequest,
    PredictionResponse,
)

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class AppSettings:
    """Runtime settings sourced only from environment variables."""

    api_key: str | None
    rate_limit: str = "60/minute"
    max_body_bytes: int = 1_048_576
    inference_timeout_seconds: float = 10.0
    prediction_log_path: str = "data/prediction_log/predictions.sqlite3"


def _settings_from_environment() -> AppSettings:
    """Load serving settings without reading or logging secrets."""
    api_key_value = os.getenv("API_KEY", "").strip()
    api_key = (
        api_key_value
        if api_key_value and not api_key_value.lower().startswith("replace-with-")
        else None
    )
    return AppSettings(
        api_key=api_key,
        rate_limit=os.getenv("RATE_LIMIT", "60/minute"),
        max_body_bytes=int(os.getenv("MAX_REQUEST_BODY_BYTES", "1048576")),
        inference_timeout_seconds=float(os.getenv("INFERENCE_TIMEOUT_SECONDS", "10")),
        prediction_log_path=os.getenv(
            "PREDICTION_LOG_PATH",
            "data/prediction_log/predictions.sqlite3",
        ),
    )


def _error_response(request: Request, code: str, message: str, status: int) -> JSONResponse:
    request_id = getattr(request.state, "request_id", "unknown")
    return JSONResponse(
        status_code=status,
        content={
            "error": {
                "code": code,
                "message": message,
                "request_id": request_id,
            }
        },
    )


def create_app(
    model_bundle: ModelBundle | Any | None = None,
    settings: AppSettings | None = None,
    *,
    model_loader: Callable[[], ModelBundle] = load_model_bundle_from_environment,
    prediction_logger: Any | None = None,
) -> FastAPI:
    """Create the API app; an injected bundle is useful only for isolated tests."""
    config = settings or _settings_from_environment()
    injected_bundle = model_bundle
    active_logger = prediction_logger

    def rate_limit_key(request: Request) -> str:
        """Rate-limit by a one-way API-key fingerprint, never by its plaintext value."""
        api_key = request.headers.get("X-API-Key")
        if api_key:
            return hashlib.sha256(api_key.encode("utf-8")).hexdigest()
        return request.client.host if request.client else "unknown"

    limiter = Limiter(key_func=rate_limit_key)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        nonlocal active_logger
        if active_logger is None:
            active_logger = PredictionLogger(config.prediction_log_path)
        application.state.prediction_logger = active_logger
        if injected_bundle is not None:
            application.state.model_bundle = injected_bundle
        else:
            try:
                application.state.model_bundle = model_loader()
                application.state.model_error = None
                LOGGER.info("Verified model bundle loaded.")
            except Exception as error:
                application.state.model_bundle = None
                application.state.model_error = str(error)
                LOGGER.exception("Model bundle is unavailable; readiness remains false.")
        yield
        close = getattr(active_logger, "close", None)
        if callable(close):
            close()

    application = FastAPI(
        title="CreditGuard Prediction API",
        version="1.0.0",
        description=(
            "Credit-default probability scoring API. Outputs are educational and "
            "must not be used for real credit decisions."
        ),
        lifespan=lifespan,
    )
    application.state.limiter = limiter

    def require_api_key(request: Request) -> None:
        if not config.api_key:
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "authentication_not_configured",
                    "message": "API authentication is not configured.",
                },
            )
        supplied = request.headers.get("X-API-Key", "")
        supplied_digest = hashlib.sha256(supplied.encode("utf-8")).digest()
        expected_digest = hashlib.sha256(config.api_key.encode("utf-8")).digest()
        if not hmac.compare_digest(supplied_digest, expected_digest):
            raise HTTPException(
                status_code=401,
                detail={
                    "code": "invalid_api_key",
                    "message": "A valid X-API-Key header is required.",
                },
            )

    def current_bundle(request: Request) -> ModelBundle:
        bundle = getattr(request.app.state, "model_bundle", None)
        if bundle is None:
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "model_not_ready",
                    "message": "A verified model bundle is not available.",
                },
            )
        return bundle

    @application.middleware("http")
    async def request_controls(request: Request, call_next):
        request.state.request_id = str(uuid.uuid4())
        started = time.perf_counter()
        status = 500
        try:
            if request.method in {"POST", "PUT", "PATCH"}:
                length = request.headers.get("content-length")
                if length and int(length) > config.max_body_bytes:
                    response = _error_response(
                        request,
                        "request_too_large",
                        "Request body exceeds the configured size limit.",
                        413,
                    )
                    status = response.status_code
                    response.headers["X-Request-ID"] = request.state.request_id
                    return response
                body = await request.body()
                if len(body) > config.max_body_bytes:
                    response = _error_response(
                        request,
                        "request_too_large",
                        "Request body exceeds the configured size limit.",
                        413,
                    )
                    status = response.status_code
                    response.headers["X-Request-ID"] = request.state.request_id
                    return response
                request._body = body

                async def replay_body():
                    return {"type": "http.request", "body": body, "more_body": False}

                request._receive = replay_body
            response = await call_next(request)
            status = response.status_code
            response.headers["X-Request-ID"] = request.state.request_id
            return response
        except Exception:
            LOGGER.exception("Unhandled request middleware failure.")
            response = _error_response(
                request,
                "internal_error",
                "The request could not be completed.",
                500,
            )
            status = response.status_code
            response.headers["X-Request-ID"] = request.state.request_id
            return response
        finally:
            elapsed = time.perf_counter() - started
            path = request.url.path
            record_request(request.method, path, status, elapsed)
            LOGGER.info(
                json.dumps(
                    {
                        "event": "http_request",
                        "request_id": request.state.request_id,
                        "method": request.method,
                        "path": path,
                        "status_code": status,
                        "latency_ms": round(elapsed * 1000.0, 3),
                    },
                    separators=(",", ":"),
                )
            )

    @application.exception_handler(RateLimitExceeded)
    async def rate_limit_error_handler(request: Request, exc: RateLimitExceeded):
        return _error_response(
            request,
            "rate_limit_exceeded",
            "The request rate limit has been exceeded.",
            429,
        )

    @application.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError):
        safe_errors = [
            {
                "location": [str(part) for part in item.get("loc", ())],
                "message": item.get("msg", "Invalid value."),
                "type": item.get("type", "value_error"),
            }
            for item in exc.errors()
        ]
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "validation_error",
                    "message": "Request validation failed.",
                    "request_id": getattr(request.state, "request_id", "unknown"),
                    "details": safe_errors,
                }
            },
        )

    @application.exception_handler(HTTPException)
    async def http_error_handler(request: Request, exc: HTTPException):
        detail = exc.detail if isinstance(exc.detail, dict) else {}
        return _error_response(
            request,
            str(detail.get("code", "http_error")),
            str(detail.get("message", "Request could not be completed.")),
            exc.status_code,
        )

    @application.exception_handler(Exception)
    async def unexpected_error_handler(request: Request, exc: Exception):
        LOGGER.exception("Unhandled application error.")
        return _error_response(
            request,
            "internal_error",
            "The request could not be completed.",
            500,
        )

    async def predict_one(
        payload: PredictionRequest,
        request: Request,
        bundle: ModelBundle,
    ) -> PredictionResponse:
        request_id = request.state.request_id
        features = payload.feature_values()
        try:
            probability = await asyncio.wait_for(
                run_in_threadpool(bundle.predict, features),
                timeout=config.inference_timeout_seconds,
            )
        except asyncio.TimeoutError as error:
            raise HTTPException(
                status_code=504,
                detail={
                    "code": "inference_timeout",
                    "message": "Prediction exceeded the configured timeout.",
                },
            ) from error
        risk_band = bundle.risk_band(probability)
        decision = "flag" if probability >= bundle.threshold else "no_flag"
        record_score(probability)
        try:
            request_logger = getattr(application.state, "prediction_logger", None)
            if request_logger is not None:
                request_logger.log_prediction(
                    request_id=request_id,
                    model_version=bundle.model_version,
                    customer_reference=payload.customer_reference,
                    features=features,
                    probability=probability,
                    decision=decision,
                )
        except Exception:
            LOGGER.exception("Prediction logging could not be queued.")
        return PredictionResponse(
            probability_of_default=probability,
            risk_band=risk_band,
            decision=decision,
            threshold=bundle.threshold,
            model_version=bundle.model_version,
            request_id=request_id,
        )

    @application.get("/health", tags=["operations"])
    async def health():
        """Liveness is independent of artifact readiness."""
        return {"status": "ok"}

    @application.get("/ready", tags=["operations"])
    async def ready(request: Request):
        """Readiness requires both verified artifacts and serving configuration."""
        bundle = getattr(request.app.state, "model_bundle", None)
        if bundle is None or not config.api_key:
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "not_ready",
                    "message": (
                        "Verified model artifacts, risk-band settings or API "
                        "authentication are unavailable."
                    ),
                },
            )
        return {
            "status": "ready",
            "model_name": bundle.model_name,
            "model_version": bundle.model_version,
            "risk_band_configuration": bundle.risk_band_configuration,
        }

    @application.get(
        "/v1/model/info",
        response_model=ModelInfoResponse,
        tags=["model"],
        dependencies=[Depends(require_api_key)],
    )
    @limiter.limit(config.rate_limit)
    async def model_info(request: Request, bundle: ModelBundle = Depends(current_bundle)):
        """Return verified metadata without exposing filesystem paths or credentials."""
        return ModelInfoResponse(
            model_name=bundle.model_name,
            model_version=bundle.model_version,
            calibration_method=bundle.calibration_method,
            threshold=bundle.threshold,
            risk_band_configuration=bundle.risk_band_configuration,
            feature_names=list(bundle.model_manifest.get("feature_names_and_order", ())),
        )

    @application.post(
        "/v1/predict",
        response_model=PredictionResponse,
        tags=["prediction"],
        dependencies=[Depends(require_api_key)],
    )
    @limiter.limit(config.rate_limit)
    async def predict(
        request: Request,
        payload: PredictionRequest,
        bundle: ModelBundle = Depends(current_bundle),
    ):
        """Score one record and return its calibrated probability and decision."""
        return await predict_one(payload, request, bundle)

    @application.post(
        "/v1/predict/batch",
        response_model=BatchPredictionResponse,
        tags=["prediction"],
        dependencies=[Depends(require_api_key)],
    )
    @limiter.limit(config.rate_limit)
    async def predict_batch(
        request: Request,
        payload: list[PredictionRequest] = Body(...),
        bundle: ModelBundle = Depends(current_bundle),
    ):
        """Score a batch of 1–1,000 records; oversized batches receive HTTP 413."""
        if len(payload) > 1000:
            raise HTTPException(
                status_code=413,
                detail={
                    "code": "batch_too_large",
                    "message": "A batch may contain at most 1,000 records.",
                },
            )
        if not payload:
            raise HTTPException(
                status_code=422,
                detail={"code": "empty_batch", "message": "At least one record is required."},
            )
        async def score_batch():
            results = []
            for item in payload:
                results.append(await predict_one(item, request, bundle))
            return results

        try:
            predictions = await asyncio.wait_for(
                score_batch(),
                timeout=config.inference_timeout_seconds,
            )
        except asyncio.TimeoutError as error:
            raise HTTPException(
                status_code=504,
                detail={
                    "code": "inference_timeout",
                    "message": "Batch prediction exceeded the configured timeout.",
                },
            ) from error
        return BatchPredictionResponse(
            predictions=predictions,
            count=len(predictions),
            request_id=request.state.request_id,
        )

    @application.get(
        "/metrics",
        tags=["operations"],
        dependencies=[Depends(require_api_key)],
        response_class=PlainTextResponse,
    )
    @limiter.limit(config.rate_limit)
    async def metrics(request: Request):
        """Expose Prometheus counters and histograms to authenticated scrapers."""
        payload, content_type = render_metrics()
        return Response(content=payload, media_type=content_type)

    return application


app = create_app()
