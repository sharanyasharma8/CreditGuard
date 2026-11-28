"""FastAPI application factory for the authenticated CreditGuard prediction API."""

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

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from starlette.concurrency import run_in_threadpool
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from serving.metrics import record_request, record_score, render_metrics
from serving.model_loader import (
    ModelBundle,
    load_model_bundle_from_environment,
)
from serving.prediction_log import PredictionLogger
from serving.schemas import (
    FEATURE_COLUMNS,
    BatchPredictionResponse,
    ModelInfoResponse,
    PredictionBatchRequest,
    PredictionRequest,
    PredictionResponse,
)

LOGGER = logging.getLogger(__name__)

_METRIC_PATHS = frozenset(
    {
        "/health",
        "/ready",
        "/v1/predict",
        "/v1/predict/batch",
        "/v1/model/info",
        "/metrics",
    }
)


@dataclass(frozen=True)
class AppSettings:
    """Runtime settings; production values are read from environment variables."""

    api_key: str | None
    rate_limit: str = "60/minute"
    max_body_bytes: int = 1_048_576
    inference_timeout_seconds: float = 10.0
    prediction_log_path: str = "data/prediction_log/predictions.sqlite3"


def _settings_from_environment() -> AppSettings:
    """Load serving settings without logging or exposing credentials."""
    api_key_value = os.getenv("API_KEY", "").strip()
    api_key = (
        api_key_value
        if api_key_value and not api_key_value.lower().startswith("replace-with-")
        else None
    )
    max_body_bytes = int(os.getenv("MAX_REQUEST_BODY_BYTES", "1048576"))
    inference_timeout = float(os.getenv("INFERENCE_TIMEOUT_SECONDS", "10"))
    if max_body_bytes < 1 or inference_timeout <= 0:
        raise ValueError("Request size and inference timeout settings must be positive.")
    return AppSettings(
        api_key=api_key,
        rate_limit=os.getenv("RATE_LIMIT", "60/minute"),
        max_body_bytes=max_body_bytes,
        inference_timeout_seconds=inference_timeout,
        prediction_log_path=os.getenv(
            "PREDICTION_LOG_PATH",
            "data/prediction_log/predictions.sqlite3",
        ),
    )


def _error_response(
    request: Request,
    code: str,
    message: str,
    status: int,
    details: list[dict[str, Any]] | None = None,
) -> JSONResponse:
    error: dict[str, Any] = {
        "code": code,
        "message": message,
        "request_id": getattr(request.state, "request_id", "unknown"),
    }
    if details:
        error["details"] = details
    return JSONResponse(status_code=status, content={"error": error})


class RequestContextMiddleware:
    """Pure ASGI middleware for bounded bodies, request IDs and request metrics."""

    def __init__(self, app: ASGIApp, max_body_bytes: int) -> None:
        self.app = app
        self.max_body_bytes = max_body_bytes

    async def __call__(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = str(uuid.uuid4())
        scope.setdefault("state", {})["request_id"] = request_id
        method = str(scope.get("method", "GET"))
        path = str(scope.get("path", "/"))
        metric_path = path if path in _METRIC_PATHS else "unmatched"
        started = time.perf_counter()
        status_code = 500
        response_started = False

        async def send_with_request_id(message: Message) -> None:
            nonlocal status_code, response_started
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
                response_started = True
                headers = list(message.get("headers", []))
                if not any(name.lower() == b"x-request-id" for name, _ in headers):
                    headers.append((b"x-request-id", request_id.encode("ascii")))
                message["headers"] = headers
            await send(message)

        async def send_error(status: int, code: str, message: str) -> None:
            body = json.dumps(
                {
                    "error": {
                        "code": code,
                        "message": message,
                        "request_id": request_id,
                    }
                },
                separators=(",", ":"),
            ).encode("utf-8")
            await send_with_request_id(
                {
                    "type": "http.response.start",
                    "status": status,
                    "headers": [(b"content-type", b"application/json")],
                }
            )
            await send_with_request_id(
                {
                    "type": "http.response.body",
                    "body": body,
                    "more_body": False,
                }
            )

        try:
            receive_for_app = receive
            if method in {"POST", "PUT", "PATCH"}:
                headers = dict(scope.get("headers", []))
                content_length = headers.get(b"content-length")
                if content_length:
                    try:
                        declared_size = int(content_length)
                    except ValueError:
                        declared_size = 0
                    if declared_size > self.max_body_bytes:
                        await send_error(
                            413,
                            "request_too_large",
                            "Request body exceeds the configured size limit.",
                        )
                        return

                body_messages: list[Message] = []
                total_size = 0
                while True:
                    message = await receive()
                    if message["type"] == "http.disconnect":
                        return
                    if message["type"] != "http.request":
                        continue
                    body_messages.append(message)
                    total_size += len(message.get("body", b""))
                    if total_size > self.max_body_bytes:
                        await send_error(
                            413,
                            "request_too_large",
                            "Request body exceeds the configured size limit.",
                        )
                        return
                    if not message.get("more_body", False):
                        break

                next_message = 0

                async def replay_body() -> Message:
                    nonlocal next_message
                    if next_message < len(body_messages):
                        message_to_replay = body_messages[next_message]
                        next_message += 1
                        return message_to_replay
                    return {
                        "type": "http.request",
                        "body": b"",
                        "more_body": False,
                    }

                receive_for_app = replay_body

            await self.app(scope, receive_for_app, send_with_request_id)
        except Exception:
            LOGGER.exception("Unhandled ASGI request failure.")
            if not response_started:
                await send_error(
                    500,
                    "internal_error",
                    "The request could not be completed.",
                )
            else:
                raise
        finally:
            elapsed = time.perf_counter() - started
            try:
                record_request(method, metric_path, status_code, elapsed)
            except Exception:
                LOGGER.exception("Could not record request metrics.")
            LOGGER.info(
                json.dumps(
                    {
                        "event": "http_request",
                        "request_id": request_id,
                        "method": method,
                        "path": path,
                        "status_code": status_code,
                        "latency_ms": round(elapsed * 1000.0, 3),
                    },
                    separators=(",", ":"),
                )
            )


class _NullPredictionLogger:
    """Keep inference available if the optional prediction-log store is unavailable."""

    def log_prediction(self, **record: Any) -> None:
        return None

    def close(self) -> None:
        return None


def create_app(
    model_bundle: ModelBundle | Any | None = None,
    settings: AppSettings | None = None,
    *,
    model_loader: Callable[[], ModelBundle] = load_model_bundle_from_environment,
    prediction_logger: Any | None = None,
) -> FastAPI:
    """Create the API app; inject a test-only bundle to avoid production artifacts."""
    config = settings or _settings_from_environment()
    injected_bundle = model_bundle
    active_logger = prediction_logger

    def rate_limit_key(request: Request) -> str:
        """Rate-limit by a one-way fingerprint, not plaintext API credentials."""
        api_key = request.headers.get("X-API-Key", "")
        client_host = request.client.host if request.client else "unknown"
        key_fingerprint = hashlib.sha256(api_key.encode("utf-8")).hexdigest()
        identity = f"{client_host}:{key_fingerprint}"
        return hashlib.sha256(identity.encode("utf-8")).hexdigest()

    limiter = Limiter(key_func=rate_limit_key)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        nonlocal active_logger
        try:
            if active_logger is None:
                active_logger = PredictionLogger(config.prediction_log_path)
        except Exception:
            LOGGER.exception("Prediction log is unavailable; inference remains enabled.")
            active_logger = _NullPredictionLogger()
        application.state.prediction_logger = active_logger
        application.state.model_bundle = None

        if injected_bundle is not None:
            application.state.model_bundle = injected_bundle
            application.state.model_error = None
        else:
            try:
                application.state.model_bundle = model_loader()
                application.state.model_error = None
                LOGGER.info("Verified model bundle loaded.")
            except Exception as error:
                application.state.model_error = str(error)
                LOGGER.exception("Model bundle is unavailable; readiness remains false.")

        yield

        try:
            active_logger.close()
        except Exception:
            LOGGER.exception("Could not close prediction logger cleanly.")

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
    application.add_middleware(
        RequestContextMiddleware,
        max_body_bytes=config.max_body_bytes,
    )

    # Keep model reload an internal control-plane operation. The old bundle is
    # removed before loading so a failed reload cannot keep stale scoring live.
    reload_lock = asyncio.Lock()

    async def reload_model() -> bool:
        async with reload_lock:
            application.state.model_bundle = None
            application.state.model_error = "model_reload_in_progress"
            try:
                new_bundle = await run_in_threadpool(model_loader)
            except Exception as error:
                application.state.model_error = str(error)
                LOGGER.exception("Model reload failed; readiness remains false.")
                return False
            application.state.model_bundle = new_bundle
            application.state.model_error = None
            LOGGER.info("Verified model bundle reloaded.")
            return True

    application.state.reload_model = reload_model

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

    @application.exception_handler(RateLimitExceeded)
    async def rate_limit_error_handler(
        request: Request,
        exc: RateLimitExceeded,
    ) -> JSONResponse:
        return _error_response(
            request,
            "rate_limit_exceeded",
            "The request rate limit has been exceeded.",
            429,
        )

    @application.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        safe_errors = [
            {
                "location": [str(part) for part in item.get("loc", ())],
                "message": item.get("msg", "Invalid value."),
                "type": item.get("type", "value_error"),
            }
            for item in exc.errors()
        ]
        return _error_response(
            request,
            "validation_error",
            "Request validation failed.",
            422,
            details=safe_errors,
        )

    @application.exception_handler(HTTPException)
    async def http_error_handler(
        request: Request,
        exc: HTTPException,
    ) -> JSONResponse:
        detail = exc.detail if isinstance(exc.detail, dict) else {}
        return _error_response(
            request,
            str(detail.get("code", "http_error")),
            str(detail.get("message", "Request could not be completed.")),
            exc.status_code,
        )

    @application.exception_handler(Exception)
    async def unexpected_error_handler(
        request: Request,
        exc: Exception,
    ) -> JSONResponse:
        LOGGER.exception("Unhandled application error.")
        return _error_response(
            request,
            "internal_error",
            "The request could not be completed.",
            500,
        )

    async def score_features(
        feature_rows: list[dict[str, int | float]],
        bundle: ModelBundle,
    ) -> np.ndarray:
        try:
            return await asyncio.wait_for(
                run_in_threadpool(bundle.predict_batch, feature_rows),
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

    def log_prediction_safely(
        *,
        request_logger: Any,
        request_id: str,
        bundle: ModelBundle,
        payload: PredictionRequest,
        probability: float,
    ) -> None:
        decision = "flag" if probability >= bundle.threshold else "no_flag"
        try:
            request_logger.log_prediction(
                request_id=request_id,
                model_version=bundle.model_version,
                customer_reference=payload.customer_reference,
                probability=probability,
                decision=decision,
            )
        except Exception:
            LOGGER.exception("Prediction logging could not be queued.")

    @application.get("/health", tags=["operations"])
    async def health() -> dict[str, str]:
        """Public liveness endpoint; it does not depend on model artifacts."""
        return {"status": "ok"}

    @application.get("/ready", tags=["operations"])
    async def ready(request: Request) -> dict[str, str]:
        """Public readiness endpoint; requires a verified bundle and API key."""
        bundle = getattr(request.app.state, "model_bundle", None)
        if bundle is None or not config.api_key:
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "not_ready",
                    "message": (
                        "Verified model artifacts or API authentication are unavailable."
                    ),
                },
            )
        return {
            "status": "ready",
            "model_name": bundle.model_name,
            "model_version": bundle.model_version,
            "risk_band_configuration": bundle.risk_band_configuration,
        }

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
    ) -> PredictionResponse:
        """Score one record and return its calibrated probability and decision."""
        request_id = request.state.request_id
        features = payload.feature_values()
        probabilities = await score_features([features], bundle)
        probability = float(probabilities[0])
        record_score(probability)
        log_prediction_safely(
            request_logger=request.app.state.prediction_logger,
            request_id=request_id,
            bundle=bundle,
            payload=payload,
            probability=probability,
        )
        decision = "flag" if probability >= bundle.threshold else "no_flag"
        return PredictionResponse(
            probability_of_default=probability,
            risk_band=bundle.risk_band(probability),
            decision=decision,
            threshold=bundle.threshold,
            model_version=bundle.model_version,
            request_id=request_id,
        )

    @application.post(
        "/v1/predict/batch",
        response_model=BatchPredictionResponse,
        tags=["prediction"],
        dependencies=[Depends(require_api_key)],
    )
    @limiter.limit(config.rate_limit)
    async def predict_batch(
        request: Request,
        payload: PredictionBatchRequest,
        bundle: ModelBundle = Depends(current_bundle),
    ) -> BatchPredictionResponse:
        """Score between 1 and 1,000 records; larger batches receive HTTP 413."""
        records = payload.root
        if len(records) > 1000:
            raise HTTPException(
                status_code=413,
                detail={
                    "code": "batch_too_large",
                    "message": "A batch may contain at most 1,000 records.",
                },
            )
        if not records:
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "empty_batch",
                    "message": "At least one record is required.",
                },
            )

        feature_rows = [record.feature_values() for record in records]
        probabilities = await score_features(feature_rows, bundle)
        request_id = request.state.request_id
        results: list[PredictionResponse] = []
        for payload_item, score in zip(records, probabilities, strict=True):
            probability = float(score)
            record_score(probability)
            log_prediction_safely(
                request_logger=request.app.state.prediction_logger,
                request_id=request_id,
                bundle=bundle,
                payload=payload_item,
                probability=probability,
            )
            results.append(
                PredictionResponse(
                    probability_of_default=probability,
                    risk_band=bundle.risk_band(probability),
                    decision=(
                        "flag" if probability >= bundle.threshold else "no_flag"
                    ),
                    threshold=bundle.threshold,
                    model_version=bundle.model_version,
                    request_id=request_id,
                )
            )
        return BatchPredictionResponse(
            predictions=results,
            count=len(results),
            request_id=request_id,
        )

    @application.get(
        "/v1/model/info",
        response_model=ModelInfoResponse,
        tags=["model"],
        dependencies=[Depends(require_api_key)],
    )
    @limiter.limit(config.rate_limit)
    async def model_info(
        request: Request,
        bundle: ModelBundle = Depends(current_bundle),
    ) -> ModelInfoResponse:
        """Return verified model metadata without local paths or sensitive values."""
        return ModelInfoResponse(
            model_name=bundle.model_name,
            model_version=bundle.model_version,
            calibration_method=bundle.calibration_method,
            threshold=bundle.threshold,
            risk_band_configuration=bundle.risk_band_configuration,
            feature_names=list(FEATURE_COLUMNS),
        )

    @application.get(
        "/metrics",
        tags=["operations"],
        dependencies=[Depends(require_api_key)],
    )
    @limiter.limit(config.rate_limit)
    async def metrics(request: Request) -> Response:
        """Expose authenticated Prometheus counters and histograms."""
        body, content_type = render_metrics()
        return Response(
            content=body,
            headers={"Content-Type": content_type},
        )

    return application


app = create_app()
