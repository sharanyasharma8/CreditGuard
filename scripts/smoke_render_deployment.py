"""Smoke-check a deployed CreditGuard Render API without exposing secrets."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


class DeploymentSmokeError(RuntimeError):
    """Raised when deployed service endpoints fail the smoke contract."""


def _get(
    url: str,
    *,
    api_key: str | None = None,
    timeout_seconds: float = 10.0,
) -> tuple[int, str]:
    headers = {"Accept": "application/json"}
    if api_key:
        headers["X-API-Key"] = api_key
    request = Request(url, headers=headers, method="GET")
    try:
        with urlopen(request, timeout=timeout_seconds) as response:
            return response.status, response.read(1_000_000).decode("utf-8", errors="replace")
    except HTTPError as error:
        return error.code, error.read(1_000_000).decode("utf-8", errors="replace")
    except URLError as error:
        raise DeploymentSmokeError(f"Request failed for {url}: {error.reason}") from error


def smoke_render_deployment(
    base_url: str,
    *,
    api_key: str | None = None,
    require_ready: bool = False,
    allow_insecure_local: bool = False,
) -> dict[str, Any]:
    """Verify liveness, OpenAPI docs and fail-closed model readiness."""
    base = base_url.strip().rstrip("/")
    parsed = urlsplit(base)
    local_http = (
        allow_insecure_local
        and parsed.scheme == "http"
        and parsed.hostname in {"127.0.0.1", "localhost", "::1"}
    )
    if parsed.scheme != "https" and not local_http:
        raise DeploymentSmokeError("RENDER_API_URL must use HTTPS.")

    health_status, health_body = _get(f"{base}/health")
    if health_status != 200:
        raise DeploymentSmokeError(f"/health returned HTTP {health_status}.")
    try:
        health = json.loads(health_body)
    except json.JSONDecodeError as error:
        raise DeploymentSmokeError("/health did not return valid JSON.") from error
    if health.get("status") != "ok":
        raise DeploymentSmokeError("/health response did not declare status=ok.")

    docs_status, _ = _get(f"{base}/docs")
    if docs_status != 200:
        raise DeploymentSmokeError(f"/docs returned HTTP {docs_status}.")

    ready_status, ready_body = _get(f"{base}/ready")
    if ready_status not in {200, 503}:
        raise DeploymentSmokeError(f"/ready returned unexpected HTTP {ready_status}.")
    if require_ready and ready_status != 200:
        raise DeploymentSmokeError(
            "/ready is not HTTP 200 but RENDER_REQUIRE_READY is enabled. "
            "Check the approved model bundle, calibration manifest and risk-band configuration."
        )

    model_info_checked = False
    if ready_status == 200:
        if not api_key:
            raise DeploymentSmokeError(
                "The API reports ready but RENDER_API_KEY is missing; authenticated metadata "
                "could not be verified."
            )
        info_status, _ = _get(f"{base}/v1/model/info", api_key=api_key)
        if info_status != 200:
            raise DeploymentSmokeError(
                f"Authenticated /v1/model/info returned HTTP {info_status}."
            )
        model_info_checked = True

    return {
        "health": "passed",
        "docs": "passed",
        "ready_http_status": ready_status,
        "model_ready": ready_status == 200,
        "model_info_checked": model_info_checked,
        "deployment_mode": "ready" if ready_status == 200 else "deployed_not_ready",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=os.getenv("RENDER_API_URL", ""))
    parser.add_argument(
        "--api-key-env",
        default="RENDER_API_KEY",
        help="Environment variable containing the API key (the value is never printed).",
    )
    parser.add_argument(
        "--require-ready",
        action="store_true",
        default=os.getenv("RENDER_REQUIRE_READY", "").strip().lower() in {"1", "true", "yes"},
    )
    args = parser.parse_args(argv)
    if not args.base_url:
        parser.error("Set --base-url or RENDER_API_URL.")

    api_key = os.getenv(args.api_key_env, "").strip() or None
    try:
        result = smoke_render_deployment(
            args.base_url,
            api_key=api_key,
            require_ready=args.require_ready,
        )
    except DeploymentSmokeError as error:
        print(f"Render deployment smoke test failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    if not result["model_ready"]:
        print(
            "Liveness and API documentation are deployed; predictions remain blocked "
            "until a verified, approved model bundle is configured."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
