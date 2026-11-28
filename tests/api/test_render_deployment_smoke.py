"""Tests for the Render deployment smoke-check contract."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

from scripts.smoke_render_deployment import (
    DeploymentSmokeError,
    smoke_render_deployment,
)


class _Handler(BaseHTTPRequestHandler):
    ready_status = 503
    api_key = "test-only-secret"

    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            body = b'{"status":"ok"}'
        elif self.path == "/docs":
            self.send_response(200)
            body = b"<!doctype html><title>CreditGuard API</title>"
        elif self.path == "/ready":
            self.send_response(self.ready_status)
            body = (
                b'{"status":"ready"}'
                if self.ready_status == 200
                else b'{"detail":"not ready"}'
            )
        elif self.path == "/v1/model/info":
            if self.headers.get("X-API-Key") == self.api_key:
                self.send_response(200)
                body = b'{"model_name":"random_forest"}'
            else:
                self.send_response(401)
                body = b'{"detail":"unauthorized"}'
        else:
            self.send_response(404)
            body = b"not found"
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, _format, *_args):
        return


@pytest.fixture
def api_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


def test_not_ready_deployment_passes_liveness_and_docs_but_reports_blocked_model(api_server):
    result = smoke_render_deployment(
        api_server,
        require_ready=False,
        allow_insecure_local=True,
    )
    assert result == {
        "health": "passed",
        "docs": "passed",
        "ready_http_status": 503,
        "model_ready": False,
        "model_info_checked": False,
        "deployment_mode": "deployed_not_ready",
    }


def test_require_ready_rejects_a_503_model(api_server):
    with pytest.raises(DeploymentSmokeError, match="not HTTP 200"):
        smoke_render_deployment(
            api_server,
            require_ready=True,
            allow_insecure_local=True,
        )


def test_ready_deployment_requires_authenticated_model_info(api_server):
    _Handler.ready_status = 200
    try:
        with pytest.raises(DeploymentSmokeError, match="RENDER_API_KEY is missing"):
            smoke_render_deployment(
                api_server,
                require_ready=True,
                allow_insecure_local=True,
            )
        result = smoke_render_deployment(
            api_server,
            api_key=_Handler.api_key,
            require_ready=True,
            allow_insecure_local=True,
        )
        assert result["deployment_mode"] == "ready"
        assert result["model_info_checked"] is True
    finally:
        _Handler.ready_status = 503


def test_http_scheme_is_required():
    with pytest.raises(DeploymentSmokeError, match="HTTPS"):
        smoke_render_deployment("http://creditguard-api.onrender.com")
