"""Protected GitHub Actions identity and calibration capability checks."""
from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
import weakref
from typing import Any

import jwt

OIDC_ISSUER = "https://token.actions.githubusercontent.com"
OIDC_JWKS_URL = f"{OIDC_ISSUER}/.well-known/jwks"
OIDC_AUDIENCE = "creditguard-calibration"
EXPECTED_REPOSITORY = "sharanyasharma8/CreditGuard"
EXPECTED_REPOSITORY_ID = "1474575693"
EXPECTED_REF = "refs/heads/main"
EXPECTED_ENVIRONMENT = "calibration-production"
EXPECTED_WORKFLOW_REF = (
    "sharanyasharma8/CreditGuard/.github/workflows/"
    "calibration-production.yml@refs/heads/main"
)
EXPECTED_SUBJECT = "repo:sharanyasharma8/CreditGuard:environment:calibration-production"

# SHA256 of the committed empty trust store. Adding an approved public key
# requires a reviewed change to both the store and this source pin.
TRUST_STORE_SHA256_PIN = (
    "48b5404cd1cc5f8898283812a2cb236fc8f6a1e249a6f4f74a625e16e2e4aa29"
)


class CalibrationAuthorizationError(RuntimeError):
    """Raised when calibration lacks verified protected execution authorization."""


class _VerifiedRuntimeContext:
    """Opaque runtime identity created only after GitHub OIDC verification."""
    __slots__ = ("claims", "__weakref__")

    def __init__(self, *_: Any, **__: Any) -> None:
        raise TypeError("Runtime context is verifier-created.")


class CalibrationAuthorization:
    """Opaque process-local capability for one verified training handoff."""
    __slots__ = ("__weakref__",)

    def __init__(self, *_: Any, **__: Any) -> None:
        raise TypeError("Calibration authorization is verifier-created.")


_VERIFIED_RUNTIME_CONTEXTS: weakref.WeakSet[_VerifiedRuntimeContext] = weakref.WeakSet()
_CALIBRATION_AUTHORIZATIONS: weakref.WeakKeyDictionary[
    CalibrationAuthorization, dict[str, Any]
] = weakref.WeakKeyDictionary()


def _request_github_oidc_token() -> str:
    """Request an audience-bound ID token from the GitHub Actions runner."""
    endpoint = os.environ.get("ACTIONS_ID_TOKEN_REQUEST_URL", "")
    bearer = os.environ.get("ACTIONS_ID_TOKEN_REQUEST_TOKEN", "")
    parsed = urllib.parse.urlsplit(endpoint)
    if (
        not endpoint or not bearer or parsed.scheme != "https"
        or parsed.hostname != "pipelines.actions.githubusercontent.com"
        or parsed.username or parsed.password or parsed.port not in (None, 443)
    ):
        raise CalibrationAuthorizationError(
            "GitHub Actions OIDC endpoint is unavailable; local execution is not authorized."
        )
    query = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
    query.append(("audience", OIDC_AUDIENCE))
    request_url = urllib.parse.urlunsplit(
        (parsed.scheme, parsed.netloc, parsed.path, urllib.parse.urlencode(query), "")
    )
    request = urllib.request.Request(
        request_url,
        headers={"Authorization": f"bearer {bearer}", "Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception as error:
        raise CalibrationAuthorizationError(
            "Unable to obtain a GitHub-issued OIDC identity token."
        ) from error
    token = payload.get("value") if isinstance(payload, dict) else None
    if not isinstance(token, str) or not token:
        raise CalibrationAuthorizationError("GitHub OIDC response did not contain a token.")
    return token


def _validate_github_oidc_token(token: str) -> _VerifiedRuntimeContext:
    """Verify JWT signature and bind it to the exact repository/workflow."""
    try:
        key = jwt.PyJWKClient(OIDC_JWKS_URL).get_signing_key_from_jwt(token).key
        claims = jwt.decode(
            token, key, algorithms=["RS256"], audience=OIDC_AUDIENCE,
            issuer=OIDC_ISSUER,
            options={"require": ["iss", "aud", "exp", "iat", "nbf", "sub"]},
        )
    except Exception as error:
        raise CalibrationAuthorizationError(
            "GitHub OIDC token signature, issuer, audience or lifetime verification failed."
        ) from error
    expected = {
        "iss": OIDC_ISSUER,
        "sub": EXPECTED_SUBJECT,
        "repository": EXPECTED_REPOSITORY,
        "repository_id": EXPECTED_REPOSITORY_ID,
        "ref": EXPECTED_REF,
        "ref_type": "branch",
        "ref_protected": "true",
        "event_name": "workflow_dispatch",
        "environment": EXPECTED_ENVIRONMENT,
        "workflow_ref": EXPECTED_WORKFLOW_REF,
        "runner_environment": "github-hosted",
    }
    wrong = [name for name, value in expected.items() if str(claims.get(name, "")) != value]
    if wrong:
        raise CalibrationAuthorizationError(
            "GitHub OIDC identity is not from the protected CreditGuard calibration workflow: "
            + ", ".join(wrong)
        )
    context = object.__new__(_VerifiedRuntimeContext)
    object.__setattr__(context, "claims", dict(claims))
    _VERIFIED_RUNTIME_CONTEXTS.add(context)
    return context


def verify_github_actions_runtime() -> _VerifiedRuntimeContext:
    """Require GitHub's signed identity token for the protected production workflow."""
    if os.environ.get("GITHUB_ACTIONS", "").lower() != "true":
        raise CalibrationAuthorizationError(
            "Real calibration is disabled outside the protected GitHub Actions environment."
        )
    return _validate_github_oidc_token(_request_github_oidc_token())


def _issue_calibration_authorization(
    runtime_context: _VerifiedRuntimeContext,
    handoff_sha256: str,
    trust_store_sha256: str,
) -> CalibrationAuthorization:
    """Mint the process-local capability after runtime and handoff verification."""
    if runtime_context not in _VERIFIED_RUNTIME_CONTEXTS:
        raise CalibrationAuthorizationError(
            "Unverified runtime context cannot authorize calibration."
        )
    for label, value in (("handoff", handoff_sha256), ("trust store", trust_store_sha256)):
        if (
            not isinstance(value, str) or len(value) != 64
            or any(c not in "0123456789abcdef" for c in value)
        ):
            raise CalibrationAuthorizationError(f"Verified {label} digest is invalid.")
    capability = object.__new__(CalibrationAuthorization)
    _CALIBRATION_AUTHORIZATIONS[capability] = {
        "runtime_context": runtime_context,
        "handoff_sha256": handoff_sha256,
        "trust_store_sha256": trust_store_sha256,
    }
    return capability


def require_calibration_authorization(
    authorization: CalibrationAuthorization | None,
) -> dict[str, Any]:
    """Reject caller-created capabilities and unregistered runtime contexts."""
    try:
        record = _CALIBRATION_AUTHORIZATIONS[authorization]  # type: ignore[index]
    except (KeyError, TypeError):
        raise CalibrationAuthorizationError(
            "Calibration requires verifier-issued authorization from the protected artifact runner."
        ) from None
    if record["runtime_context"] not in _VERIFIED_RUNTIME_CONTEXTS:
        raise CalibrationAuthorizationError(
            "The verified GitHub runtime context is no longer valid."
        )
    return record
