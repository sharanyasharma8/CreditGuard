"""Protected GitHub Actions identity and signed-handoff authorization."""
from __future__ import annotations

import copy
import json
import os
import urllib.parse
import urllib.request
import weakref
from collections.abc import Mapping
from pathlib import Path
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
EXPECTED_SUBJECT = (
    "repo:sharanyasharma8@148067297/CreditGuard@1474575693:"
    "environment:calibration-production"
)

# The source pin is reviewed together with owner-approved trust-store updates.
TRUST_STORE_SHA256_PIN = (
    "48b5404cd1cc5f8898283812a2cb236fc8f6a1e249a6f4f74a625e16e2e4aa29"
)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
HANDOFF_RELATIVE_PATH = Path("artifacts/handoff/training_handoff.json")
TRUSTED_KEYS_RELATIVE_PATH = Path("config/trusted_supervisor_keys.json")


class CalibrationAuthorizationError(RuntimeError):
    """Raised when calibration lacks verified protected execution authorization."""


class CalibrationAuthorization:
    """Opaque process-local capability for one signed training handoff."""

    __slots__ = ("__weakref__",)

    def __init__(self, *_: Any, **__: Any) -> None:
        raise TypeError("Calibration authorization is verifier-created.")


def _request_github_oidc_token() -> str:
    """Request an audience-bound identity token from the GitHub Actions runner."""
    endpoint = os.environ.get("ACTIONS_ID_TOKEN_REQUEST_URL", "")
    bearer = os.environ.get("ACTIONS_ID_TOKEN_REQUEST_TOKEN", "")
    parsed = urllib.parse.urlsplit(endpoint)
    if (
        not endpoint
        or not bearer
        or parsed.scheme != "https"
        or parsed.hostname != "pipelines.actions.githubusercontent.com"
        or parsed.username
        or parsed.password
        or parsed.port not in (None, 443)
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


def _validate_github_oidc_token(token: str) -> dict[str, Any]:
    """Verify JWT signature and bind it to the exact protected repository/workflow."""
    try:
        key = jwt.PyJWKClient(OIDC_JWKS_URL).get_signing_key_from_jwt(token).key
        claims = jwt.decode(
            token,
            key,
            algorithms=["RS256"],
            audience=OIDC_AUDIENCE,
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
    mismatches = []
    for name, value in expected.items():
        actual = claims.get(name, "")
        if name == "ref_protected":
            valid = actual is True or (
                isinstance(actual, str) and actual.lower() == "true"
            )
        else:
            valid = str(actual) == value
        if not valid:
            mismatches.append(name)
    if mismatches:
        raise CalibrationAuthorizationError(
            "GitHub OIDC identity is not from the protected CreditGuard calibration workflow: "
            + ", ".join(mismatches)
        )
    return dict(claims)


def verify_github_actions_runtime() -> str:
    """Return a verified GitHub OIDC token only from the protected workflow."""
    if os.environ.get("GITHUB_ACTIONS", "").lower() != "true":
        raise CalibrationAuthorizationError(
            "Real calibration is disabled outside the protected GitHub Actions environment."
        )
    token = _request_github_oidc_token()
    _validate_github_oidc_token(token)
    return token


def _verify_fixed_handoff() -> tuple[dict[str, Any], str, str]:
    """Reopen and cryptographically verify the fixed production handoff and trust root."""
    from development.calibration_contract import _load_verified_training_handoff

    root = PROJECT_ROOT.resolve()
    handoff_path = (root / HANDOFF_RELATIVE_PATH).resolve()
    trust_path = (root / TRUSTED_KEYS_RELATIVE_PATH).resolve()
    verified = _load_verified_training_handoff(
        root,
        handoff_path,
        trust_path,
        TRUST_STORE_SHA256_PIN,
    )
    # These digests are computed from the same bytes that were parsed and
    # cryptographically verified, not by reopening either file path.
    return verified, verified["handoff_sha256"], verified["trust_store_sha256"]


def _validated_digest_map(values: Mapping[str, Any], label: str) -> dict[str, str]:
    if not isinstance(values, Mapping) or not values:
        raise CalibrationAuthorizationError(f"Verified {label} digest map is missing.")
    result: dict[str, str] = {}
    for name, digest in values.items():
        if (
            not isinstance(name, str)
            or not name
            or not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise CalibrationAuthorizationError(f"Verified {label} digest map is malformed.")
        result[name] = digest
    return result


def _build_authorization_api():
    """Keep the capability registry private to this module closure."""
    issued: weakref.WeakKeyDictionary[CalibrationAuthorization, dict[str, Any]] = (
        weakref.WeakKeyDictionary()
    )

    def authorize(oidc_token: str) -> dict[str, Any]:
        # The caller cannot supply a status, trust-root path, pin, handoff
        # digest, artifact hash or model metadata. All are independently loaded.
        claims = _validate_github_oidc_token(oidc_token)
        verified, handoff_sha256, trust_store_sha256 = _verify_fixed_handoff()
        artifact_hashes = _validated_digest_map(verified["hashes"], "artifact")
        model_hashes = {
            name: _validated_digest_map(
                {
                    "artifact_sha256": metadata["artifact_sha256"],
                    "model_manifest_sha256": metadata["model_manifest_sha256"],
                },
                name,
            )
            for name, metadata in verified["model_metadata"].items()
        }
        capability = object.__new__(CalibrationAuthorization)
        verified_snapshot = copy.deepcopy(verified)
        issued[capability] = {
            "claims": claims,
            "handoff_sha256": handoff_sha256,
            "trust_store_sha256": trust_store_sha256,
            "artifact_hashes": artifact_hashes,
            "model_hashes": model_hashes,
            "verified_handoff": verified_snapshot,
            "project_root": PROJECT_ROOT.resolve(),
        }
        verified["authorization"] = capability
        verified["project_root"] = PROJECT_ROOT.resolve()
        return verified

    def require(
        authorization: CalibrationAuthorization | None,
        *,
        artifact_hashes: Mapping[str, Any] | None = None,
        model_hashes: Mapping[str, Mapping[str, Any]] | None = None,
        model_name: str | None = None,
        model_artifact_sha256: str | None = None,
        model_manifest_sha256: str | None = None,
        model_metadata_record: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        try:
            record = issued[authorization]  # type: ignore[index]
        except (KeyError, TypeError):
            raise CalibrationAuthorizationError(
                "Calibration requires verifier-issued authorization from the "
                "protected artifact runner."
            ) from None

        if artifact_hashes is not None:
            requested = _validated_digest_map(artifact_hashes, "requested artifact")
            if requested != record["artifact_hashes"]:
                raise CalibrationAuthorizationError(
                    "Calculation inputs do not match the signed handoff artifact checksums."
                )
        if model_hashes is not None:
            requested_models = {
                name: _validated_digest_map(values, f"requested {name}")
                for name, values in model_hashes.items()
            }
            if requested_models != record["model_hashes"]:
                raise CalibrationAuthorizationError(
                    "Candidate model inputs do not match the signed handoff checksums."
                )
        if model_name is not None:
            expected = record["model_hashes"].get(model_name)
            if (
                expected is None
                or expected.get("artifact_sha256") != model_artifact_sha256
                or expected.get("model_manifest_sha256") != model_manifest_sha256
            ):
                raise CalibrationAuthorizationError(
                    "Persistence model does not match the signed handoff candidate."
                )
            signed_record = record["verified_handoff"]["model_metadata"].get(model_name)
            if (
                model_metadata_record is None
                or not isinstance(model_metadata_record, Mapping)
                or dict(model_metadata_record) != signed_record
            ):
                raise CalibrationAuthorizationError(
                    "Persistence metadata does not match the signed candidate manifest."
                )
        elif model_metadata_record is not None:
            raise CalibrationAuthorizationError(
                "A persistence metadata record requires a signed candidate name."
            )
        return copy.deepcopy(record)

    return authorize, require


_authorize_calibration_runtime, require_calibration_authorization = (
    _build_authorization_api()
)
