"""Focused synthetic red-team tests for calibration authorization boundaries."""
from __future__ import annotations

import hashlib
import io
import time
from pathlib import Path

import jwt
import pandas as pd
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

import development.calibration_contract as calibration_contract
import development.calibration_security as security
import development.calibrate as calibration


def _signed_oidc_token(private_key, **overrides):
    now = int(time.time())
    claims = {
        "iss": security.OIDC_ISSUER,
        "aud": security.OIDC_AUDIENCE,
        "sub": security.EXPECTED_SUBJECT,
        "repository": security.EXPECTED_REPOSITORY,
        "repository_id": security.EXPECTED_REPOSITORY_ID,
        "ref": security.EXPECTED_REF,
        "ref_type": "branch",
        "ref_protected": True,
        "event_name": "workflow_dispatch",
        "environment": security.EXPECTED_ENVIRONMENT,
        "workflow_ref": security.EXPECTED_WORKFLOW_REF,
        "runner_environment": "github-hosted",
        "iat": now - 1,
        "nbf": now - 1,
        "exp": now + 120,
    }
    claims.update(overrides)
    return jwt.encode(
        claims,
        private_key,
        algorithm="RS256",
        headers={"kid": "synthetic-redteam-key"},
    )


def _stub_jwks(monkeypatch, public_key):
    class SigningKey:
        key = public_key

    class JwksClient:
        def __init__(self, _url):
            pass

        def get_signing_key_from_jwt(self, _token):
            return SigningKey()

    monkeypatch.setattr(security.jwt, "PyJWKClient", JwksClient)


@pytest.mark.parametrize(
    ("claim", "value"),
    [
        ("iss", "https://attacker.example"),
        ("aud", "untrusted-calibration-audience"),
        ("exp", int(time.time()) - 120),
        ("ref_type", "tag"),
    ],
)
def test_oidc_rejects_wrong_issuer_audience_or_expiry(monkeypatch, claim, value):
    """These JWT validation cases complement the existing signature/claim matrix."""
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    _stub_jwks(monkeypatch, private_key.public_key())
    token = _signed_oidc_token(private_key, **{claim: value})
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setattr(security, "_request_github_oidc_token", lambda: token)

    with pytest.raises(security.CalibrationAuthorizationError):
        security.verify_github_actions_runtime()


@pytest.mark.parametrize(
    "endpoint",
    [
        "http://pipelines.actions.githubusercontent.com/oidc",
        "https://attacker.example/oidc",
        "https://user@pipelines.actions.githubusercontent.com/oidc",
        "https://pipelines.actions.githubusercontent.com:444/oidc",
    ],
)
def test_oidc_request_rejects_untrusted_endpoint_without_network(
    monkeypatch,
    endpoint,
):
    monkeypatch.setenv("ACTIONS_ID_TOKEN_REQUEST_URL", endpoint)
    monkeypatch.setenv("ACTIONS_ID_TOKEN_REQUEST_TOKEN", "synthetic-bearer")
    monkeypatch.setattr(
        security.urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: pytest.fail("untrusted OIDC endpoint reached network"),
    )

    with pytest.raises(security.CalibrationAuthorizationError):
        security._request_github_oidc_token()


def test_environment_cannot_override_source_pinned_trust_digest(monkeypatch, tmp_path):
    monkeypatch.setenv("CREDITGUARD_TRUST_STORE_SHA256", "0" * 64)
    monkeypatch.setattr(security, "PROJECT_ROOT", tmp_path)
    observed = {}

    def fake_load(root, handoff_path, trust_path, expected_pin):
        observed["root"] = root
        observed["handoff_path"] = handoff_path
        observed["trust_path"] = trust_path
        observed["expected_pin"] = expected_pin
        return {
            "handoff_sha256": "a" * 64,
            "trust_store_sha256": expected_pin,
        }

    monkeypatch.setattr(
        calibration_contract,
        "_load_verified_training_handoff",
        fake_load,
    )
    verified, handoff_hash, trust_hash = security._verify_fixed_handoff()

    assert observed["expected_pin"] == security.TRUST_STORE_SHA256_PIN
    assert observed["expected_pin"] != "0" * 64
    assert handoff_hash == verified["handoff_sha256"]
    assert trust_hash == verified["trust_store_sha256"]


def test_object_new_cannot_forge_a_registered_capability():
    forged = object.__new__(security.CalibrationAuthorization)

    with pytest.raises(security.CalibrationAuthorizationError, match="verifier-issued"):
        security.require_calibration_authorization(forged)


def test_internal_calibration_worker_rejects_forged_capability_before_reading():
    forged = object.__new__(security.CalibrationAuthorization)

    with pytest.raises(security.CalibrationAuthorizationError, match="verifier-issued"):
        calibration._run_calibration_workflow_authorized(authorization=forged)


def test_artifact_bytes_are_hashed_and_consumed_as_one_snapshot(tmp_path, monkeypatch):
    """A path replacement after read cannot change the bytes passed to the parser."""
    path = tmp_path / "validation_labels.csv"
    trusted_bytes = b"row_key,target\nsynthetic-1,0\n"
    substituted_bytes = b"row_key,target\nattacker-row,1\n"
    path.write_bytes(trusted_bytes)
    trusted_digest = hashlib.sha256(trusted_bytes).hexdigest()
    real_read_bytes = Path.read_bytes
    replaced = False

    def replace_path_after_read(candidate):
        nonlocal replaced
        content = real_read_bytes(candidate)
        if candidate.resolve() == path.resolve() and not replaced:
            replaced = True
            path.write_bytes(substituted_bytes)
        return content

    monkeypatch.setattr(Path, "read_bytes", replace_path_after_read)
    snapshot = calibration._read_verified_artifact_bytes(
        path,
        trusted_digest,
        "validation_labels",
    )
    parsed = pd.read_csv(io.BytesIO(snapshot))

    assert replaced
    assert parsed["row_key"].tolist() == ["synthetic-1"]
    assert parsed["target"].tolist() == [0]
    with path.open("rb") as handle:
        assert handle.read() == substituted_bytes


def test_modified_artifact_is_rejected_before_parsing(tmp_path):
    path = tmp_path / "predictions.parquet"
    path.write_bytes(b"trusted-synthetic-artifact")
    trusted_digest = hashlib.sha256(path.read_bytes()).hexdigest()
    path.write_bytes(b"tampered-synthetic-artifact")

    with pytest.raises(calibration.CalibrationInputError, match="changed before parsing"):
        calibration._read_verified_artifact_bytes(
            path,
            trusted_digest,
            "predictions",
        )



def test_capability_rejects_caller_substituted_candidate_metadata(monkeypatch):
    signed_metadata = {
        "artifact_sha256": "a" * 64,
        "model_manifest_sha256": "b" * 64,
        "model_version": "signed-version",
    }
    verified = {
        "hashes": {"dataset_sha256": "c" * 64},
        "model_metadata": {"logistic_regression": signed_metadata},
    }
    monkeypatch.setattr(
        security,
        "_validate_github_oidc_token",
        lambda _token: {"synthetic_identity": True},
    )
    monkeypatch.setattr(
        security,
        "_verify_fixed_handoff",
        lambda: (verified, "d" * 64, "e" * 64),
    )
    capability = security._authorize_calibration_runtime(
        "synthetic-redteam-token"
    )["authorization"]
    substituted_metadata = {
        **signed_metadata,
        "model_version": "attacker-version",
    }

    with pytest.raises(
        security.CalibrationAuthorizationError,
        match="does not match the signed candidate manifest",
    ):
        security.require_calibration_authorization(
            capability,
            model_name="logistic_regression",
            model_artifact_sha256="a" * 64,
            model_manifest_sha256="b" * 64,
            model_metadata_record=substituted_metadata,
        )
