"""Synthetic tests for the protected calibration security boundary."""
from __future__ import annotations

import hashlib
import time

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

import development.calibration_contract as calibration_contract
import development.calibration_security as security
from development.calibrate import PlattCalibrator, calibration_metrics, threshold_cost_table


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
        "ref_protected": "true",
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
        claims, private_key, algorithm="RS256", headers={"kid": "synthetic-test-key"}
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


def test_expected_subject_uses_repository_immutable_ids():
    assert security.EXPECTED_SUBJECT == (
        "repo:sharanyasharma8@148067297/CreditGuard@1474575693:"
        "environment:calibration-production"
    )


def test_boolean_ref_protected_claim_is_accepted(monkeypatch):
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    _stub_jwks(monkeypatch, private_key.public_key())
    token = _signed_oidc_token(private_key, ref_protected=True)
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setattr(
        security, "_request_github_oidc_token", lambda: token
    )
    assert security.verify_github_actions_runtime() == token


def test_signed_synthetic_oidc_token_mints_capability(monkeypatch):
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    _stub_jwks(monkeypatch, private_key.public_key())
    token = _signed_oidc_token(private_key)
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setattr(security, "_request_github_oidc_token", lambda: token)
    verified_token = security.verify_github_actions_runtime()
    artifacts = {
        "dataset_sha256": "c" * 64,
        "training_split_sha256": "d" * 64,
    }
    models = {
        "candidate": {
            "artifact_sha256": "e" * 64,
            "model_manifest_sha256": "f" * 64,
        }
    }
    verified = {
        "hashes": artifacts,
        "model_metadata": {
            "candidate": {
                "artifact_sha256": "e" * 64,
                "model_manifest_sha256": "f" * 64,
            }
        },
    }
    monkeypatch.setattr(
        security, "_verify_fixed_handoff", lambda: (verified, "a" * 64, "b" * 64)
    )
    capability = security._authorize_calibration_runtime(verified_token)["authorization"]
    record = security.require_calibration_authorization(
        capability, artifact_hashes=artifacts, model_hashes=models
    )
    assert record["handoff_sha256"] == "a" * 64
    record["verified_handoff"]["hashes"]["dataset_sha256"] = "0" * 64
    fresh_record = security.require_calibration_authorization(capability)
    assert fresh_record["verified_handoff"]["hashes"]["dataset_sha256"] == "c" * 64
    with pytest.raises(security.CalibrationAuthorizationError, match="do not match"):
        security.require_calibration_authorization(
            capability, artifact_hashes={"dataset_sha256": "0" * 64}
        )
    with pytest.raises(security.CalibrationAuthorizationError, match="does not match"):
        security.require_calibration_authorization(
            capability,
            model_name="candidate",
            model_artifact_sha256="0" * 64,
            model_manifest_sha256="f" * 64,
        )
    assert not hasattr(security, "_CALIBRATION_AUTHORIZATIONS")
    assert not hasattr(security, "_VERIFIED_RUNTIME_CONTEXTS")


@pytest.mark.parametrize(
    "claim",
    [
        {"repository": "attacker/Other"},
        {"repository_id": "1"},
        {"ref": "refs/heads/feature"},
        {"ref_protected": "false"},
        {"event_name": "pull_request"},
        {"environment": "unprotected"},
        {
            "workflow_ref":
                "attacker/Other/.github/workflows/calibration-production.yml@refs/heads/main"
        },
        {"runner_environment": "self-hosted"},
        {"sub": "repo:attacker/Other:environment:calibration-production"},
    ],
)
def test_untrusted_repository_or_workflow_claim_is_rejected(monkeypatch, claim):
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    _stub_jwks(monkeypatch, private_key.public_key())
    token = _signed_oidc_token(private_key, **claim)
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setattr(security, "_request_github_oidc_token", lambda: token)
    with pytest.raises(security.CalibrationAuthorizationError, match="not from the protected"):
        security.verify_github_actions_runtime()


def test_invalid_oidc_signature_is_rejected(monkeypatch):
    trusted = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    attacker = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    _stub_jwks(monkeypatch, trusted.public_key())
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setattr(
        security, "_request_github_oidc_token", lambda: _signed_oidc_token(attacker)
    )
    with pytest.raises(security.CalibrationAuthorizationError, match="signature"):
        security.verify_github_actions_runtime()


def test_malformed_oidc_token_is_rejected(monkeypatch):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    _stub_jwks(monkeypatch, key.public_key())
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setattr(security, "_request_github_oidc_token", lambda: "not-a-jwt")
    with pytest.raises(security.CalibrationAuthorizationError, match="signature"):
        security.verify_github_actions_runtime()


def test_local_runtime_without_oidc_is_rejected(monkeypatch):
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.delenv("ACTIONS_ID_TOKEN_REQUEST_URL", raising=False)
    monkeypatch.delenv("ACTIONS_ID_TOKEN_REQUEST_TOKEN", raising=False)
    with pytest.raises(security.CalibrationAuthorizationError, match="outside the protected"):
        security.verify_github_actions_runtime()


def test_missing_protected_oidc_configuration_fails_closed(monkeypatch):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.delenv("ACTIONS_ID_TOKEN_REQUEST_URL", raising=False)
    monkeypatch.delenv("ACTIONS_ID_TOKEN_REQUEST_TOKEN", raising=False)
    with pytest.raises(
        security.CalibrationAuthorizationError,
        match="endpoint is unavailable",
    ):
        security.verify_github_actions_runtime()


def test_callers_cannot_construct_or_forge_authorization(monkeypatch):
    with pytest.raises(TypeError, match="verifier-created"):
        security.CalibrationAuthorization()
    with pytest.raises(security.CalibrationAuthorizationError, match="verifier-issued"):
        security.require_calibration_authorization(object())
    with pytest.raises(security.CalibrationAuthorizationError, match="signature"):
        security._authorize_calibration_runtime("not-a-jwt")


def test_public_statistical_helpers_reject_raw_inputs_without_capability():
    labels = [0, 1, 0, 1]
    probabilities = [0.1, 0.8, 0.3, 0.7]
    with pytest.raises(security.CalibrationAuthorizationError, match="verifier-issued"):
        PlattCalibrator().fit(probabilities, labels)
    with pytest.raises(security.CalibrationAuthorizationError, match="verifier-issued"):
        calibration_metrics(labels, probabilities)
    with pytest.raises(security.CalibrationAuthorizationError, match="verifier-issued"):
        threshold_cost_table(labels, probabilities)


def test_public_loader_does_not_accept_caller_selected_trust_root_or_paths():
    with pytest.raises(TypeError):
        calibration_contract.load_verified_training_handoff("caller-root")
    with pytest.raises(TypeError):
        calibration_contract.load_verified_training_handoff(
            project_root="caller-root", trusted_keys_path="caller-keys.json"
        )


def test_source_pin_matches_checked_in_empty_trust_store():
    path = calibration_contract.PROJECT_ROOT / calibration_contract.TRUSTED_KEYS_RELATIVE_PATH
    assert hashlib.sha256(path.read_bytes()).hexdigest() == security.TRUST_STORE_SHA256_PIN
