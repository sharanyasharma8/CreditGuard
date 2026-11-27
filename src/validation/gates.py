"""Fail-closed, one-time final test authorization gate.

The supervisor approval is an HMAC-signed record bound to the exact frozen
champion, calibrator, model manifest, threshold and registered criteria.
The HMAC key is provisioned outside the repository in a supervisor-controlled
environment variable. This module never opens final test data.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import json
import os
import pathlib
import typing


AUTHORIZATION_KEY_ENV = "CREDITGUARD_SUPERVISOR_AUTH_KEY"
AUTHORIZATION_FIELDS = {
    "project",
    "authorization_id",
    "approved_by",
    "authorized_at",
    "expires_at",
    "champion_name",
    "threshold",
    "criteria_sha256",
    "freeze_manifest_sha256",
}
PROJECT_NAME = "creditguard"


class TestEvaluationBlocked(RuntimeError):
    """Raised when final test evaluation has not been explicitly authorized."""


def sha256_file(path: str | pathlib.Path) -> str:
    """Calculate SHA256 without loading the whole file into memory."""
    digest = hashlib.sha256()
    with pathlib.Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_payload(record: dict[str, typing.typing.Any]) -> bytes:
    unsigned = {key: value for key, value in record.items() if key != "signature_hmac_sha256"}
    return json.dumps(
        unsigned,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def _parse_aware_datetime(value: typing.Any, field: str) -> dt.datetime:
    if not isinstance(value, str) or not value.strip():
        raise TestEvaluationBlocked(f"Supervisor authorization {field} is missing.")
    try:
        parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise TestEvaluationBlocked(
            f"Supervisor authorization {field} must be an ISO-8601 timestamp."
        ) from error
    if parsed.tzinfo is None:
        raise TestEvaluationBlocked(
            f"Supervisor authorization {field} must include a timezone."
        )
    return parsed.astimezone(dt.timezone.utc)


def _verify_supervisor_record(
    authorization_file: pathlib.Path,
    *,
    criteria_hash: str,
    freeze_hash: str,
    champion_name: str,
    threshold: float,
) -> dict[str, typing.typing.Any]:
    if not authorization_file.is_file():
        raise TestEvaluationBlocked("Signed supervisor authorization file is missing.")
    try:
        record = json.loads(authorization_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise TestEvaluationBlocked(
            "Supervisor authorization file is not valid readable JSON."
        ) from error
    if not isinstance(record, dict):
        raise TestEvaluationBlocked("Supervisor authorization must be a JSON object.")
    missing = sorted(AUTHORIZATION_FIELDS - set(record))
    if missing:
        raise TestEvaluationBlocked(
            f"Supervisor authorization is missing fields: {', '.join(missing)}."
        )
    if record.get("project") != PROJECT_NAME:
        raise TestEvaluationBlocked("Supervisor authorization project does not match CreditGuard.")
    for field in ("authorization_id", "approved_by"):
        if not isinstance(record.get(field), str) or not record[field].strip():
            raise TestEvaluationBlocked(
                f"Supervisor authorization {field} must be a non-empty string."
            )
    if record.get("champion_name") != champion_name:
        raise TestEvaluationBlocked(
            "Supervisor authorization champion does not match the frozen champion."
        )
    try:
        authorized_threshold = float(record.get("threshold"))
    except (TypeError, ValueError) as error:
        raise TestEvaluationBlocked(
            "Supervisor authorization threshold is invalid."
        ) from error
    if authorized_threshold != threshold:
        raise TestEvaluationBlocked(
            "Supervisor authorization threshold does not match the frozen threshold."
        )
    if record.get("criteria_sha256") != criteria_hash:
        raise TestEvaluationBlocked(
            "Supervisor authorization criteria hash does not match registered criteria."
        )
    if record.get("freeze_manifest_sha256") != freeze_hash:
        raise TestEvaluationBlocked(
            "Supervisor authorization freeze hash does not match the freeze manifest."
        )

    authorized_at = _parse_aware_datetime(record.get("authorized_at"), "authorized_at")
    expires_at = _parse_aware_datetime(record.get("expires_at"), "expires_at")
    now = dt.datetime.now(dt.timezone.utc)
    if expires_at <= now:
        raise TestEvaluationBlocked("Supervisor authorization has expired.")
    if authorized_at > now:
        raise TestEvaluationBlocked("Supervisor authorization timestamp is in the future.")
    if expires_at <= authorized_at:
        raise TestEvaluationBlocked("Supervisor authorization expiry is not after approval.")

    signature = record.get("signature_hmac_sha256")
    if not isinstance(signature, str) or len(signature) != 64:
        raise TestEvaluationBlocked("Supervisor authorization signature is missing or malformed.")
    key = os.environ.get(AUTHORIZATION_KEY_ENV)
    if not key or len(key.encode("utf-8")) < 32:
        raise TestEvaluationBlocked(
            f"Supervisor authorization key is not provisioned ({AUTHORIZATION_KEY_ENV})."
        )
    expected_signature = hmac.new(
        key.encode("utf-8"),
        _canonical_payload(record),
        hashlib.sha256,
    ).hexdigest()
    if not hmac.compare_digest(signature, expected_signature):
        raise TestEvaluationBlocked("Supervisor authorization signature is invalid.")
    return {
        "authorization_id": record["authorization_id"],
        "approved_by": record["approved_by"],
        "authorized_at": record["authorized_at"],
        "expires_at": record["expires_at"],
        "authorization_sha256": sha256_file(authorization_file),
    }


def authorize_final_test_evaluation(
    criteria_path: str | pathlib.Path,
    freeze_manifest_path: str | pathlib.Path,
    *,
    authorization_path: str | pathlib.Path,
    consume_authorization: bool = True,
) -> dict[str, typing.typing.Any]:
    """Verify signed supervisor approval and optionally consume it exactly once.

    A read-only preflight uses consume_authorization=False. The approved final
    evaluator must use the default True immediately before opening test data.
    No test-set file is read by this gate.
    """
    criteria_file = pathlib.Path(criteria_path)
    freeze_file = pathlib.Path(freeze_manifest_path)
    authorization_file = pathlib.Path(authorization_path)
    if not criteria_file.is_file() or not freeze_file.is_file():
        raise TestEvaluationBlocked("Criteria file or champion freeze manifest is missing.")
    try:
        import yaml
    except ImportError as error:
        raise TestEvaluationBlocked("PyYAML is required to verify registered criteria.") from error
    try:
        criteria = yaml.safe_load(criteria_file.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as error:
        raise TestEvaluationBlocked("Registered criteria file cannot be parsed.") from error
    if not isinstance(criteria, dict) or criteria.get("status") != "registered":
        raise TestEvaluationBlocked("Validation acceptance criteria are not registered.")

    acceptance = criteria.get("acceptance", {})
    required_criteria = (
        "minimum_test_roc_auc",
        "maximum_train_test_auc_gap",
        "maximum_subgroup_tpr_gap",
    )
    unresolved = [
        name for name in required_criteria
        if not isinstance(acceptance, dict) or acceptance.get(name) is None
    ]
    if unresolved:
        raise TestEvaluationBlocked(
            f"Acceptance thresholds remain unresolved: {', '.join(unresolved)}."
        )

    try:
        manifest = json.loads(freeze_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise TestEvaluationBlocked(
            "Champion freeze manifest is not valid readable JSON."
        ) from error
    if not isinstance(manifest, dict):
        raise TestEvaluationBlocked("Champion freeze manifest must be a JSON object.")
    if manifest.get("champion_frozen") is not True:
        raise TestEvaluationBlocked("Champion has not been marked frozen.")
    if manifest.get("test_evaluation_consumed") is True:
        raise TestEvaluationBlocked("The one-time final test evaluation has already been consumed.")

    champion_name = manifest.get("champion_name")
    if not isinstance(champion_name, str) or not champion_name.strip():
        raise TestEvaluationBlocked("Freeze manifest has no champion name.")
    for name in ("champion_artifact", "calibrator_artifact", "model_manifest"):
        entry = manifest.get(name)
        if not isinstance(entry, dict):
            raise TestEvaluationBlocked(f"Freeze manifest is missing {name}.")
        raw_path = entry.get("path")
        expected = str(entry.get("sha256", ""))
        if not isinstance(raw_path, str) or not raw_path.strip() or len(expected) != 64:
            raise TestEvaluationBlocked(f"Frozen {name} path or checksum is missing.")
        artifact_path = pathlib.Path(raw_path)
        if not artifact_path.is_absolute():
            artifact_path = freeze_file.parent / artifact_path
        if not artifact_path.is_file():
            raise TestEvaluationBlocked(f"Frozen {name} file is missing.")
        if sha256_file(artifact_path) != expected:
            raise TestEvaluationBlocked(f"Frozen {name} checksum no longer matches.")

    try:
        threshold = float(manifest.get("threshold", 0))
    except (TypeError, ValueError) as error:
        raise TestEvaluationBlocked("Frozen operating threshold is invalid.") from error
    if not 0 < threshold < 1:
        raise TestEvaluationBlocked("Frozen operating threshold must be in (0, 1).")

    criteria_hash = sha256_file(criteria_file)
    if manifest.get("criteria_sha256") != criteria_hash:
        raise TestEvaluationBlocked(
            "Freeze manifest criteria hash does not match registered criteria."
        )
    freeze_hash = sha256_file(freeze_file)
    authorization = _verify_supervisor_record(
        authorization_file,
        criteria_hash=criteria_hash,
        freeze_hash=freeze_hash,
        champion_name=champion_name,
        threshold=threshold,
    )

    marker = freeze_file.with_suffix(f"{freeze_file.suffix}.consumed")
    if marker.exists():
        raise TestEvaluationBlocked(
            "The one-time final test evaluation gate has already been consumed."
        )
    if consume_authorization:
        marker_payload = json.dumps(
            {
                "freeze_manifest_sha256": freeze_hash,
                "criteria_sha256": criteria_hash,
                "authorization_sha256": authorization["authorization_sha256"],
                "authorization_id": authorization["authorization_id"],
                "approved_by": authorization["approved_by"],
                "champion_name": champion_name,
                "threshold": threshold,
                "consumed_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            },
            sort_keys=True,
        )
        try:
            with marker.open("x", encoding="utf-8") as handle:
                handle.write(marker_payload + "\n")
        except FileExistsError as error:
            raise TestEvaluationBlocked(
                "The one-time final test evaluation gate has already been consumed."
            ) from error
    return {
        "authorized": True,
        "champion": champion_name,
        "threshold": threshold,
        "criteria_sha256": criteria_hash,
        "freeze_manifest_sha256": freeze_hash,
        "authorization_id": authorization["authorization_id"],
        "approved_by": authorization["approved_by"],
        "authorization_consumed": consume_authorization,
        "consumed_marker": str(marker),
    }
