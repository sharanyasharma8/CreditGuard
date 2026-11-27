"""Synthetic tests for the signed, fail-closed final evaluation gate."""
from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import json
import pathlib
import sys
import types

import pytest

from validation.gates import (
    AUTHORIZATION_KEY_ENV,
    authorize_final_test_evaluation,
)
from validation.gates import (
    TestEvaluationBlocked as EvaluationBlocked,
)


SYNTHETIC_KEY = "synthetic-only-supervisor-key-for-unit-tests-2026"


def _sha(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sign(record: dict, key: str = SYNTHETIC_KEY) -> dict:
    unsigned = {name: value for name, value in record.items() if name != "signature_hmac_sha256"}
    payload = json.dumps(
        unsigned, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return {
        **unsigned,
        "signature_hmac_sha256": hmac.new(
            key.encode("utf-8"), payload, hashlib.sha256
        ).hexdigest(),
    }


def _criteria_and_freeze(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    unresolved: bool = False,
) -> tuple[pathlib.Path, pathlib.Path, dict]:
    criteria = tmp_path / "criteria.yaml"
    criteria.write_text("synthetic criteria fixture", encoding="utf-8")
    parsed = {
        "status": "registered",
        "acceptance": {
            "minimum_test_roc_auc": None if unresolved else 0.7,
            "maximum_train_test_auc_gap": None if unresolved else 0.1,
            "maximum_subgroup_tpr_gap": None if unresolved else 0.15,
        },
    }
    monkeypatch.setitem(
        sys.modules,
        "yaml",
        types.SimpleNamespace(safe_load=lambda _: parsed, YAMLError=ValueError),
    )
    files = {}
    for name, body in (
        ("champion", b"synthetic champion artifact"),
        ("calibrator", b"synthetic calibrator artifact"),
        ("manifest", b"synthetic model manifest"),
    ):
        path = tmp_path / f"{name}.bin"
        path.write_bytes(body)
        files[name] = {"path": path.name, "absolute_path": str(path), "sha256": _sha(path)}
    freeze_manifest = {
        "champion_frozen": True,
        "test_evaluation_consumed": False,
        "champion_name": "synthetic_champion",
        "threshold": 0.42,
        "criteria_sha256": _sha(criteria),
        "champion_artifact": files["champion"],
        "calibrator_artifact": files["calibrator"],
        "model_manifest": files["manifest"],
    }
    freeze = tmp_path / "freeze.json"
    freeze.write_text(json.dumps(freeze_manifest, sort_keys=True), encoding="utf-8")
    authorization = {
        "project": "creditguard",
        "authorization_id": "SYNTHETIC-AUTH-001",
        "approved_by": "Synthetic Fixture Approver",
        "authorized_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "expires_at": (dt.datetime.now(dt.timezone.utc) + dt.timedelta(days=30)).isoformat(),
        "champion_name": "synthetic_champion",
        "threshold": 0.42,
        "criteria_sha256": _sha(criteria),
        "freeze_manifest_sha256": _sha(freeze),
    }
    auth_path = tmp_path / "supervisor_authorization.json"
    auth_path.write_text(json.dumps(_sign(authorization), sort_keys=True), encoding="utf-8")
    monkeypatch.setenv(AUTHORIZATION_KEY_ENV, SYNTHETIC_KEY)
    return criteria, freeze, {"authorization": auth_path, "files": files}


def _authorize(criteria: pathlib.Path, freeze: pathlib.Path, authorization: pathlib.Path, **kwargs):
    return authorize_final_test_evaluation(
        criteria,
        freeze,
        authorization_path=authorization,
        **kwargs,
    )


def test_final_evaluation_blocks_when_signed_supervisor_record_is_missing(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    criteria, freeze, _ = _criteria_and_freeze(tmp_path, monkeypatch)
    with pytest.raises(EvaluationBlocked, match="authorization file is missing"):
        _authorize(criteria, freeze, tmp_path / "missing-auth.json")


def test_final_evaluation_blocks_when_supervisor_key_is_not_provisioned(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    criteria, freeze, paths = _criteria_and_freeze(tmp_path, monkeypatch)
    monkeypatch.delenv(AUTHORIZATION_KEY_ENV)
    with pytest.raises(EvaluationBlocked, match="key is not provisioned"):
        _authorize(criteria, freeze, paths["authorization"])


def test_final_evaluation_blocks_unresolved_acceptance_thresholds(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    criteria, freeze, paths = _criteria_and_freeze(
        tmp_path, monkeypatch, unresolved=True
    )
    with pytest.raises(EvaluationBlocked, match="remain unresolved"):
        _authorize(criteria, freeze, paths["authorization"])


def test_final_evaluation_rejects_invalid_signed_record(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    criteria, freeze, paths = _criteria_and_freeze(tmp_path, monkeypatch)
    record = json.loads(paths["authorization"].read_text(encoding="utf-8"))
    record["approved_by"] = "Untrusted changed content"
    paths["authorization"].write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(EvaluationBlocked, match="signature is invalid"):
        _authorize(criteria, freeze, paths["authorization"])


def test_final_evaluation_rejects_expired_supervisor_approval(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    criteria, freeze, paths = _criteria_and_freeze(tmp_path, monkeypatch)
    record = json.loads(paths["authorization"].read_text(encoding="utf-8"))
    record.pop("signature_hmac_sha256")
    record["expires_at"] = (
        dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=1)
    ).isoformat()
    paths["authorization"].write_text(json.dumps(_sign(record)), encoding="utf-8")
    with pytest.raises(EvaluationBlocked, match="has expired"):
        _authorize(criteria, freeze, paths["authorization"])


def test_final_evaluation_accepts_verified_synthetic_approval_once(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    criteria, freeze, paths = _criteria_and_freeze(tmp_path, monkeypatch)
    preflight = _authorize(
        criteria, freeze, paths["authorization"], consume_authorization=False
    )
    assert preflight["authorized"] is True
    assert preflight["authorization_consumed"] is False
    assert not pathlib.Path(preflight["consumed_marker"]).exists()

    result = _authorize(criteria, freeze, paths["authorization"])
    assert result["authorized"] is True
    assert result["authorization_consumed"] is True
    assert result["threshold"] == pytest.approx(0.42)
    assert result["authorization_id"] == "SYNTHETIC-AUTH-001"
    assert result["approved_by"] == "Synthetic Fixture Approver"
    marker = pathlib.Path(result["consumed_marker"])
    assert marker.is_file()
    marker_content = json.loads(marker.read_text(encoding="utf-8"))
    assert marker_content["authorization_id"] == "SYNTHETIC-AUTH-001"

    with pytest.raises(EvaluationBlocked, match="already been consumed"):
        _authorize(criteria, freeze, paths["authorization"])


def test_final_evaluation_rejects_artifact_checksum_change(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    criteria, freeze, paths = _criteria_and_freeze(tmp_path, monkeypatch)
    champion = pathlib.Path(paths["files"]["champion"]["absolute_path"])
    champion.write_bytes(b"modified synthetic artifact")
    with pytest.raises(EvaluationBlocked, match="checksum"):
        _authorize(criteria, freeze, paths["authorization"])


def test_final_evaluation_rejects_invalid_threshold_and_criteria_hash(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    criteria, freeze, paths = _criteria_and_freeze(tmp_path, monkeypatch)
    manifest = json.loads(freeze.read_text(encoding="utf-8"))
    manifest["threshold"] = 1.5
    freeze.write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")
    with pytest.raises(EvaluationBlocked, match="threshold"):
        _authorize(criteria, freeze, paths["authorization"])

    manifest["threshold"] = 0.42
    manifest["criteria_sha256"] = "0" * 64
    freeze.write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")
    with pytest.raises(EvaluationBlocked, match="criteria hash"):
        _authorize(criteria, freeze, paths["authorization"])
