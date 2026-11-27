"""Synthetic tests for the fail-closed final evaluation gate."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from validation.gates import TestEvaluationBlocked as EvaluationBlocked
from validation.gates import (
    authorize_final_test_evaluation,
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_final_evaluation_requires_explicit_supervisor_authorization(tmp_path: Path) -> None:
    with pytest.raises(EvaluationBlocked, match="Supervisor authorization"):
        authorize_final_test_evaluation(
            tmp_path / "criteria.yaml",
            tmp_path / "freeze.json",
            supervisor_authorized=False,
        )


def test_final_evaluation_blocks_unresolved_acceptance_thresholds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    criteria = tmp_path / "criteria.yaml"
    criteria.write_text("status: registered\n", encoding="utf-8")
    freeze = tmp_path / "freeze.json"
    freeze.write_text("{}", encoding="utf-8")
    parsed = {
        "status": "registered",
        "acceptance": {
            "minimum_test_roc_auc": None,
            "maximum_train_test_auc_gap": None,
            "maximum_subgroup_tpr_gap": None,
        },
    }
    monkeypatch.setitem(sys.modules, "yaml", SimpleNamespace(safe_load=lambda _: parsed))
    with pytest.raises(EvaluationBlocked, match="remain unresolved"):
        authorize_final_test_evaluation(
            criteria, freeze, supervisor_authorized=True
        )


def test_final_evaluation_accepts_only_frozen_verified_synthetic_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    criteria = tmp_path / "criteria.yaml"
    criteria.write_text("synthetic test criteria", encoding="utf-8")
    parsed = {
        "status": "registered",
        "acceptance": {
            "minimum_test_roc_auc": 0.7,
            "maximum_train_test_auc_gap": 0.1,
            "maximum_subgroup_tpr_gap": 0.15,
        },
    }
    monkeypatch.setitem(sys.modules, "yaml", SimpleNamespace(safe_load=lambda _: parsed))
    files = {}
    for name, body in (
        ("model", b"synthetic-model"),
        ("calibrator", b"synthetic-calibrator"),
        ("manifest", b"synthetic-model-manifest"),
    ):
        path = tmp_path / name
        path.write_bytes(body)
        files[name] = {"path": str(path), "sha256": _sha(path)}
    manifest = {
        "supervisor_authorized": True,
        "champion_frozen": True,
        "test_evaluation_consumed": False,
        "champion_name": "synthetic_champion",
        "threshold": 0.42,
        "criteria_sha256": _sha(criteria),
        "champion_artifact": files["model"],
        "calibrator_artifact": files["calibrator"],
        "model_manifest": files["manifest"],
    }
    freeze = tmp_path / "freeze.json"
    freeze.write_text(json.dumps(manifest), encoding="utf-8")
    preflight = authorize_final_test_evaluation(
        criteria,
        freeze,
        supervisor_authorized=True,
        consume_authorization=False,
    )
    assert preflight["authorized"] is True
    assert preflight["authorization_consumed"] is False
    assert not Path(preflight["consumed_marker"]).exists()

    result = authorize_final_test_evaluation(
        criteria, freeze, supervisor_authorized=True
    )
    assert result["authorized"] is True
    assert result["authorization_consumed"] is True
    assert result["threshold"] == pytest.approx(0.42)
    assert Path(result["consumed_marker"]).is_file()
    with pytest.raises(EvaluationBlocked, match="already been consumed"):
        authorize_final_test_evaluation(
            criteria, freeze, supervisor_authorized=True
        )


def test_final_evaluation_rejects_artifact_checksum_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    criteria = tmp_path / "criteria.yaml"
    criteria.write_text("synthetic test criteria", encoding="utf-8")
    parsed = {
        "status": "registered",
        "acceptance": {
            "minimum_test_roc_auc": 0.7,
            "maximum_train_test_auc_gap": 0.1,
            "maximum_subgroup_tpr_gap": 0.15,
        },
    }
    monkeypatch.setitem(sys.modules, "yaml", SimpleNamespace(safe_load=lambda _: parsed))
    entries = []
    for name in ("model", "calibrator", "manifest"):
        path = tmp_path / name
        path.write_text(name, encoding="utf-8")
        entries.append({"path": str(path), "sha256": _sha(path)})
    manifest = {
        "supervisor_authorized": True,
        "champion_frozen": True,
        "test_evaluation_consumed": False,
        "threshold": 0.4,
        "criteria_sha256": _sha(criteria),
        "champion_artifact": entries[0],
        "calibrator_artifact": entries[1],
        "model_manifest": entries[2],
    }
    Path(entries[0]["path"]).write_text("modified", encoding="utf-8")
    freeze = tmp_path / "freeze.json"
    freeze.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(EvaluationBlocked, match="checksum"):
        authorize_final_test_evaluation(
            criteria, freeze, supervisor_authorized=True
        )
