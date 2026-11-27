"""Fail-closed authorization gate for the one-time final test evaluation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


class TestEvaluationBlocked(RuntimeError):
    """Raised when final test evaluation has not been explicitly authorized."""


def sha256_file(path: str | Path) -> str:
    """Calculate SHA256 without loading the whole file into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def authorize_final_test_evaluation(
    criteria_path: str | Path,
    freeze_manifest_path: str | Path,
    *,
    supervisor_authorized: bool = False,
    consume_authorization: bool = True,
) -> dict[str, Any]:
    """Verify criteria, frozen artifacts and authorization before loading test data.

    Set consume_authorization=False for read-only eligibility preflight. The actual
    final evaluator must use the default True immediately before opening test data.
    """
    if not supervisor_authorized:
        raise TestEvaluationBlocked("Supervisor authorization was not explicitly supplied.")
    criteria_file, freeze_file = Path(criteria_path), Path(freeze_manifest_path)
    if not criteria_file.is_file() or not freeze_file.is_file():
        raise TestEvaluationBlocked("Criteria file or champion freeze manifest is missing.")
    try:
        import yaml
    except ImportError as error:
        raise TestEvaluationBlocked("PyYAML is required to verify registered criteria.") from error
    criteria = yaml.safe_load(criteria_file.read_text(encoding="utf-8")) or {}
    if criteria.get("status") != "registered":
        raise TestEvaluationBlocked("Validation acceptance criteria are not registered.")
    acceptance = criteria.get("acceptance", {})
    required_criteria = (
        "minimum_test_roc_auc",
        "maximum_train_test_auc_gap",
        "maximum_subgroup_tpr_gap",
    )
    unresolved = [name for name in required_criteria if acceptance.get(name) is None]
    if unresolved:
        raise TestEvaluationBlocked(
            f"Acceptance thresholds remain unresolved: {', '.join(unresolved)}."
        )
    manifest = json.loads(freeze_file.read_text(encoding="utf-8"))
    if manifest.get("supervisor_authorized") is not True:
        raise TestEvaluationBlocked("Freeze manifest does not record supervisor authorization.")
    if manifest.get("champion_frozen") is not True:
        raise TestEvaluationBlocked("Champion has not been marked frozen.")
    if manifest.get("test_evaluation_consumed") is True:
        raise TestEvaluationBlocked("The one-time final test evaluation has already been consumed.")
    for name in ("champion_artifact", "calibrator_artifact", "model_manifest"):
        entry = manifest.get(name)
        if not isinstance(entry, dict):
            raise TestEvaluationBlocked(f"Freeze manifest is missing {name}.")
        artifact_path = Path(entry.get("path", ""))
        expected = str(entry.get("sha256", ""))
        if not artifact_path.is_file() or not expected:
            raise TestEvaluationBlocked(f"Frozen {name} file or checksum is missing.")
        if sha256_file(artifact_path) != expected:
            raise TestEvaluationBlocked(f"Frozen {name} checksum no longer matches.")
    threshold = float(manifest.get("threshold", 0))
    if not 0 < threshold < 1:
        raise TestEvaluationBlocked("Frozen operating threshold must be in (0, 1).")
    criteria_hash = sha256_file(criteria_file)
    if manifest.get("criteria_sha256") != criteria_hash:
        raise TestEvaluationBlocked(
            "Freeze manifest criteria hash does not match registered criteria."
        )
    freeze_hash = sha256_file(freeze_file)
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
                "champion_name": manifest.get("champion_name"),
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
        "champion": manifest.get("champion_name"),
        "threshold": threshold,
        "criteria_sha256": criteria_hash,
        "freeze_manifest_sha256": freeze_hash,
        "authorization_consumed": consume_authorization,
        "consumed_marker": str(marker),
    }
