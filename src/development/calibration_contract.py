"""Strict validation-artifact and supervisor-handoff checks."""
from __future__ import annotations

import base64
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

HASH_PATTERN = re.compile(r"^[0-9a-f]{64}$")
COMMIT_PATTERN = re.compile(r"^[0-9a-f]{40,64}$")
HANDOFF_ARTIFACTS = (
    "predictions",
    "validation_labels",
    "split_manifest",
    "split_indices",
    "cv_metrics",
)
PREDICTION_COLUMNS = (
    "model_name",
    "row_key",
    "target_label",
    "raw_probability",
    "validation_position",
    "dataset_sha256",
    "training_split_sha256",
    "validation_split_sha256",
    "validation_labels_sha256",
    "split_manifest_sha256",
    "model_manifest_sha256",
)


class CalibrationInputError(ValueError):
    """Raised when a validation artifact or its evidence is inconsistent."""


class UnverifiedTrainingHandoffError(RuntimeError):
    """Raised when supervisor approval cannot be verified against a trusted key."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def key_token(value: Any) -> str:
    if pd.isna(value):
        raise CalibrationInputError("Row keys cannot contain missing values.")
    if isinstance(value, np.generic):
        value = value.item()
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def key_tokens(values: Sequence[Any]) -> list[str]:
    return [key_token(value) for value in values]


def _json_index_value(value: Any) -> Any:
    """Match the exact scalar normalization used by data preparation."""
    if pd.isna(value):
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return format(float(value), ".17g")
    if isinstance(value, (str, bool)) or value is None:
        return value
    return str(value)


def membership_hash(row_keys: Sequence[Any]) -> str:
    values = [_json_index_value(value) for value in row_keys]
    values.sort(key=lambda value: json.dumps(value, sort_keys=True))
    payload = json.dumps(values, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _require_hash(value: Any, name: str) -> str:
    if not isinstance(value, str) or not HASH_PATTERN.fullmatch(value):
        raise CalibrationInputError(f"{name} must be a lowercase SHA256 digest.")
    return value


def _resolve_file(root: Path, item: Mapping[str, Any], name: str) -> Path:
    relative = item.get("path")
    if not isinstance(relative, str) or not relative:
        raise UnverifiedTrainingHandoffError(f"Handoff has no path for {name}.")
    candidate = (root / relative).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError as error:
        raise UnverifiedTrainingHandoffError(
            f"Handoff path for {name} escapes the project root."
        ) from error
    if not candidate.is_file():
        raise FileNotFoundError(f"Handoff artifact is missing: {candidate}")
    expected_hash = _require_hash(item.get("sha256"), f"{name}.sha256")
    actual_hash = sha256_file(candidate)
    if actual_hash != expected_hash:
        raise UnverifiedTrainingHandoffError(f"Checksum mismatch for handoff artifact {name}.")
    return candidate


def _canonical_handoff_payload(handoff: Mapping[str, Any]) -> bytes:
    unsigned = dict(handoff)
    unsigned.pop("signature", None)
    return json.dumps(
        unsigned,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def verify_supervisor_signature(
    handoff: Mapping[str, Any],
    trusted_keys_path: Path,
    expected_trust_store_sha256: str,
) -> None:
    """Verify a signed handoff using only supervisor keys installed in the trust store."""
    required = {
        "schema_version",
        "status",
        "supervisor_login",
        "supervisor_key_id",
        "approval_reference",
        "approved_at_utc",
        "training_commit_sha",
        "signature",
    }
    missing = required - set(handoff)
    if missing:
        raise UnverifiedTrainingHandoffError(
            f"Supervisor handoff is missing fields: {sorted(missing)}"
        )
    if handoff.get("schema_version") != 1 or handoff.get("status") != "supervisor_verified":
        raise UnverifiedTrainingHandoffError("Training handoff is not supervisor-verified.")
    approval_reference = str(handoff.get("approval_reference", ""))
    if (
        not approval_reference.startswith("https://github.com/")
        or "/pull/" not in approval_reference
    ):
        raise UnverifiedTrainingHandoffError(
            "A supervisor pull-request approval reference is required."
        )
    commit_sha = handoff.get("training_commit_sha")
    if not isinstance(commit_sha, str) or not COMMIT_PATTERN.fullmatch(commit_sha):
        raise UnverifiedTrainingHandoffError("Training commit SHA is missing or invalid.")
    try:
        approved_at = datetime.fromisoformat(
            str(handoff["approved_at_utc"]).replace("Z", "+00:00")
        )
        if approved_at.tzinfo is None:
            raise ValueError("Approval timestamp must include a timezone.")
    except ValueError as error:
        raise UnverifiedTrainingHandoffError("Supervisor approval timestamp is invalid.") from error

    if not trusted_keys_path.is_file():
        raise UnverifiedTrainingHandoffError("No trusted-supervisor key store is configured.")
    expected_store_hash = _require_hash(
        expected_trust_store_sha256,
        "CREDITGUARD_TRUST_STORE_SHA256",
    )
    if sha256_file(trusted_keys_path) != expected_store_hash:
        raise UnverifiedTrainingHandoffError(
            "Trusted-supervisor key store does not match its protected SHA256 pin."
        )
    trusted = json.loads(trusted_keys_path.read_text(encoding="utf-8"))
    if trusted.get("schema_version") != 1:
        raise UnverifiedTrainingHandoffError("Unsupported trusted-supervisor key-store version.")
    entries = trusted.get("trusted_supervisor_keys", [])
    if not isinstance(entries, list) or not entries:
        raise UnverifiedTrainingHandoffError(
            "No supervisor signing keys are trusted yet; calibration is blocked."
        )

    key_id = handoff["supervisor_key_id"]
    login = handoff["supervisor_login"]
    matches = [
        entry
        for entry in entries
        if entry.get("key_id") == key_id and entry.get("supervisor_login") == login
    ]
    if len(matches) != 1:
        raise UnverifiedTrainingHandoffError(
            "Handoff signer is not present in the trusted-supervisor key store."
        )

    try:
        public_bytes = base64.b64decode(matches[0]["public_key_base64"], validate=True)
        signature = base64.b64decode(handoff["signature"], validate=True)
        derived_key_id = hashlib.sha256(public_bytes).hexdigest()
        if len(public_bytes) != 32 or len(signature) != 64 or derived_key_id != key_id:
            raise ValueError("Invalid Ed25519 key or signature length.")
        Ed25519PublicKey.from_public_bytes(public_bytes).verify(
            signature,
            _canonical_handoff_payload(handoff),
        )
    except (KeyError, ValueError, InvalidSignature) as error:
        raise UnverifiedTrainingHandoffError(
            "Supervisor handoff signature verification failed."
        ) from error


def load_verified_training_handoff(
    project_root: Path,
    handoff_path: Path,
    trusted_keys_path: Path,
    expected_trust_store_sha256: str,
) -> dict[str, Any]:
    """Verify supervisor approval and every file checksum before reading predictions."""
    root = project_root.resolve()
    handoff_file = handoff_path if handoff_path.is_absolute() else root / handoff_path
    handoff_file = handoff_file.resolve()
    try:
        handoff_file.relative_to(root)
    except ValueError as error:
        raise UnverifiedTrainingHandoffError(
            "Handoff file must be inside the project root."
        ) from error
    if not handoff_file.is_file():
        raise FileNotFoundError(f"Supervisor training handoff not found: {handoff_file}")

    handoff = json.loads(handoff_file.read_text(encoding="utf-8"))
    trust_file = trusted_keys_path if trusted_keys_path.is_absolute() else root / trusted_keys_path
    verify_supervisor_signature(
        handoff,
        trust_file,
        expected_trust_store_sha256,
    )

    hashes = handoff.get("hashes", {})
    if not isinstance(hashes, dict):
        raise UnverifiedTrainingHandoffError("Handoff hashes must be a JSON object.")
    hash_names = (
        "dataset_sha256",
        "training_split_sha256",
        "validation_split_sha256",
    )
    verified_hashes = {
        name: _require_hash(hashes.get(name), name)
        for name in hash_names
    }
    artifact_entries = handoff.get("artifacts", {})
    if not isinstance(artifact_entries, dict) or set(artifact_entries) != set(HANDOFF_ARTIFACTS):
        raise UnverifiedTrainingHandoffError(
            f"Handoff artifacts must be exactly: {', '.join(HANDOFF_ARTIFACTS)}."
        )
    if any(not isinstance(item, dict) for item in artifact_entries.values()):
        raise UnverifiedTrainingHandoffError("Handoff artifact entries must be path/hash objects.")
    artifact_paths = {
        name: _resolve_file(root, artifact_entries[name], name)
        for name in HANDOFF_ARTIFACTS
    }
    verified_hashes.update(
        {
            "validation_labels_sha256": artifact_entries["validation_labels"]["sha256"],
            "split_manifest_sha256": artifact_entries["split_manifest"]["sha256"],
            "validation_predictions_sha256": artifact_entries["predictions"]["sha256"],
            "cv_metrics_sha256": artifact_entries["cv_metrics"]["sha256"],
        }
    )

    candidates = handoff.get("candidates", {})
    if not isinstance(candidates, dict) or not candidates:
        raise UnverifiedTrainingHandoffError("Handoff has no candidate model records.")
    model_records = {}
    for model_name, record in candidates.items():
        if not isinstance(record, dict) or not isinstance(
            record.get("model_artifact"), dict
        ) or not isinstance(record.get("model_manifest"), dict):
            raise UnverifiedTrainingHandoffError(
                f"{model_name} handoff entry is missing model artifact/manifest records."
            )
        if not record.get("training_model_identifier"):
            raise UnverifiedTrainingHandoffError(
                f"{model_name} training identifier is missing."
            )
        model_artifact = _resolve_file(root, record["model_artifact"], f"{model_name}.model")
        model_manifest_path = _resolve_file(
            root,
            record["model_manifest"],
            f"{model_name}.manifest",
        )
        model_manifest = json.loads(model_manifest_path.read_text(encoding="utf-8"))
        expected_fields = {
            "model_name": model_name,
            "artifact_sha256": record["model_artifact"]["sha256"],
            "dataset_sha256": verified_hashes["dataset_sha256"],
            "training_split_sha256": verified_hashes["training_split_sha256"],
            "validation_split_sha256": verified_hashes["validation_split_sha256"],
            "source_git_commit": handoff["training_commit_sha"],
            "mlflow_run_id": record.get("training_model_identifier"),
            "test_split_accessed": False,
        }
        mismatches = [
            field for field, expected in expected_fields.items()
            if model_manifest.get(field) != expected
        ]
        if mismatches:
            raise UnverifiedTrainingHandoffError(
                f"{model_name} model manifest does not match the signed handoff: {mismatches}"
            )
        if not model_manifest.get("model_version"):
            raise UnverifiedTrainingHandoffError(f"{model_name} model version is missing.")
        if not model_manifest.get("feature_names_and_order"):
            raise UnverifiedTrainingHandoffError(f"{model_name} feature schema is missing.")
        model_records[model_name] = {
            "artifact_path": model_artifact,
            "artifact_sha256": record["model_artifact"]["sha256"],
            "manifest_path": model_manifest_path,
            "model_manifest_sha256": record["model_manifest"]["sha256"],
            "model_manifest": model_manifest,
            "model_version": model_manifest["model_version"],
            "feature_names_and_order": list(model_manifest["feature_names_and_order"]),
            "training_model_identifier": record["training_model_identifier"],
            "source_git_commit": handoff["training_commit_sha"],
        }

    return {
        "handoff": handoff,
        "hashes": verified_hashes,
        "artifacts": artifact_paths,
        "model_metadata": model_records,
    }


def validate_split_evidence(
    manifest: Mapping[str, Any],
    index_rows: pd.DataFrame,
    expected_hashes: Mapping[str, str],
) -> tuple[list[Any], np.ndarray]:
    """Validate saved memberships without reading or selecting test outcomes."""
    required_columns = {"source_row_index", "split", "duplicate_group_id"}
    missing = required_columns - set(index_rows.columns)
    if missing:
        raise CalibrationInputError(f"Split index file is missing columns: {sorted(missing)}")
    if index_rows[list(required_columns)].isna().any().any():
        raise CalibrationInputError("Split index file contains missing row/group identifiers.")
    if index_rows["source_row_index"].duplicated().any():
        raise CalibrationInputError("Split index file contains duplicate source row keys.")
    if set(index_rows["split"].astype(str)) != {"train", "validation", "test"}:
        raise CalibrationInputError(
            "Split index must record train, validation and test membership."
        )
    if manifest.get("source_dataframe_sha256") != expected_hashes["dataset_sha256"]:
        raise CalibrationInputError("Split source-data checksum does not match the signed handoff.")
    if (
        manifest.get("split_overlap") is not False
        or manifest.get("all_rows_assigned_once") is not True
    ):
        raise CalibrationInputError(
            "Split manifest does not confirm non-overlapping complete splits."
        )

    saved_splits = manifest.get("splits", {})
    if set(saved_splits) != {"train", "validation", "test"}:
        raise CalibrationInputError("Split manifest is missing a split record.")
    group_splits = index_rows.groupby("duplicate_group_id")["split"].nunique()
    if (group_splits > 1).any():
        raise CalibrationInputError("A duplicate group crosses data-split boundaries.")

    for name in ("train", "validation", "test"):
        saved_keys = saved_splits[name].get("source_row_indices")
        if not isinstance(saved_keys, list) or not saved_keys:
            raise CalibrationInputError(f"Split manifest has no row keys for {name}.")
        part = index_rows.loc[index_rows["split"] == name]
        if set(key_tokens(part["source_row_index"])) != set(key_tokens(saved_keys)):
            raise CalibrationInputError(f"Saved {name} row keys do not match split membership.")
        if membership_hash(saved_keys) != saved_splits[name].get("membership_sha256"):
            raise CalibrationInputError(f"Saved {name} membership hash is invalid.")
    training_hash = saved_splits["train"].get("membership_sha256")
    if training_hash != expected_hashes["training_split_sha256"]:
        raise CalibrationInputError("Training membership does not match the signed handoff.")
    validation_hash = saved_splits["validation"].get("membership_sha256")
    if validation_hash != expected_hashes["validation_split_sha256"]:
        raise CalibrationInputError("Validation membership does not match the signed handoff.")

    validation_keys = saved_splits["validation"]["source_row_indices"]
    validation_rows = index_rows.loc[index_rows["split"] == "validation"].copy()
    group_by_key = {
        key_token(row.source_row_index): row.duplicate_group_id
        for row in validation_rows.itertuples(index=False)
    }
    groups = np.asarray([group_by_key[key_token(key)] for key in validation_keys], dtype=object)
    return validation_keys, groups


def validate_validation_label_evidence(
    label_evidence: pd.DataFrame,
    expected_row_keys: Sequence[Any],
) -> pd.DataFrame:
    """Validate canonical row-level labels and order evidence independently of file order."""
    required = {"row_key", "target_label", "validation_position"}
    missing = required - set(label_evidence.columns)
    if missing:
        raise CalibrationInputError(
            f"Canonical validation labels are missing fields: {sorted(missing)}"
        )
    labels = label_evidence.loc[:, list(required)].copy()
    if labels.isna().any().any() or labels["row_key"].duplicated().any():
        raise CalibrationInputError(
            "Canonical validation labels contain missing or duplicate rows."
        )
    expected_tokens = key_tokens(expected_row_keys)
    actual_tokens = key_tokens(labels["row_key"].tolist())
    if len(actual_tokens) != len(expected_tokens) or set(actual_tokens) != set(expected_tokens):
        raise CalibrationInputError(
            "Canonical validation-label row keys do not match saved validation membership."
        )
    positions = pd.to_numeric(labels["validation_position"], errors="coerce")
    if positions.isna().any() or not np.equal(positions, positions.astype(int)).all():
        raise CalibrationInputError("Canonical validation positions must be integers.")
    labels["validation_position"] = positions.astype(int)
    labels = labels.sort_values("validation_position").reset_index(drop=True)
    expected_positions = np.arange(len(expected_row_keys), dtype=np.int64)
    if not np.array_equal(labels["validation_position"].to_numpy(), expected_positions):
        raise CalibrationInputError("Canonical validation positions are missing or duplicated.")
    if key_tokens(labels["row_key"].tolist()) != expected_tokens:
        raise CalibrationInputError(
            "Canonical row-key order does not match persisted validation membership order."
        )
    target = pd.to_numeric(labels["target_label"], errors="coerce")
    if target.isna().any() or not target.isin([0, 1]).all():
        raise CalibrationInputError("Canonical validation target labels must be binary 0/1.")
    if target.nunique() != 2:
        raise CalibrationInputError("Canonical validation labels must contain both classes.")
    labels["target_label"] = target.astype(int)
    return labels


def validate_prediction_artifact(
    predictions: pd.DataFrame,
    label_evidence: pd.DataFrame,
    expected_row_keys: Sequence[Any],
    duplicate_group_ids: Sequence[Any],
    expected_hashes: Mapping[str, str],
    model_metadata: Mapping[str, Mapping[str, Any]],
) -> pd.DataFrame:
    """Validate candidate predictions by row key, canonical label and signed hashes."""
    missing = set(PREDICTION_COLUMNS) - set(predictions.columns)
    if missing:
        raise CalibrationInputError(
            f"Validation predictions are missing fields: {sorted(missing)}"
        )
    data = predictions.copy()
    if data[list(PREDICTION_COLUMNS)].isna().any().any():
        raise CalibrationInputError("Validation prediction artifact contains missing values.")
    if "split" in data.columns and set(data["split"].astype(str)) != {"validation"}:
        raise CalibrationInputError("Prediction artifact contains non-validation predictions.")

    candidate_names = set(data["model_name"].astype(str))
    if not candidate_names or candidate_names != set(model_metadata):
        raise CalibrationInputError(
            "Prediction candidates do not exactly match the signed model manifests."
        )
    labels = validate_validation_label_evidence(
        label_evidence,
        expected_row_keys,
    )
    if len(duplicate_group_ids) != len(labels) or pd.isna(duplicate_group_ids).any():
        raise CalibrationInputError("Validation duplicate-group IDs are missing or misaligned.")

    expected_hash_fields = (
        "dataset_sha256",
        "training_split_sha256",
        "validation_split_sha256",
        "validation_labels_sha256",
        "split_manifest_sha256",
    )
    for field in expected_hash_fields:
        _require_hash(expected_hashes.get(field), field)

    label_records = {}
    for row in labels.itertuples(index=False):
        label_records[key_token(row.row_key)] = (
            int(row.target_label),
            int(row.validation_position),
        )
    group_by_key = {
        key_token(row.row_key): duplicate_group_ids[index]
        for index, row in enumerate(labels.itertuples(index=False))
    }
    validated = []

    for model_name in sorted(candidate_names):
        part = data.loc[data["model_name"].astype(str) == model_name].copy()
        tokens = key_tokens(part["row_key"].tolist())
        if len(tokens) != len(set(tokens)):
            raise CalibrationInputError(f"{model_name} has duplicate validation row keys.")
        positions = pd.to_numeric(part["validation_position"], errors="coerce")
        if positions.isna().any() or not np.equal(positions, positions.astype(int)).all():
            raise CalibrationInputError(f"{model_name} validation positions must be integers.")
        part["validation_position"] = positions.astype(int)
        if part["validation_position"].duplicated().any():
            raise CalibrationInputError(f"{model_name} has duplicate validation positions.")
        if set(tokens) != set(label_records) or len(part) != len(labels):
            raise CalibrationInputError(
                f"{model_name} has missing or unexpected validation row keys."
            )
        part_labels = []
        part_groups = []
        for row in part.itertuples(index=False):
            token = key_token(row.row_key)
            target, position = label_records[token]
            if int(row.validation_position) != position:
                raise CalibrationInputError(
                    f"{model_name} row key and validation position do not align."
                )
            target_value = pd.to_numeric(
                pd.Series([row.target_label]),
                errors="coerce",
            ).iloc[0]
            if pd.isna(target_value) or target_value not in (0, 1):
                raise CalibrationInputError(
                    f"{model_name} target label is not binary for {row.row_key}."
                )
            if int(target_value) != target:
                raise CalibrationInputError(
                    f"{model_name} target label does not match canonical "
                    f"evidence for {row.row_key}."
                )
            part_labels.append(target)
            part_groups.append(group_by_key[token])

        probability = pd.to_numeric(part["raw_probability"], errors="coerce")
        if probability.isna().any() or not np.isfinite(probability.to_numpy()).all():
            raise CalibrationInputError(f"{model_name} probabilities must be finite.")
        if ((probability < 0) | (probability > 1)).any():
            raise CalibrationInputError(f"{model_name} probabilities must be within [0, 1].")
        for field in expected_hash_fields:
            unique = set(part[field].astype(str))
            if unique != {expected_hashes[field]}:
                raise CalibrationInputError(
                    f"{model_name} {field} does not match the signed handoff."
                )
        manifest_hash = model_metadata[model_name]["model_manifest_sha256"]
        if set(part["model_manifest_sha256"].astype(str)) != {manifest_hash}:
            raise CalibrationInputError(
                f"{model_name} model-manifest hash does not match the signed handoff."
            )
        part["target_label"] = np.asarray(part_labels, dtype=int)
        part["raw_probability"] = probability.astype(float)
        part["duplicate_group_id"] = part_groups
        validated.append(part)

    result = pd.concat(validated, ignore_index=True)
    result = result.sort_values(
        ["model_name", "validation_position"]
    ).reset_index(drop=True)
    return result
