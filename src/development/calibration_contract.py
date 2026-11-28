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

from development.calibration_security import (
    _authorize_calibration_runtime,
    verify_github_actions_runtime,
)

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
    "validation_position",
    "raw_probability",
    "dataset_sha256",
    "training_split_sha256",
    "validation_split_sha256",
)

MODEL_CANDIDATES = (
    "logistic_regression",
    "random_forest",
    "xgboost",
)
MODEL_FEATURE_ORDER = (
    "LIMIT_BAL", "EDUCATION", "AGE",
    "PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3",
    "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3",
    "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
)
CV_METRIC_COLUMNS = (
    "model_name",
    "status",
    "cv_folds",
    "cv_log_loss_mean",
    "cv_roc_auc_mean",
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


def _read_verified_file(
    root: Path,
    item: Mapping[str, Any],
    name: str,
) -> tuple[Path, bytes]:
    """Read and hash one immutable byte snapshot of a handoff file."""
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
    content = candidate.read_bytes()
    actual_hash = hashlib.sha256(content).hexdigest()
    if actual_hash != expected_hash:
        raise UnverifiedTrainingHandoffError(f"Checksum mismatch for handoff artifact {name}.")
    return candidate, content


def _resolve_file(root: Path, item: Mapping[str, Any], name: str) -> Path:
    """Verify a handoff file and return its canonical path."""
    candidate, _ = _read_verified_file(root, item, name)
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


def _verify_supervisor_signature_with_pin(
    handoff: Mapping[str, Any],
    trusted_keys_path: Path,
    expected_trust_store_sha256: str,
) -> str:
    """Verify a signed handoff using only supervisor keys installed in the trust store."""
    required = {
        "schema_version",
        "status",
        "supervisor_login",
        "supervisor_key_id",
        "approval_reference",
        "approved_at_utc",
        "training_commit_sha",
        "training_source_revision",
        "integration_provenance",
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
    source_revision = handoff.get("training_source_revision")
    if not isinstance(source_revision, str) or not COMMIT_PATTERN.fullmatch(source_revision):
        raise UnverifiedTrainingHandoffError("Training source revision is missing or invalid.")
    integration_provenance = handoff.get("integration_provenance")
    if not isinstance(integration_provenance, dict):
        raise UnverifiedTrainingHandoffError(
            "Signed integration_provenance must be a JSON object."
        )
    required_provenance = {
        "model_branch",
        "model_branch_sha",
        "data_branch",
        "data_branch_sha",
        "local_integration_commit",
        "training_workflow_run_id",
        "training_artifact_id",
        "training_archive_sha256",
        "verification_workflow_run_id",
        "verification_artifact_id",
        "verification_archive_sha256",
    }
    missing_provenance = required_provenance - set(integration_provenance)
    if missing_provenance:
        raise UnverifiedTrainingHandoffError(
            f"Signed integration_provenance is missing fields: {sorted(missing_provenance)}"
        )
    if integration_provenance["model_branch"] != "phase1/model-development":
        raise UnverifiedTrainingHandoffError("Integration provenance model branch is invalid.")
    if integration_provenance["data_branch"] != "phase1/data-engineering":
        raise UnverifiedTrainingHandoffError("Integration provenance data branch is invalid.")
    provenance_commits = {
        "model_branch_sha": source_revision,
        "data_branch_sha": None,
        "local_integration_commit": commit_sha,
    }
    for field, expected in provenance_commits.items():
        value = integration_provenance.get(field)
        if not isinstance(value, str) or not COMMIT_PATTERN.fullmatch(value):
            raise UnverifiedTrainingHandoffError(
                f"Integration provenance {field} is missing or invalid."
            )
        if expected is not None and value != expected:
            raise UnverifiedTrainingHandoffError(
                f"Integration provenance {field} does not match the signed commit field."
            )
    for field in (
        "training_workflow_run_id",
        "training_artifact_id",
        "verification_workflow_run_id",
        "verification_artifact_id",
    ):
        value = integration_provenance.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise UnverifiedTrainingHandoffError(
                f"Integration provenance {field} must be a positive integer."
            )
    for field in ("training_archive_sha256", "verification_archive_sha256"):
        value = integration_provenance.get(field)
        if not isinstance(value, str) or not HASH_PATTERN.fullmatch(value):
            raise UnverifiedTrainingHandoffError(
                f"Integration provenance {field} must be a lowercase SHA256 digest."
            )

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
    # Hash and parse the same byte snapshot; never reopen a path after checking it.
    trust_store_bytes = trusted_keys_path.read_bytes()
    actual_store_hash = hashlib.sha256(trust_store_bytes).hexdigest()
    if actual_store_hash != expected_store_hash:
        raise UnverifiedTrainingHandoffError(
            "Trusted-supervisor key store does not match its protected SHA256 pin."
        )
    try:
        trusted = json.loads(trust_store_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise UnverifiedTrainingHandoffError(
            "Trusted-supervisor key store is malformed."
        ) from error
    if not isinstance(trusted, dict):
        raise UnverifiedTrainingHandoffError(
            "Trusted-supervisor key store must be a JSON object."
        )
    if trusted.get("schema_version") != 1:
        raise UnverifiedTrainingHandoffError("Unsupported trusted-supervisor key-store version.")
    entries = trusted.get("trusted_supervisor_keys", [])
    if not isinstance(entries, list) or not entries:
        raise UnverifiedTrainingHandoffError(
            "No supervisor signing keys are trusted yet; calibration is blocked."
        )
    if any(not isinstance(entry, dict) for entry in entries):
        raise UnverifiedTrainingHandoffError(
            "Trusted-supervisor key entries must be JSON objects."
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
    except (KeyError, TypeError, ValueError, InvalidSignature) as error:
        raise UnverifiedTrainingHandoffError(
            "Supervisor handoff signature verification failed."
        ) from error
    return actual_store_hash


def _load_verified_training_handoff(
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

    # Preserve the exact bytes whose signature is verified and record their digest.
    handoff_bytes = handoff_file.read_bytes()
    handoff_sha256 = hashlib.sha256(handoff_bytes).hexdigest()
    handoff = json.loads(handoff_bytes.decode("utf-8"))
    trust_file = trusted_keys_path if trusted_keys_path.is_absolute() else root / trusted_keys_path
    trust_store_sha256 = _verify_supervisor_signature_with_pin(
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
            "split_indices_sha256": artifact_entries["split_indices"]["sha256"],
            "cv_metrics_sha256": artifact_entries["cv_metrics"]["sha256"],
        }
    )

    candidates = handoff.get("candidates", {})
    if not isinstance(candidates, dict) or set(candidates) != set(MODEL_CANDIDATES):
        raise UnverifiedTrainingHandoffError(
            "Handoff must contain exactly the three registered candidate models."
        )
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
        model_manifest_path, model_manifest_bytes = _read_verified_file(
            root,
            record["model_manifest"],
            f"{model_name}.manifest",
        )
        # Parse the exact manifest bytes whose signed checksum was verified.
        model_manifest = json.loads(model_manifest_bytes.decode("utf-8"))
        expected_fields = {
            "model_name": model_name,
            "artifact_sha256": record["model_artifact"]["sha256"],
            "dataset_sha256": verified_hashes["dataset_sha256"],
            "training_split_sha256": verified_hashes["training_split_sha256"],
            "validation_split_sha256": verified_hashes["validation_split_sha256"],
            "source_git_commit": handoff["training_commit_sha"],
            "mlflow_run_id": record.get("training_model_identifier"),
            "test_data_accessed": False,
            "validation_used_for_search": False,
        }
        mismatches = [
            field for field, expected in expected_fields.items()
            if model_manifest.get(field) != expected
        ]
        if mismatches:
            raise UnverifiedTrainingHandoffError(
                f"{model_name} model manifest does not match the signed handoff: {mismatches}"
            )
        model_version = model_manifest.get("model_version")
        if not isinstance(model_version, str) or not model_version.strip():
            raise UnverifiedTrainingHandoffError(f"{model_name} model version is missing.")
        feature_order = model_manifest.get("feature_names_and_order")
        if feature_order != list(MODEL_FEATURE_ORDER):
            raise UnverifiedTrainingHandoffError(
                f"{model_name} model feature order differs from the canonical 21-feature schema."
            )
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
            "training_source_revision": handoff["training_source_revision"],
            "integration_provenance": dict(handoff["integration_provenance"]),
        }

    return {
        "handoff": handoff,
        "handoff_sha256": handoff_sha256,
        "trust_store_sha256": trust_store_sha256,
        "hashes": verified_hashes,
        "artifact_hashes": {
            name: artifact_entries[name]["sha256"] for name in HANDOFF_ARTIFACTS
        },
        "artifacts": artifact_paths,
        "model_metadata": model_records,
    }



PROJECT_ROOT = Path(__file__).resolve().parents[2]
HANDOFF_RELATIVE_PATH = Path("artifacts/handoff/training_handoff.json")
TRUSTED_KEYS_RELATIVE_PATH = Path("config/trusted_supervisor_keys.json")


def load_verified_training_handoff() -> dict[str, Any]:
    """Return a verifier-created context after OIDC and fixed signed-handoff checks."""
    oidc_token = verify_github_actions_runtime()
    return _authorize_calibration_runtime(oidc_token)


def validate_split_evidence(
    manifest: Mapping[str, Any],
    index_rows: pd.DataFrame,
    expected_hashes: Mapping[str, str],
) -> tuple[list[str], np.ndarray]:
    """Verify source-index and canonical row-key membership without reading outcomes."""
    required_columns = {
        "source_row_index",
        "row_key",
        "split",
        "duplicate_group_id",
    }
    missing = required_columns - set(index_rows.columns)
    if missing:
        raise CalibrationInputError(f"Split index file is missing columns: {sorted(missing)}")
    if index_rows[list(required_columns)].isna().any().any():
        raise CalibrationInputError("Split index file contains missing row/group identifiers.")
    if index_rows["source_row_index"].duplicated().any():
        raise CalibrationInputError("Split index file contains duplicate source row indices.")
    if index_rows["row_key"].duplicated().any():
        raise CalibrationInputError("Split index file contains duplicate canonical row keys.")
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

    source_to_row_key = {
        key_token(row.source_row_index): str(row.row_key)
        for row in index_rows.itertuples(index=False)
    }
    for name in ("train", "validation", "test"):
        saved = saved_splits[name]
        source_indices = saved.get("source_row_indices")
        saved_row_keys = saved.get("row_keys")
        if (
            not isinstance(source_indices, list)
            or not source_indices
            or not isinstance(saved_row_keys, list)
            or not saved_row_keys
        ):
            raise CalibrationInputError(
                f"Split manifest has no source indices or canonical row keys for {name}."
            )
        if len(source_indices) != len(saved_row_keys):
            raise CalibrationInputError(
                f"Saved {name} source indices and row keys differ in length."
            )
        part = index_rows.loc[index_rows["split"] == name]
        observed_sources = key_tokens(part["source_row_index"].tolist())
        if len(observed_sources) != len(source_indices) or set(observed_sources) != set(
            key_tokens(source_indices)
        ):
            raise CalibrationInputError(
                f"Saved {name} source indices do not match split membership."
            )
        if membership_hash(source_indices) != saved.get("membership_sha256"):
            raise CalibrationInputError(f"Saved {name} membership hash is invalid.")

        expected_row_keys = [str(value) for value in saved_row_keys]
        observed_row_keys = [str(value) for value in part["row_key"].tolist()]
        if (
            len(observed_row_keys) != len(expected_row_keys)
            or set(key_tokens(observed_row_keys)) != set(key_tokens(expected_row_keys))
        ):
            raise CalibrationInputError(
                f"Saved {name} canonical row keys do not match split membership."
            )
        if membership_hash(expected_row_keys) != saved.get("row_key_sha256"):
            raise CalibrationInputError(f"Saved {name} row-key hash is invalid.")

        ordered_row_keys = [
            source_to_row_key[key_token(source_index)]
            for source_index in source_indices
        ]
        if key_tokens(ordered_row_keys) != key_tokens(expected_row_keys):
            raise CalibrationInputError(
                f"Saved {name} source-index to row-key alignment is invalid."
            )
        if int(saved.get("row_count", -1)) != len(source_indices):
            raise CalibrationInputError(f"Saved {name} row count is invalid.")

    training_hash = saved_splits["train"].get("membership_sha256")
    if training_hash != expected_hashes["training_split_sha256"]:
        raise CalibrationInputError("Training membership does not match the signed handoff.")
    validation_hash = saved_splits["validation"].get("membership_sha256")
    if validation_hash != expected_hashes["validation_split_sha256"]:
        raise CalibrationInputError("Validation membership does not match the signed handoff.")

    validation_row_keys = [str(value) for value in saved_splits["validation"]["row_keys"]]
    validation_rows = index_rows.loc[index_rows["split"] == "validation"].copy()
    group_by_row_key = {
        str(row.row_key): row.duplicate_group_id
        for row in validation_rows.itertuples(index=False)
    }
    groups = np.asarray(
        [group_by_row_key[row_key] for row_key in validation_row_keys],
        dtype=object,
    )
    return validation_row_keys, groups


def validate_cv_metrics_artifact(
    comparison: pd.DataFrame,
    expected_candidates: Sequence[str] = MODEL_CANDIDATES,
) -> pd.DataFrame:
    """Validate training CV evidence without ranking or selecting candidates."""
    missing = set(CV_METRIC_COLUMNS) - set(comparison.columns)
    if missing:
        raise CalibrationInputError(
            f"CV comparison is missing required columns: {sorted(missing)}."
        )
    data = comparison.copy()
    if data["model_name"].isna().any() or data["model_name"].duplicated().any():
        raise CalibrationInputError("CV comparison has missing or duplicate candidate names.")
    names = set(data["model_name"].astype(str))
    if names != set(expected_candidates) or len(data) != len(expected_candidates):
        raise CalibrationInputError(
            "CV comparison must contain exactly one row for every registered candidate."
        )
    if not data["status"].astype(str).eq("trained").all():
        raise CalibrationInputError("Every CV comparison candidate must have status 'trained'.")

    for column in ("cv_log_loss_mean", "cv_roc_auc_mean"):
        values = pd.to_numeric(data[column], errors="coerce")
        if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
            raise CalibrationInputError(f"CV comparison {column} values must be finite.")
        if column == "cv_log_loss_mean" and (values < 0).any():
            raise CalibrationInputError("CV log loss values cannot be negative.")
        if column == "cv_roc_auc_mean" and not values.between(0.0, 1.0).all():
            raise CalibrationInputError("CV ROC-AUC values must be within [0, 1].")
        data[column] = values.astype(float)

    folds = pd.to_numeric(data["cv_folds"], errors="coerce")
    if folds.isna().any() or not np.equal(folds, folds.astype(int)).all():
        raise CalibrationInputError("CV fold counts must be integers.")
    if (folds < 2).any() or folds.nunique() != 1:
        raise CalibrationInputError(
            "All CV candidates must use the same fold count of at least two."
        )
    data["cv_folds"] = folds.astype(int)

    order = {name: index for index, name in enumerate(expected_candidates)}
    data["_candidate_order"] = data["model_name"].astype(str).map(order)
    return data.sort_values("_candidate_order").drop(
        columns="_candidate_order"
    ).reset_index(drop=True)


def validate_validation_label_evidence(
    label_evidence: pd.DataFrame,
    expected_row_keys: Sequence[Any],
) -> pd.DataFrame:
    """Validate each canonical row-key/target pair in validation_labels.csv."""
    required = {"row_key", "target"}
    actual_columns = set(label_evidence.columns)
    missing = required - actual_columns
    unexpected = actual_columns - required
    if missing or unexpected:
        raise CalibrationInputError(
            "Canonical validation labels must contain exactly row_key,target; "
            f"missing={sorted(missing)}, unexpected={sorted(unexpected)}."
        )
    labels = label_evidence.loc[:, ["row_key", "target"]].copy()
    if labels.isna().any().any() or labels["row_key"].duplicated().any():
        raise CalibrationInputError(
            "Canonical validation labels contain missing or duplicate rows."
        )

    expected_keys = [str(value) for value in expected_row_keys]
    expected_tokens = key_tokens(expected_keys)
    actual_keys = labels["row_key"].astype(str).tolist()
    actual_tokens = key_tokens(actual_keys)
    if len(actual_tokens) != len(expected_tokens) or set(actual_tokens) != set(expected_tokens):
        raise CalibrationInputError(
            "Canonical validation-label row keys do not match saved validation membership."
        )

    positions = {key_token(row_key): position for position, row_key in enumerate(expected_keys)}
    labels["row_key"] = actual_keys
    labels["validation_position"] = [
        positions[key_token(row_key)] for row_key in actual_keys
    ]
    target = pd.to_numeric(labels["target"], errors="coerce")
    if target.isna().any() or not target.isin([0, 1]).all():
        raise CalibrationInputError("Canonical validation target labels must be binary 0/1.")
    if target.nunique() != 2:
        raise CalibrationInputError("Canonical validation labels must contain both classes.")
    labels["target_label"] = target.astype(int)
    return labels.sort_values("validation_position").reset_index(drop=True).loc[
        :, ["row_key", "target_label", "validation_position"]
    ]




def validate_prediction_artifact(
    predictions: pd.DataFrame,
    label_evidence: pd.DataFrame,
    expected_row_keys: Sequence[Any],
    duplicate_group_ids: Sequence[Any],
    expected_hashes: Mapping[str, str],
    model_metadata: Mapping[str, Mapping[str, Any]],
) -> pd.DataFrame:
    """Validate training predictions against canonical validation labels by row key."""
    if "split" in predictions.columns and set(predictions["split"].astype(str)) != {
        "validation"
    }:
        raise CalibrationInputError("Prediction artifact contains non-validation predictions.")
    actual_columns = set(predictions.columns)
    missing = set(PREDICTION_COLUMNS) - actual_columns
    unexpected = actual_columns - set(PREDICTION_COLUMNS)
    if missing or unexpected:
        raise CalibrationInputError(
            "Validation predictions must match the training schema; "
            f"missing={sorted(missing)}, unexpected={sorted(unexpected)}."
        )
    data = predictions.copy()
    if data[list(PREDICTION_COLUMNS)].isna().any().any():
        raise CalibrationInputError("Validation prediction artifact contains missing values.")

    candidate_names = set(data["model_name"].astype(str))
    if not candidate_names or candidate_names != set(model_metadata):
        raise CalibrationInputError(
            "Prediction candidates do not exactly match the signed model manifests."
        )

    expected_keys = [str(value) for value in expected_row_keys]
    labels = validate_validation_label_evidence(label_evidence, expected_keys)
    if len(duplicate_group_ids) != len(labels) or pd.isna(duplicate_group_ids).any():
        raise CalibrationInputError("Validation duplicate-group IDs are missing or misaligned.")

    expected_hash_fields = (
        "dataset_sha256",
        "training_split_sha256",
        "validation_split_sha256",
    )
    for field in expected_hash_fields:
        _require_hash(expected_hashes.get(field), field)

    label_records = {
        key_token(row.row_key): (
            int(row.target_label),
            int(row.validation_position),
        )
        for row in labels.itertuples(index=False)
    }
    group_by_key = {
        key_token(row.row_key): duplicate_group_ids[index]
        for index, row in enumerate(labels.itertuples(index=False))
    }
    expected_tokens = set(label_records)

    validated = []
    for model_name in sorted(candidate_names):
        part = data.loc[data["model_name"].astype(str) == model_name].copy()
        canonical_keys = part["row_key"].astype(str).tolist()
        canonical_tokens = key_tokens(canonical_keys)
        if len(canonical_tokens) != len(set(canonical_tokens)):
            raise CalibrationInputError(f"{model_name} has duplicate validation row keys.")
        if set(canonical_tokens) != expected_tokens or len(canonical_tokens) != len(labels):
            raise CalibrationInputError(
                f"{model_name} has missing or unexpected canonical validation row keys."
            )
        part["row_key"] = canonical_keys
        if len(canonical_tokens) != len(set(canonical_tokens)):
            raise CalibrationInputError(f"{model_name} maps to duplicate canonical row keys.")

        positions = pd.to_numeric(part["validation_position"], errors="coerce")
        if positions.isna().any() or not np.equal(positions, positions.astype(int)).all():
            raise CalibrationInputError(f"{model_name} validation positions must be integers.")
        part["validation_position"] = positions.astype(int)
        if part["validation_position"].duplicated().any():
            raise CalibrationInputError(f"{model_name} has duplicate validation positions.")
        if set(part["validation_position"].tolist()) != set(range(len(labels))):
            raise CalibrationInputError(
                f"{model_name} has missing or unexpected validation positions."
            )

        part_labels = []
        part_groups = []
        for row in part.itertuples(index=False):
            token = key_token(row.row_key)
            if token not in label_records:
                raise CalibrationInputError(
                    f"{model_name} contains an unexpected canonical row key {row.row_key}."
                )
            target, expected_position = label_records[token]
            if int(row.validation_position) != expected_position:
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
                    f"validation_labels.csv evidence for {row.row_key}."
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
        if model_name not in model_metadata or not model_metadata[model_name].get(
            "model_manifest_sha256"
        ):
            raise CalibrationInputError(
                f"{model_name} has no checksummed model manifest in the signed handoff."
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
