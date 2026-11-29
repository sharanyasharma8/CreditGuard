"""Selectively unpack the approved, frozen CreditGuard validation artifacts.

The upstream ZIP files also contain files outside this workstream's read boundary.
Only the exact allow-list below is ever opened or copied from those archives.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import stat
import tempfile
import zipfile
from pathlib import Path
from typing import Any

MODEL_MEMBERS = tuple(
    member
    for candidate in ("logistic_regression", "random_forest", "xgboost")
    for member in (
        f"models/{candidate}.joblib",
        f"models/{candidate}.manifest.json",
    )
)
SIDECAR_FILENAMES = (
    "train_features.csv",
    "train_labels.csv",
    "train_duplicate_groups.csv",
    "validation_features.csv",
    "validation_labels.csv",
    "validation_duplicate_groups.csv",
    "validation_sidecar_manifest.json",
)
DATA_MEMBERS = tuple(
    f"data/processed/validation_sidecars/{filename}"
    for filename in SIDECAR_FILENAMES
)


class ArchivePreparationError(ValueError):
    """Raised when an approved artifact package cannot be safely prepared."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _extract_allowlist(
    archive_path: Path,
    destination: Path,
    members: tuple[str, ...],
    output_subdirectory: str,
    expected_archive_sha256: str,
) -> dict[str, str]:
    if not archive_path.is_file():
        raise ArchivePreparationError(f"Artifact archive not found: {archive_path}")
    actual_archive_sha256 = sha256_file(archive_path)
    if actual_archive_sha256 != expected_archive_sha256:
        raise ArchivePreparationError(
            f"Artifact archive SHA256 mismatch: expected {expected_archive_sha256}, "
            f"received {actual_archive_sha256}."
        )

    extracted_hashes: dict[str, str] = {}
    try:
        with zipfile.ZipFile(archive_path) as archive:
            available: dict[str, zipfile.ZipInfo] = {}
            for info in archive.infolist():
                if info.filename in available:
                    raise ArchivePreparationError(
                        f"Artifact archive contains duplicate member: {info.filename}"
                    )
                available[info.filename] = info

            missing = sorted(set(members) - set(available))
            if missing:
                raise ArchivePreparationError(
                    f"Artifact archive is missing required allow-listed members: {missing}"
                )

            for member in members:
                info = available[member]
                mode = info.external_attr >> 16
                if stat.S_ISLNK(mode) or info.is_dir():
                    raise ArchivePreparationError(
                        f"Allow-listed archive member must be a regular file: {member}"
                    )
                if info.file_size <= 0:
                    raise ArchivePreparationError(
                        f"Allow-listed archive member is empty: {member}"
                    )
                if member.startswith("models/"):
                    target = destination / output_subdirectory / "models" / Path(member).name
                else:
                    target = (
                        destination / output_subdirectory / "sidecars" / Path(member).name
                    )
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(info, "r") as source, target.open("xb") as output:
                    for chunk in iter(lambda: source.read(1024 * 1024), b""):
                        output.write(chunk)
                extracted_hashes[member] = sha256_file(target)
    except (OSError, zipfile.BadZipFile, RuntimeError) as error:
        raise ArchivePreparationError(
            f"Could not read approved files from {archive_path.name}: {error}"
        ) from error
    return extracted_hashes


def prepare_inputs(
    *,
    model_archive: Path,
    data_archive: Path,
    output_dir: Path,
    model_archive_sha256: str,
    data_archive_sha256: str,
    model_artifact_ref: str,
    data_artifact_ref: str,
) -> dict[str, Any]:
    """Verify two frozen package checksums and extract only the permitted files."""
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ArchivePreparationError(f"Output directory must be new or empty: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="creditguard-validation-inputs-") as staging:
        staging_dir = Path(staging)
        model_hashes = _extract_allowlist(
            model_archive,
            staging_dir,
            MODEL_MEMBERS,
            "approved_inputs",
            model_archive_sha256,
        )
        data_hashes = _extract_allowlist(
            data_archive,
            staging_dir,
            DATA_MEMBERS,
            "approved_inputs",
            data_archive_sha256,
        )
        shutil.copytree(staging_dir, output_dir, dirs_exist_ok=True)
    evidence = {
        "schema_version": 1,
        "model_artifact_ref": model_artifact_ref,
        "data_artifact_ref": data_artifact_ref,
        "model_archive_sha256": model_archive_sha256,
        "data_archive_sha256": data_archive_sha256,
        "extracted_member_sha256": {**model_hashes, **data_hashes},
        "extracted_file_count": len(model_hashes) + len(data_hashes),
        "sensitive_attribute_sidecars_extracted": False,
        "saved_validation_predictions_extracted": False,
        "split_indices_extracted": False,
        "final_test_data_extracted": False,
    }
    evidence_path = output_dir / "approved_input_archives.json"
    evidence_path.write_text(
        json.dumps(evidence, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return evidence


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-archive", type=Path, required=True)
    parser.add_argument("--data-archive", type=Path, required=True)
    parser.add_argument("--model-archive-sha256", required=True)
    parser.add_argument("--data-archive-sha256", required=True)
    parser.add_argument("--model-artifact-ref", required=True)
    parser.add_argument("--data-artifact-ref", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        evidence = prepare_inputs(
            model_archive=args.model_archive.expanduser().resolve(),
            data_archive=args.data_archive.expanduser().resolve(),
            output_dir=args.output_dir.expanduser().resolve(),
            model_archive_sha256=args.model_archive_sha256,
            data_archive_sha256=args.data_archive_sha256,
            model_artifact_ref=args.model_artifact_ref,
            data_artifact_ref=args.data_artifact_ref,
        )
    except (ArchivePreparationError, OSError) as error:
        parser.exit(2, f"BLOCKED: {error}\n")
    print(json.dumps(evidence, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
