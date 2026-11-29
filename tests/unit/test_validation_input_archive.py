"""Tests for checksum-pinned allow-list extraction of real validation inputs."""
from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from scripts.prepare_independent_validation_inputs import (
    ArchivePreparationError,
    DATA_MEMBERS,
    MODEL_MEMBERS,
    prepare_inputs,
)

MODEL_SHA = "a" * 64


def _write_archive(path: Path, members: dict[str, bytes]) -> str:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _archives(tmp_path: Path) -> tuple[Path, Path, str, str]:
    model_members = {name: b"model-metadata-or-bytes" for name in MODEL_MEMBERS}
    model_members["data/processed/validation_predictions.parquet"] = b"must not extract"
    data_members = {name: b"approved-sidecar-bytes" for name in DATA_MEMBERS}
    data_members[
        "data/processed/validation_sidecars/validation_sensitive_attributes.csv"
    ] = b"must not extract"
    model_zip = tmp_path / "models.zip"
    data_zip = tmp_path / "data.zip"
    model_hash = _write_archive(model_zip, model_members)
    data_hash = _write_archive(data_zip, data_members)
    return model_zip, data_zip, model_hash, data_hash


def test_extracts_only_approved_model_and_train_validation_files(tmp_path: Path) -> None:
    model_zip, data_zip, model_hash, data_hash = _archives(tmp_path)
    output = tmp_path / "prepared"

    result = prepare_inputs(
        model_archive=model_zip,
        data_archive=data_zip,
        output_dir=output,
        model_archive_sha256=model_hash,
        data_archive_sha256=data_hash,
        model_artifact_ref="46134589735:15260620104",
        data_artifact_ref="46147611839:15264840781",
    )

    assert result["extracted_file_count"] == 13
    assert result["sensitive_attribute_sidecars_extracted"] is False
    assert result["saved_validation_predictions_extracted"] is False
    assert not list(output.rglob("*sensitive_attributes.csv"))
    assert not list(output.rglob("*validation_predictions.parquet"))
    assert (output / "approved_inputs/models/logistic_regression.joblib").is_file()
    assert (output / "approved_inputs/sidecars/validation_features.csv").is_file()
    evidence = json.loads((output / "approved_input_archives.json").read_text())
    assert evidence["model_archive_sha256"] == model_hash


def test_rejects_archive_checksum_mismatch_before_extracting(tmp_path: Path) -> None:
    model_zip, data_zip, _, data_hash = _archives(tmp_path)

    with pytest.raises(ArchivePreparationError, match="SHA256 mismatch"):
        prepare_inputs(
            model_archive=model_zip,
            data_archive=data_zip,
            output_dir=tmp_path / "prepared",
            model_archive_sha256=MODEL_SHA,
            data_archive_sha256=data_hash,
            model_artifact_ref="run:artifact",
            data_artifact_ref="run:artifact",
        )

    assert not (tmp_path / "prepared/approved_inputs/models").exists()


def test_rejects_incomplete_archive_without_partial_evidence(tmp_path: Path) -> None:
    model_zip, _, model_hash, _ = _archives(tmp_path)
    incomplete = tmp_path / "incomplete.zip"
    incomplete_hash = _write_archive(incomplete, {DATA_MEMBERS[0]: b"only one file"})

    with pytest.raises(ArchivePreparationError, match="missing required"):
        prepare_inputs(
            model_archive=model_zip,
            data_archive=incomplete,
            output_dir=tmp_path / "prepared",
            model_archive_sha256=model_hash,
            data_archive_sha256=incomplete_hash,
            model_artifact_ref="run:artifact",
            data_artifact_ref="run:artifact",
        )

    assert not (tmp_path / "prepared").exists()
