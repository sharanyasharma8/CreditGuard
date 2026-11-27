"""Network-free tests for the UCI dataset acquisition utilities."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts.download_data import (
    DATASET_FILENAME,
    DatasetDownloadError,
    download_dataset,
    sha256_file,
)

XLS_SIGNATURE = bytes.fromhex("D0CF11E0A1B11AE1")


class FakeResponse(io.BytesIO):
    """Minimal context-manager response compatible with urllib.urlopen."""

    status = 200

    def __init__(self, content: bytes) -> None:
        super().__init__(content)
        self.headers = {"Content-Length": str(len(content))}

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def make_uci_zip(payload: bytes = XLS_SIGNATURE + b"test-workbook") -> bytes:
    """Create a tiny ZIP fixture with one XLS-named member."""
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(f"uci-folder/{DATASET_FILENAME}", payload)
        archive.writestr("uci-folder/readme.txt", "fixture")
    return output.getvalue()


def test_download_extracts_original_xls_and_records_hash(tmp_path: Path) -> None:
    archive_bytes = make_uci_zip()
    with patch(
        "scripts.download_data.urllib.request.urlopen",
        return_value=FakeResponse(archive_bytes),
    ):
        manifest_path = download_dataset(tmp_path)

    dataset_path = tmp_path / DATASET_FILENAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert dataset_path.read_bytes() == XLS_SIGNATURE + b"test-workbook"
    assert manifest["dataset_sha256"] == sha256_file(dataset_path)
    assert manifest["archive_sha256"]
    assert manifest["license"].startswith("Creative Commons Attribution 4.0")
    assert manifest["archive_member"].endswith(DATASET_FILENAME)


def test_valid_existing_dataset_is_not_downloaded_again(tmp_path: Path) -> None:
    archive_bytes = make_uci_zip()
    with patch(
        "scripts.download_data.urllib.request.urlopen",
        return_value=FakeResponse(archive_bytes),
    ):
        manifest_path = download_dataset(tmp_path)

    with patch(
        "scripts.download_data.urllib.request.urlopen",
        side_effect=AssertionError("A verified existing file must not be downloaded again."),
    ):
        second_manifest = download_dataset(tmp_path)

    assert second_manifest == manifest_path


def test_existing_file_without_manifest_is_preserved(tmp_path: Path) -> None:
    existing = tmp_path / DATASET_FILENAME
    existing.write_bytes(b"unverified-existing-file")

    with pytest.raises(DatasetDownloadError, match="without"):
        download_dataset(tmp_path)

    assert existing.read_bytes() == b"unverified-existing-file"


def test_invalid_zip_does_not_create_dataset(tmp_path: Path) -> None:
    with patch(
        "scripts.download_data.urllib.request.urlopen",
        return_value=FakeResponse(b"not-a-zip"),
    ):
        with pytest.raises(DatasetDownloadError, match="valid ZIP"):
            download_dataset(tmp_path)

    assert not (tmp_path / DATASET_FILENAME).exists()
