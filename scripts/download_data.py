"""Download the official UCI Default of Credit Card Clients source archive.

The original XLS workbook is extracted byte-for-byte from UCI's ZIP archive.
No row, column, or value is changed by this acquisition step.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import tempfile
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO

LOGGER = logging.getLogger(__name__)

UCI_DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/350/"
    "default%2Bof%2Bcredit%2Bcard%2Bclients.zip"
)
DATASET_FILENAME = "default of credit card clients.xls"
MANIFEST_FILENAME = "dataset_manifest.json"
MAX_ARCHIVE_BYTES = 25 * 1024 * 1024
CHUNK_SIZE = 1024 * 64
XLS_OLE_SIGNATURE = bytes.fromhex("D0CF11E0A1B11AE1")


class DatasetDownloadError(RuntimeError):
    """Raised when the official dataset cannot be safely acquired."""


def sha256_file(path: Path) -> str:
    """Return the SHA256 checksum of a file, reading it in bounded chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_stream(source: BinaryIO, destination: Path) -> tuple[str, int]:
    """Copy a binary stream to destination while calculating SHA256 and size."""
    digest = hashlib.sha256()
    size = 0
    with destination.open("wb") as output:
        while True:
            chunk = source.read(CHUNK_SIZE)
            if not chunk:
                break
            size += len(chunk)
            if size > MAX_ARCHIVE_BYTES:
                raise DatasetDownloadError(
                    f"UCI archive exceeds the {MAX_ARCHIVE_BYTES}-byte safety limit."
                )
            digest.update(chunk)
            output.write(chunk)
        output.flush()
        os.fsync(output.fileno())
    if size == 0:
        raise DatasetDownloadError("UCI returned an empty response.")
    return digest.hexdigest(), size


def _verified_existing_file(dataset_path: Path, manifest_path: Path) -> bool:
    """Return True only when an existing dataset matches its recorded checksum."""
    if not dataset_path.exists():
        return False
    if not manifest_path.exists():
        raise DatasetDownloadError(
            f"{dataset_path} exists without {manifest_path}. "
            "Inspect it manually or rerun with --force to replace it."
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        recorded_hash = manifest["dataset_sha256"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as error:
        raise DatasetDownloadError(
            f"Existing manifest {manifest_path} is unreadable. "
            "Inspect it manually or use --force."
        ) from error

    actual_hash = sha256_file(dataset_path)
    if actual_hash != recorded_hash:
        raise DatasetDownloadError(
            "Existing raw dataset does not match its manifest checksum. "
            "Preserving it; inspect the file or rerun with --force."
        )
    return True


def _download_archive(url: str, archive_path: Path, timeout: int) -> tuple[str, int]:
    """Stream the UCI archive to disk, checking response status and size."""
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "CreditGuard educational data acquisition/1.0"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status = getattr(response, "status", 200)
            if status != 200:
                raise DatasetDownloadError(f"UCI returned HTTP status {status}.")
            content_length = response.headers.get("Content-Length")
            if content_length is not None and int(content_length) > MAX_ARCHIVE_BYTES:
                raise DatasetDownloadError(
                    f"UCI archive exceeds the {MAX_ARCHIVE_BYTES}-byte safety limit."
                )
            archive_hash, archive_size = _sha256_stream(response, archive_path)
            if content_length is not None and archive_size != int(content_length):
                raise DatasetDownloadError(
                    "Downloaded archive size does not match the HTTP Content-Length."
                )
            return archive_hash, archive_size
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as error:
        if isinstance(error, DatasetDownloadError):
            raise
        raise DatasetDownloadError(
            f"Unable to download the official UCI archive: {error}"
        ) from error


def _extract_original_xls(archive_path: Path, destination: Path) -> tuple[str, int, str]:
    """Extract exactly one XLS member without extracting arbitrary archive paths."""
    try:
        with zipfile.ZipFile(archive_path) as archive:
            candidates = [
                item for item in archive.infolist()
                if not item.is_dir() and item.filename.lower().endswith(".xls")
            ]
            if len(candidates) != 1:
                raise DatasetDownloadError(
                    f"Expected exactly one XLS workbook in UCI archive; found {len(candidates)}."
                )
            member = candidates[0]
            if member.file_size <= 0 or member.file_size > MAX_ARCHIVE_BYTES:
                raise DatasetDownloadError("The XLS workbook has an invalid or excessive size.")

            with archive.open(member) as source, destination.open("wb") as output:
                digest = hashlib.sha256()
                size = 0
                while True:
                    chunk = source.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > MAX_ARCHIVE_BYTES:
                        raise DatasetDownloadError("Extracted workbook exceeds size limit.")
                    digest.update(chunk)
                    output.write(chunk)
                output.flush()
                os.fsync(output.fileno())

            if size != member.file_size:
                raise DatasetDownloadError("Extracted XLS size does not match ZIP metadata.")
            with destination.open("rb") as extracted:
                signature = extracted.read(len(XLS_OLE_SIGNATURE))
            if signature != XLS_OLE_SIGNATURE:
                raise DatasetDownloadError(
                    "Extracted file does not have the expected legacy XLS signature."
                )
            return digest.hexdigest(), size, member.filename
    except zipfile.BadZipFile as error:
        raise DatasetDownloadError(
            "The downloaded UCI response is not a valid ZIP archive."
        ) from error


def download_dataset(
    output_dir: Path | None = None,
    *,
    force: bool = False,
    timeout: int = 60,
) -> Path:
    """Download and verify the official UCI XLS workbook; return its manifest path."""
    project_root = Path(__file__).resolve().parents[1]
    target_dir = output_dir or project_root / "data" / "raw"
    target_dir.mkdir(parents=True, exist_ok=True)

    dataset_path = target_dir / DATASET_FILENAME
    manifest_path = target_dir / MANIFEST_FILENAME

    if not force and _verified_existing_file(dataset_path, manifest_path):
        LOGGER.info("Existing dataset checksum matches manifest; no download needed.")
        return manifest_path

    with tempfile.TemporaryDirectory(prefix="creditguard_uci_", dir=target_dir) as temp_name:
        temp_dir = Path(temp_name)
        archive_path = temp_dir / "uci_dataset.zip"
        extracted_path = temp_dir / DATASET_FILENAME

        archive_hash, archive_size = _download_archive(
            UCI_DATASET_URL, archive_path, timeout
        )
        dataset_hash, dataset_size, archive_member = _extract_original_xls(
            archive_path, extracted_path
        )

        # Replace the raw data only after the archive and extracted workbook validate.
        os.replace(extracted_path, dataset_path)
        manifest = {
            "dataset_name": "Default of Credit Card Clients",
            "source": "UCI Machine Learning Repository, dataset 350",
            "source_url": UCI_DATASET_URL,
            "dataset_page": (
                "https://archive.ics.uci.edu/dataset/350/"
                "default%2Bof%2Bcredit%2Bcard%2Bclients"
            ),
            "archive_member": archive_member,
            "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
            "archive_size_bytes": archive_size,
            "archive_sha256": archive_hash,
            "file_name": DATASET_FILENAME,
            "file_size_bytes": dataset_size,
            "dataset_sha256": dataset_hash,
            "checksum_note": (
                "UCI does not publish an authoritative SHA256 checksum on the dataset page. "
                "These hashes identify the bytes retrieved and support later local integrity "
                "checks; they do not independently prove source authenticity."
            ),
            "citation": (
                "Yeh, I. (2009). Default of Credit Card Clients [Dataset]. "
                "UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H."
            ),
            "license": "Creative Commons Attribution 4.0 International (CC BY 4.0)",
        }

        manifest_temp = temp_dir / MANIFEST_FILENAME
        manifest_temp.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(manifest_temp, manifest_path)

    LOGGER.info("Downloaded original XLS workbook to %s", dataset_path)
    LOGGER.info("Dataset SHA256: %s", dataset_hash)
    return manifest_path


def main() -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: repository data/raw/).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace an existing raw file after a fresh successful download.",
    )
    parser.add_argument("--timeout", type=int, default=60)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        manifest_path = download_dataset(
            args.output_dir, force=args.force, timeout=args.timeout
        )
    except DatasetDownloadError as error:
        LOGGER.error("%s", error)
        return 1
    LOGGER.info("Acquisition manifest: %s", manifest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
