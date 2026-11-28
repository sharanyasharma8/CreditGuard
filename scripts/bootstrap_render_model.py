"""Download and safely install a pre-approved CreditGuard serving bundle.

The bundle is deliberately external to Git: it contains model binaries and a
portable calibration artifact. No model is installed unless an immutable HTTPS
URL and matching archive SHA256 are explicitly configured. The serving loader
still verifies the model, calibration and approval manifests independently.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import shutil
import stat
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse
from urllib.request import Request, urlopen

SUPPORTED_MODELS = {"logistic_regression", "random_forest", "xgboost"}
MAX_ARCHIVE_BYTES = 1024 * 1024 * 1024
MAX_MEMBER_BYTES = 512 * 1024 * 1024
CHUNK_SIZE = 1024 * 1024


class BundleBootstrapError(RuntimeError):
    """Raised when a remote model bundle fails its integrity or layout checks."""


def _expected_files(model_name: str) -> set[str]:
    return {
        f"models/{model_name}.joblib",
        f"models/{model_name}.manifest.json",
        f"models/calibrated/{model_name}_calibrator.json",
        f"models/calibrated/{model_name}_calibration_manifest.json",
    }


def _validate_digest(value: str) -> str:
    digest = value.strip().lower()
    if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
        raise BundleBootstrapError("MODEL_BUNDLE_SHA256 must be a 64-character SHA256 digest.")
    return digest


def _download(
    url: str,
    destination: Path,
    opener: Callable[..., Any] = urlopen,
) -> str:
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise BundleBootstrapError("MODEL_BUNDLE_URL must be an HTTPS URL.")

    digest = hashlib.sha256()
    total = 0
    request = Request(url, headers={"User-Agent": "CreditGuard-Render-Bootstrap/1.0"})
    try:
        with opener(request, timeout=90) as response, destination.open("wb") as output:
            final_url = response.geturl() if hasattr(response, "geturl") else url
            if urlparse(final_url).scheme != "https":
                raise BundleBootstrapError("Model bundle download redirected away from HTTPS.")
            while block := response.read(CHUNK_SIZE):
                total += len(block)
                if total > MAX_ARCHIVE_BYTES:
                    raise BundleBootstrapError("Model bundle exceeds the 1 GiB download limit.")
                digest.update(block)
                output.write(block)
    except BundleBootstrapError:
        raise
    except Exception as error:
        # Do not include the signed URL in errors or deployment logs.
        raise BundleBootstrapError("Could not download the configured model bundle.") from error
    if total == 0:
        raise BundleBootstrapError("Downloaded model bundle is empty.")
    return digest.hexdigest()


def _extract_verified_bundle(
    archive_path: Path,
    staging_root: Path,
    model_name: str,
) -> list[tuple[Path, Path]]:
    expected = _expected_files(model_name)
    staged: list[tuple[Path, Path]] = []
    try:
        with zipfile.ZipFile(archive_path) as archive:
            seen: set[str] = set()
            total_uncompressed = 0
            for info in archive.infolist():
                name = info.filename
                if info.is_dir():
                    if name not in {"models/", "models/calibrated/"}:
                        raise BundleBootstrapError("Model bundle contains an unexpected directory.")
                    continue
                if name not in expected or name in seen:
                    raise BundleBootstrapError("Model bundle contains unexpected or duplicate files.")
                if info.file_size > MAX_MEMBER_BYTES:
                    raise BundleBootstrapError("A model bundle file exceeds the 512 MiB limit.")
                total_uncompressed += info.file_size
                if total_uncompressed > MAX_ARCHIVE_BYTES:
                    raise BundleBootstrapError("Uncompressed model bundle exceeds the 1 GiB limit.")
                unix_mode = info.external_attr >> 16
                if stat.S_ISLNK(unix_mode):
                    raise BundleBootstrapError("Symbolic links are not allowed in model bundles.")
                seen.add(name)
            if seen != expected:
                missing = sorted(expected - seen)
                raise BundleBootstrapError(
                    f"Model bundle is incomplete; missing files: {missing}."
                )

            for name in sorted(expected):
                relative = Path(*Path(name).parts[1:])
                staged_path = staging_root / relative
                staged_path.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(name, "r") as source, staged_path.open("wb") as target:
                    shutil.copyfileobj(source, target, length=CHUNK_SIZE)
                if staged_path.stat().st_size != archive.getinfo(name).file_size:
                    raise BundleBootstrapError("A model bundle file was truncated during extraction.")
                staged.append((staged_path, relative))
    except BundleBootstrapError:
        raise
    except (OSError, zipfile.BadZipFile, RuntimeError) as error:
        raise BundleBootstrapError("Model bundle is not a valid ZIP archive.") from error
    return staged


def bootstrap_model_bundle(
    *,
    url: str,
    expected_sha256: str,
    model_name: str,
    project_root: Path | str,
    opener: Callable[..., Any] = urlopen,
) -> bool:
    """Install the four files for one selected candidate after archive verification.

    Returns False when no URL is configured, allowing the API to start in its
    explicit not-ready state. A configured but invalid bundle fails startup.
    """
    if not url.strip():
        print("No MODEL_BUNDLE_URL configured; API will start not-ready.")
        return False
    if model_name not in SUPPORTED_MODELS:
        raise BundleBootstrapError(
            "Set MODEL_NAME to an explicitly reviewed candidate before supplying a model bundle."
        )
    expected = _validate_digest(expected_sha256)
    root = Path(project_root).resolve()
    if not root.is_dir():
        raise BundleBootstrapError(f"Project root does not exist: {root}")

    with tempfile.TemporaryDirectory(prefix=".creditguard-render-", dir=root) as temporary:
        temporary_root = Path(temporary)
        archive_path = temporary_root / "model-bundle.zip"
        observed = _download(url, archive_path, opener=opener)
        if not hmac.compare_digest(observed, expected):
            raise BundleBootstrapError("Model bundle archive SHA256 does not match the configured digest.")

        staged = _extract_verified_bundle(
            archive_path,
            temporary_root / "staged",
            model_name,
        )
        model_root = root / "models"
        for staged_path, relative in staged:
            destination = model_root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staged_path, destination)

    print(
        "Installed checksum-verified model bundle: "
        f"model={model_name}, archive_sha256={observed}."
    )
    return True


def main() -> int:
    """Read deployment settings and install the model bundle when configured."""
    root = Path(os.getenv("PROJECT_ROOT", "/app")).resolve()
    try:
        bootstrap_model_bundle(
            url=os.getenv("MODEL_BUNDLE_URL", "").strip(),
            expected_sha256=os.getenv("MODEL_BUNDLE_SHA256", "").strip(),
            model_name=os.getenv("MODEL_NAME", "").strip(),
            project_root=root,
        )
    except BundleBootstrapError as error:
        print(f"Model bundle bootstrap failed: {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
