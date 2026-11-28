"""Tests for checksum-verified Render model-bundle bootstrap."""

from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path

import pytest


MODEL_FILES = {
    "models/random_forest.joblib": b"synthetic-model",
    "models/random_forest.manifest.json": b'{"model_name":"random_forest"}',
    "models/calibrated/random_forest_calibrator.json": b'{"method":"none"}',
    "models/calibrated/random_forest_calibration_manifest.json": b'{"serving_approved":false}',
}


def _bootstrap_module():
    """Import the script under test without mixing local and third-party isort groups."""
    from scripts.bootstrap_render_model import BundleBootstrapError, bootstrap_model_bundle

    return BundleBootstrapError, bootstrap_model_bundle


def _bundle(files: dict[str, bytes] = MODEL_FILES) -> bytes:
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return output.getvalue()


def _opener(payload: bytes):
    def open_url(_request, timeout=90):
        assert timeout == 90
        return io.BytesIO(payload)

    return open_url


def test_no_model_url_leaves_project_without_model_artifacts(tmp_path: Path):
    _, bootstrap_model_bundle = _bootstrap_module()
    assert bootstrap_model_bundle(
        url="",
        expected_sha256="",
        model_name="",
        project_root=tmp_path,
        opener=_opener(b""),
    ) is False
    assert not (tmp_path / "models").exists()


def test_verified_archive_installs_only_selected_candidate_files(tmp_path: Path):
    _, bootstrap_model_bundle = _bootstrap_module()
    payload = _bundle()
    digest = hashlib.sha256(payload).hexdigest()

    installed = bootstrap_model_bundle(
        url="https://artifacts.example.test/creditguard-model.zip",
        expected_sha256=digest,
        model_name="random_forest",
        project_root=tmp_path,
        opener=_opener(payload),
    )

    assert installed is True
    for name, expected in MODEL_FILES.items():
        assert (tmp_path / name.removeprefix("models/")).read_bytes() == expected
    assert sorted(path.name for path in (tmp_path / "models").iterdir()) == [
        "calibrated",
        "random_forest.joblib",
        "random_forest.manifest.json",
    ]


def test_archive_digest_mismatch_fails_before_installation(tmp_path: Path):
    BundleBootstrapError, bootstrap_model_bundle = _bootstrap_module()
    payload = _bundle()
    with pytest.raises(BundleBootstrapError, match="SHA256"):
        bootstrap_model_bundle(
            url="https://artifacts.example.test/creditguard-model.zip",
            expected_sha256="0" * 64,
            model_name="random_forest",
            project_root=tmp_path,
            opener=_opener(payload),
        )
    assert not (tmp_path / "models").exists()


def test_unexpected_archive_file_is_rejected(tmp_path: Path):
    BundleBootstrapError, bootstrap_model_bundle = _bootstrap_module()
    payload = _bundle({**MODEL_FILES, "models/unrelated.csv": b"not a model"})
    digest = hashlib.sha256(payload).hexdigest()
    with pytest.raises(BundleBootstrapError, match="unexpected"):
        bootstrap_model_bundle(
            url="https://artifacts.example.test/creditguard-model.zip",
            expected_sha256=digest,
            model_name="random_forest",
            project_root=tmp_path,
            opener=_opener(payload),
        )
    assert not (tmp_path / "models").exists()


def test_invalid_digest_and_candidate_are_rejected(tmp_path: Path):
    BundleBootstrapError, bootstrap_model_bundle = _bootstrap_module()
    with pytest.raises(BundleBootstrapError, match="64-character"):
        bootstrap_model_bundle(
            url="https://artifacts.example.test/creditguard-model.zip",
            expected_sha256="bad-digest",
            model_name="random_forest",
            project_root=tmp_path,
            opener=_opener(b"archive"),
        )
    with pytest.raises(BundleBootstrapError, match="MODEL_NAME"):
        bootstrap_model_bundle(
            url="https://artifacts.example.test/creditguard-model.zip",
            expected_sha256="0" * 64,
            model_name="",
            project_root=tmp_path,
            opener=_opener(b"archive"),
        )


def test_non_https_bundle_url_is_rejected(tmp_path: Path):
    BundleBootstrapError, bootstrap_model_bundle = _bootstrap_module()
    payload = _bundle()
    with pytest.raises(BundleBootstrapError, match="HTTPS"):
        bootstrap_model_bundle(
            url="http://artifacts.example.test/creditguard-model.zip",
            expected_sha256=hashlib.sha256(payload).hexdigest(),
            model_name="random_forest",
            project_root=tmp_path,
            opener=_opener(payload),
        )
