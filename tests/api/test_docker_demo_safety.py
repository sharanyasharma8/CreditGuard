"""Safety checks for the disposable Docker demo artifact staging helper."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SCRIPT_PATH = Path(__file__).with_name("prepare_docker_demo.py")
SPEC = importlib.util.spec_from_file_location("prepare_docker_demo", SCRIPT_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("Could not load the Docker demo helper for safety tests.")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
prepare = MODULE.prepare


def test_demo_refuses_to_overwrite_existing_env_file(tmp_path: Path) -> None:
    models_dir = tmp_path / "synthetic-models"
    env_file = tmp_path / "local.env"
    request_file = tmp_path / "request.json"
    original = "API_KEY=operator-secret\n"
    env_file.write_text(original, encoding="utf-8")

    with pytest.raises(FileExistsError, match="Refusing to overwrite existing environment"):
        prepare(models_dir, env_file, request_file)

    assert env_file.read_text(encoding="utf-8") == original
    assert not models_dir.exists()
    assert not request_file.exists()


def test_demo_refuses_to_overwrite_existing_model_artifact(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    existing_model = models_dir / "logistic_regression.joblib"
    original = b"real-candidate-artifact-placeholder"
    existing_model.write_bytes(original)
    env_file = tmp_path / "demo.env"
    request_file = tmp_path / "request.json"

    with pytest.raises(FileExistsError, match="Refusing to overwrite files in model staging"):
        prepare(models_dir, env_file, request_file)

    assert existing_model.read_bytes() == original
    assert not env_file.exists()
    assert not request_file.exists()



def test_demo_refuses_to_overwrite_existing_request_file(tmp_path: Path) -> None:
    models_dir = tmp_path / "synthetic-models"
    env_file = tmp_path / "demo.env"
    request_file = tmp_path / "request.json"
    original = '{"keep": true}\n'
    request_file.write_text(original, encoding="utf-8")

    with pytest.raises(FileExistsError, match="Refusing to overwrite existing request file"):
        prepare(models_dir, env_file, request_file)

    assert request_file.read_text(encoding="utf-8") == original
    assert not models_dir.exists()
    assert not env_file.exists()


def test_demo_writes_compose_mount_paths_into_temporary_env(tmp_path: Path) -> None:
    models_dir = tmp_path / "synthetic-models"
    env_file = tmp_path / "demo.env"
    request_file = tmp_path / "request.json"

    prepare(models_dir, env_file, request_file)

    variables = dict(
        line.split("=", maxsplit=1)
        for line in env_file.read_text(encoding="utf-8").splitlines()
        if line and not line.startswith("#")
    )
    assert variables["SERVING_ENV_FILE"] == str(env_file.resolve())
    assert variables["MODEL_ARTIFACTS_DIR"] == str(models_dir.resolve())
    assert (models_dir / "logistic_regression.joblib").is_file()
    assert (models_dir / "calibrated/logistic_regression_calibrator.json").is_file()
    assert request_file.is_file()



def test_real_model_directory_is_excluded_from_docker_build_context() -> None:
    root = SCRIPT_PATH.parents[2]
    ignored = (root / ".dockerignore").read_text(encoding="utf-8").splitlines()
    dockerfile = (root / "Dockerfile").read_text(encoding="utf-8")

    assert "models/" in ignored
    assert "COPY models/" not in dockerfile
    assert "COPY --chown=creditguard:creditguard models/" not in dockerfile
