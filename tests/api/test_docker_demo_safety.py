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
