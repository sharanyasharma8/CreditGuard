"""Fast contract tests for the reproducibility graph and its explicit boundaries."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from scripts import run_training_with_provenance as provenance_runner
from scripts import run_validation_pipeline as validation_pipeline
from scripts.run_training_with_provenance import capture_training_provenance
from scripts.run_validation import run_preflight
from scripts.run_validation_pipeline import build_validation_command

ROOT = Path(__file__).resolve().parents[2]
MODEL_NAMES = ("logistic_regression", "random_forest", "xgboost")


def _write_json(path: Path, value: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")


def _write_file(path: Path, content: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return hashlib.sha256(content).hexdigest()


def _training_fixture(root: Path) -> None:
    raw_sha = _write_file(
        root / "data/raw/default of credit card clients.xls",
        b"synthetic-only-workbook",
    )
    _write_json(
        root / "data/raw/dataset_manifest.json",
        {
            "dataset_sha256": raw_sha,
            "source": "synthetic test fixture",
            "source_url": "https://example.invalid/synthetic",
            "file_name": "synthetic.xls",
            "checksum_note": "Synthetic fixture only.",
        },
    )
    dataframe_sha = "a" * 64
    _write_json(
        root / "data/processed/split_manifest.json",
        {
            "source_dataframe_sha256": dataframe_sha,
            "random_seed": 42,
            "strategy": "synthetic_fixture",
            "row_count": 12,
            "splits": {
                "train": {
                    "membership_sha256": "b" * 64,
                    "row_key_sha256": "c" * 64,
                    "row_count": 7,
                },
                "validation": {
                    "membership_sha256": "d" * 64,
                    "row_key_sha256": "e" * 64,
                    "row_count": 3,
                },
                "test": {
                    "membership_sha256": "f" * 64,
                    "row_key_sha256": "0" * 64,
                    "row_count": 2,
                },
            },
        },
    )
    _write_file(root / "params.yaml", b"reproducibility:\n  random_seed: 42\n")
    _write_file(root / "data/processed/validation_predictions.parquet", b"synthetic-predictions")
    _write_file(
        root / "reports/tables/model_cv_comparison.csv", b"model_name,score\nsynthetic,0.5\n"
    )

    for model_name in MODEL_NAMES:
        artifact_hash = _write_file(
            root / "models" / f"{model_name}.joblib",
            f"synthetic-only:{model_name}".encode("utf-8"),
        )
        _write_json(
            root / "models" / f"{model_name}.manifest.json",
            {
                "model_name": model_name,
                "artifact_sha256": artifact_hash,
                "dataset_sha256": dataframe_sha,
                "mlflow_run_id": f"synthetic-{model_name}",
                "test_data_accessed": False,
                "validation_used_for_search": False,
            },
        )


def test_dvc_graph_uses_existing_stage_interfaces() -> None:
    assert (ROOT / ".dvc" / "config").is_file()
    assert "analytics = false" in (ROOT / ".dvc" / "config").read_text(encoding="utf-8")
    assert (ROOT / ".dvc" / ".gitignore").is_file()
    graph = yaml.safe_load((ROOT / "dvc.yaml").read_text(encoding="utf-8"))["stages"]
    assert set(graph) == {"acquire", "eda", "prepare", "train", "validate"}
    assert "scripts/download_data.py" in graph["acquire"]["cmd"]
    assert "scripts/run_eda.py" in graph["eda"]["cmd"]
    assert "scripts/export_validation_sidecars.py" in graph["prepare"]["cmd"]
    assert "scripts/run_training_with_provenance.py" in graph["train"]["cmd"]
    assert "data/raw/default of credit card clients.xls" in graph["prepare"]["deps"]
    assert "data/processed/split_manifest.json" in graph["train"]["deps"]
    assert "requirements-dev.txt" in graph["train"]["deps"]
    assert "requirements-serve.txt" in graph["train"]["deps"]
    assert "models/logistic_regression.joblib" in graph["train"]["outs"]
    validation = graph["validate"]
    assert "scripts/run_validation_pipeline.py" in validation["cmd"]
    assert "scripts/run_model_decision_diagnostics.py" in validation["deps"]
    assert "src/validation" in validation["deps"]
    assert "data/processed/validation_sidecars" in validation["deps"]
    assert "data/processed/validation_predictions.parquet" in validation["deps"]
    assert "models/xgboost.manifest.json" in validation["deps"]
    assert "validation.bootstrap_resamples" in validation["params"]
    assert "reports/validation/fairness" in validation["outs"]
    assert not any("test_features" in item or "test_labels" in item for item in validation["deps"])


def test_makefile_exposes_available_pipeline_and_blocks_unavailable_stages() -> None:
    data = subprocess.run(
        ["make", "-n", "data"], cwd=ROOT, check=True, capture_output=True, text=True
    )
    assert "dvc repro eda prepare" in data.stdout

    makefile_text = (ROOT / "Makefile").read_text(encoding="utf-8")
    assert "PYTHONPATH=src $(PYTHON) scripts/run_validation.py" in makefile_text

    for target, expected in (
        ("validate", "local-input validation CLI is not integrated"),
        (
            "report",
            "reviewable governance report CLI and refreshed evidence bundle "
            "are not integrated",
        ),
    ):
        result = subprocess.run(
            ["make", target], cwd=ROOT, capture_output=True, text=True, check=False
        )
        assert result.returncode == 2
        assert expected in result.stdout

    all_recipe = makefile_text.partition("\nall:\n")[2]
    assert "$(MAKE) validate" in all_recipe
    assert "$(MAKE) report" in all_recipe
    assert "exit 2" in all_recipe


def test_preflight_is_not_misrepresented_as_validation(tmp_path: Path) -> None:
    result = run_preflight(tmp_path)
    assert result["mode"] == "preflight"
    assert result["test_data_loaded"] is False
    assert result["unavailable"]
    assert "status" not in result or result["status"] != "completed_validation"


def test_training_provenance_hashes_outputs_and_preserves_test_boundary(tmp_path: Path) -> None:
    _training_fixture(tmp_path)
    record = capture_training_provenance(
        tmp_path,
        generated_at_utc="2026-11-29T00:00:00+00:00",
    )

    assert record["status"] == "completed"
    assert record["training"]["test_data_accessed"] is False
    assert record["training"]["validation_used_for_search"] is False
    assert record["training"]["selection_or_champion_declared"] is False
    assert set(record["training"]["candidate_models"]) == set(MODEL_NAMES)
    assert len(record["outputs"]) == 8
    assert record["generated_at_utc"] == "2026-11-29T00:00:00+00:00"


def test_training_provenance_fails_closed_on_test_data_claim(tmp_path: Path) -> None:
    _training_fixture(tmp_path)
    manifest_path = tmp_path / "models/logistic_regression.manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["test_data_accessed"] = True
    _write_json(manifest_path, manifest)

    with pytest.raises(RuntimeError, match="test-data boundary"):
        capture_training_provenance(tmp_path)



def test_training_stage_failure_propagates_without_sealing_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(provenance_runner, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(provenance_runner, "run_training", lambda: 17)

    assert provenance_runner.main() == 17
    assert not (tmp_path / provenance_runner.PROVENANCE_PATH).exists()


def test_training_provenance_rejects_missing_required_input(tmp_path: Path) -> None:
    _training_fixture(tmp_path)
    raw_path = tmp_path / "data/raw/default of credit card clients.xls"
    raw_path.unlink()

    with pytest.raises(FileNotFoundError, match="default of credit card clients.xls"):
        capture_training_provenance(tmp_path)


def test_training_provenance_rejects_non_object_manifest(tmp_path: Path) -> None:
    _training_fixture(tmp_path)
    manifest_path = tmp_path / "data/raw/dataset_manifest.json"
    manifest_path.write_text("[]\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Expected a JSON object"):
        capture_training_provenance(tmp_path)


def test_training_provenance_rejects_changed_model_artifact(tmp_path: Path) -> None:
    _training_fixture(tmp_path)
    artifact_path = tmp_path / "models/logistic_regression.joblib"
    artifact_path.write_bytes(b"tampered synthetic artifact")

    with pytest.raises(RuntimeError, match="Artifact checksum mismatch"):
        capture_training_provenance(tmp_path)


def test_training_provenance_rejects_model_dataset_lineage_mismatch(
    tmp_path: Path,
) -> None:
    _training_fixture(tmp_path)
    manifest_path = tmp_path / "models/logistic_regression.manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["dataset_sha256"] = "9" * 64
    _write_json(manifest_path, manifest)

    with pytest.raises(RuntimeError, match="Source dataset lineage mismatch"):
        capture_training_provenance(tmp_path)



def test_synthetic_dvc_clean_checkout_and_parameter_invalidation(tmp_path: Path) -> None:
    """Exercise DVC in a fresh, network-free fixture with no test outcomes."""
    project = tmp_path / "synthetic-project"
    project.mkdir()
    subprocess.run(
        ["dvc", "init", "--no-scm", "--quiet"],
        cwd=project,
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["dvc", "config", "core.analytics", "false"],
        cwd=project,
        check=True,
        capture_output=True,
        text=True,
    )

    (project / "scripts").mkdir()
    (project / "params.yaml").write_text(
        "reproducibility:\n  random_seed: 42\n", encoding="utf-8"
    )
    (project / "scripts/stage.py").write_text(
        "from __future__ import annotations\n"
        "import hashlib\n"
        "import json\n"
        "import sys\n"
        "from pathlib import Path\n"
        "import yaml\n"
        "root = Path(__file__).resolve().parents[1]\n"
        "stage = sys.argv[1]\n"
        "seed = yaml.safe_load((root / 'params.yaml').read_text())"
        "['reproducibility']['random_seed']\n"
        "if stage == 'acquire':\n"
        "    target = root / 'data/raw/input.txt'\n"
        "    target.parent.mkdir(parents=True, exist_ok=True)\n"
        "    target.write_text('synthetic fixture only\\n')\n"
        "elif stage == 'prepare':\n"
        "    source = (root / 'data/raw/input.txt').read_text()\n"
        "    target = root / 'data/processed/prepared.txt'\n"
        "    target.parent.mkdir(parents=True, exist_ok=True)\n"
        "    target.write_text(source + f'seed={seed}\\n')\n"
        "elif stage == 'train':\n"
        "    source = (root / 'data/processed/prepared.txt').read_bytes()\n"
        "    record = {'input_sha256': hashlib.sha256(source).hexdigest(), "
        "'seed': seed, 'test_data_accessed': False}\n"
        "    target = root / 'models/synthetic-provenance.json'\n"
        "    target.parent.mkdir(parents=True, exist_ok=True)\n"
        "    target.write_text(json.dumps(record, sort_keys=True) + '\\n')\n"
        "else:\n"
        "    raise SystemExit(f'unknown stage: {stage}')\n",
        encoding="utf-8",
    )
    (project / "dvc.yaml").write_text(
        "stages:\n"
        "  acquire:\n"
        "    cmd: python scripts/stage.py acquire\n"
        "    deps: [scripts/stage.py]\n"
        "    outs: [data/raw/input.txt]\n"
        "  prepare:\n"
        "    cmd: python scripts/stage.py prepare\n"
        "    deps: [scripts/stage.py, data/raw/input.txt]\n"
        "    params: [reproducibility.random_seed]\n"
        "    outs: [data/processed/prepared.txt]\n"
        "  train:\n"
        "    cmd: python scripts/stage.py train\n"
        "    deps: [scripts/stage.py, data/processed/prepared.txt]\n"
        "    params: [reproducibility.random_seed]\n"
        "    outs: [models/synthetic-provenance.json]\n",
        encoding="utf-8",
    )

    subprocess.run(
        ["dvc", "repro", "train"],
        cwd=project,
        check=True,
        capture_output=True,
        text=True,
    )
    assert (project / "dvc.lock").is_file()
    model_record = json.loads(
        (project / "models/synthetic-provenance.json").read_text(encoding="utf-8")
    )
    assert model_record["test_data_accessed"] is False
    assert model_record["seed"] == 42

    clean_checkout = tmp_path / "clean-checkout"
    clean_checkout.mkdir()
    for relative in (
        ".dvc/config",
        "dvc.yaml",
        "dvc.lock",
        "params.yaml",
        "scripts/stage.py",
    ):
        source = project / relative
        destination = clean_checkout / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)

    subprocess.run(
        ["dvc", "repro", "train"],
        cwd=clean_checkout,
        check=True,
        capture_output=True,
        text=True,
    )
    clean_record = json.loads(
        (clean_checkout / "models/synthetic-provenance.json").read_text(
            encoding="utf-8"
        )
    )
    assert clean_record["test_data_accessed"] is False
    assert clean_record["seed"] == 42

    params_path = clean_checkout / "params.yaml"
    params_path.write_text(
        "reproducibility:\n  random_seed: 43\n", encoding="utf-8"
    )
    changed = subprocess.run(
        ["dvc", "status", "--json"],
        cwd=clean_checkout,
        check=False,
        capture_output=True,
        text=True,
    )
    assert changed.returncode == 0, changed.stderr
    changed_stages = json.loads(changed.stdout or "{}")
    assert {"prepare", "train"}.issubset(changed_stages), changed_stages

    params_path.write_text(
        "reproducibility:\n  random_seed: 42\n", encoding="utf-8"
    )
    restored = subprocess.run(
        ["dvc", "status", "--json"],
        cwd=clean_checkout,
        check=True,
        capture_output=True,
        text=True,
    )
    restored_stages = json.loads(restored.stdout or "{}")
    assert not {"prepare", "train"}.intersection(restored_stages), restored_stages



def test_validation_command_is_blocked_until_domain_interface_is_integrated(
    tmp_path: Path,
) -> None:
    (tmp_path / "params.yaml").write_text(
        "reproducibility:\n  random_seed: 42\n"
        "validation:\n  bootstrap_resamples: 1000\n",
        encoding="utf-8",
    )

    with pytest.raises(FileNotFoundError, match="PR #38"):
        build_validation_command(tmp_path)


def test_validation_command_uses_tracked_seed_and_bootstrap_parameters(
    tmp_path: Path,
) -> None:
    for relative in (
        "scripts/run_model_decision_diagnostics.py",
        "src/validation/decision_diagnostics.py",
        "src/validation/fairness.py",
    ):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# synthetic interface fixture\n", encoding="utf-8")
    (tmp_path / "params.yaml").write_text(
        "reproducibility:\n  random_seed: 17\n"
        "validation:\n  bootstrap_resamples: 250\n",
        encoding="utf-8",
    )

    command = build_validation_command(tmp_path)
    assert "--input-mode" in command
    assert command[command.index("--input-mode") + 1] == "local"
    assert command[command.index("--bootstrap-resamples") + 1] == "250"
    assert command[command.index("--seed") + 1] == "17"
    assert command[command.index("--project-root") + 1] == str(tmp_path.resolve())



def test_validation_cli_failure_status_propagates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for relative in (
        "scripts/run_model_decision_diagnostics.py",
        "src/validation/decision_diagnostics.py",
        "src/validation/fairness.py",
    ):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# synthetic interface fixture\\n", encoding="utf-8")
    (tmp_path / "params.yaml").write_text(
        "reproducibility:\\n  random_seed: 42\\n"
        "validation:\\n  bootstrap_resamples: 1000\\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(validation_pipeline, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(
        validation_pipeline.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args=[], returncode=17),
    )

    assert validation_pipeline.main() == 17
