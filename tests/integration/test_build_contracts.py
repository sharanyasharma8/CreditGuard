"""Fast contract tests for the reproducibility graph and its explicit boundaries."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest
import yaml

from scripts import run_training_with_provenance as provenance_runner
from scripts.run_training_with_provenance import capture_training_provenance
from scripts.run_validation import run_preflight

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
    assert set(graph) == {"acquire", "eda", "prepare", "train"}
    assert "scripts/download_data.py" in graph["acquire"]["cmd"]
    assert "scripts/run_eda.py" in graph["eda"]["cmd"]
    assert "scripts/export_validation_sidecars.py" in graph["prepare"]["cmd"]
    assert "scripts/run_training_with_provenance.py" in graph["train"]["cmd"]
    assert "data/raw/default of credit card clients.xls" in graph["prepare"]["deps"]
    assert "data/processed/split_manifest.json" in graph["train"]["deps"]
    assert "requirements-dev.txt" in graph["train"]["deps"]
    assert "requirements-serve.txt" in graph["train"]["deps"]
    assert "models/logistic_regression.joblib" in graph["train"]["outs"]


def test_makefile_exposes_available_pipeline_and_blocks_unavailable_stages() -> None:
    data = subprocess.run(
        ["make", "-n", "data"], cwd=ROOT, check=True, capture_output=True, text=True
    )
    assert "dvc repro eda prepare" in data.stdout

    makefile_text = (ROOT / "Makefile").read_text(encoding="utf-8")
    assert "PYTHONPATH=src $(PYTHON) scripts/run_validation.py" in makefile_text

    for target, expected in (
        ("validate", "no stable local-input independent-validation CLI"),
        ("report", "verified report-builder interface is not present"),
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
    manifest_path.write_text("[]\\n", encoding="utf-8")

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
