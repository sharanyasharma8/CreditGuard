"""Fast contract tests for the reproducibility graph and its explicit boundaries."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from scripts import run_training_with_provenance as provenance_runner
from scripts import run_validation_pipeline as validation_pipeline
from scripts.run_training_with_provenance import capture_training_provenance
from scripts.run_validation import run_preflight
from scripts.run_validation_pipeline import (
    build_validation_commands,
    discover_local_interface_blockers,
    discover_report_interface_blockers,
    execute_commands,
)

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
    assert set(graph) == {
        "acquire", "eda", "prepare", "train",
        "validate-core", "validate-challenge", "validate-fairness", "report",
    }
    assert "scripts/download_data.py" in graph["acquire"]["cmd"]
    assert "scripts/run_eda.py" in graph["eda"]["cmd"]
    assert "scripts/export_validation_sidecars.py" in graph["prepare"]["cmd"]
    assert "scripts/run_training_with_provenance.py" in graph["train"]["cmd"]
    assert "data/raw/default of credit card clients.xls" in graph["prepare"]["deps"]
    assert "data/processed/split_manifest.json" in graph["train"]["deps"]
    assert "requirements-dev.txt" in graph["train"]["deps"]
    assert "requirements-serve.txt" in graph["train"]["deps"]
    assert "models/logistic_regression.joblib" in graph["train"]["outs"]
    core = graph["validate-core"]
    assert "scripts/run_validation_pipeline.py core" in core["cmd"]
    assert "scripts/create_validation_manifest.py" in core["deps"]
    assert "scripts/run_independent_validation.py" in core["deps"]
    assert "docs/schemas/independent_validation_manifest.schema.json" in core["deps"]
    assert "requirements-validation.txt" in core["deps"]
    assert (
        "data/processed/validation_sidecars/validation_sidecar_manifest.json"
        in core["deps"]
    )
    assert "data/processed/validation_sidecars/train_features.csv" in core["deps"]
    assert "data/processed/validation_sidecars/train_labels.csv" in core["deps"]
    assert "data/processed/validation_sidecars/train_duplicate_groups.csv" in core["deps"]
    assert "data/processed/validation_sidecars/validation_features.csv" in core["deps"]
    assert "data/processed/validation_sidecars/validation_labels.csv" in core["deps"]
    assert "data/processed/validation_sidecars/validation_duplicate_groups.csv" in core["deps"]
    assert "data/processed/validation_predictions.parquet" not in core["deps"]
    assert not any("sensitive_attributes" in item for item in core["deps"])
    assert "reports/validation/core" in core["outs"]

    challenge = graph["validate-challenge"]
    assert "scripts/run_validation_pipeline.py challenge" in challenge["cmd"]
    assert "scripts/run_conceptual_challenge.py" in challenge["deps"]
    assert "reports/validation/conceptual_challenge" in challenge["outs"]
    assert "reproducibility.random_seed" in challenge["params"]

    fairness = graph["validate-fairness"]
    assert "scripts/run_validation_pipeline.py fairness" in fairness["cmd"]
    assert "scripts/run_model_decision_diagnostics.py" in fairness["deps"]
    assert "requirements-validation.txt" in fairness["deps"]
    assert "requirements-dev.txt" in fairness["deps"]
    assert "src/validation" in fairness["deps"]
    assert "data/processed/validation_sidecars" in fairness["deps"]
    assert "data/processed/validation_predictions.parquet" in fairness["deps"]
    assert "models/xgboost.manifest.json" in fairness["deps"]
    assert "validation.bootstrap_resamples" in fairness["params"]
    assert "reports/validation/fairness" in fairness["outs"]
    assert (
        "reports/validation/fairness/MODEL_DECISION_AND_FAIRNESS_DIAGNOSTICS.md"
        not in fairness["outs"]
    )

    report = graph["report"]
    assert "scripts/run_validation_pipeline.py report" in report["cmd"]
    assert "scripts/build_validation_report.py" in report["deps"]
    assert "requirements-reporting.txt" in report["deps"]
    assert "reports/validation/core" in report["deps"]
    assert "reports/validation/conceptual_challenge" in report["deps"]
    assert "reports/validation/fairness" in report["deps"]
    assert "reports/validation" not in report["deps"]
    assert "reports/validation_report.md" in report["outs"]
    assert "reports/validation_report.pdf" in report["outs"]

    for validation_stage in (core, challenge, fairness):
        assert not any(
            "test_features" in item or "test_labels" in item
            for item in validation_stage["deps"]
        )



def test_makefile_exposes_available_pipeline_and_blocks_unavailable_stages() -> None:
    data = subprocess.run(
        ["make", "-n", "data"], cwd=ROOT, check=True, capture_output=True, text=True
    )
    assert "dvc repro eda prepare" in data.stdout

    makefile_text = (ROOT / "Makefile").read_text(encoding="utf-8")
    assert "PYTHONPATH=src $(PYTHON) scripts/run_validation.py" in makefile_text
    assert "$(PYTHON) scripts/run_validation_pipeline.py check" in makefile_text
    assert "-r requirements-validation.txt" in makefile_text
    assert "$(DVC) repro validate-core validate-challenge validate-fairness" in makefile_text
    assert "$(PYTHON) scripts/run_validation_pipeline.py report-check" in makefile_text
    assert "$(DVC) repro report" in makefile_text

    validation_plan = subprocess.run(
        ["make", "-n", "validate"], cwd=ROOT, check=True, capture_output=True, text=True
    )
    assert "scripts/run_validation_pipeline.py check" in validation_plan.stdout
    assert "dvc repro validate-core validate-challenge validate-fairness" in (
        validation_plan.stdout
    )
    interface_check = subprocess.run(
        [sys.executable, "scripts/run_validation_pipeline.py", "check"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert interface_check.returncode == 0, interface_check.stdout + interface_check.stderr

    report_plan = subprocess.run(
        ["make", "-n", "report"], cwd=ROOT, check=True, capture_output=True, text=True
    )
    assert "scripts/run_validation_pipeline.py report-check" in report_plan.stdout
    assert "dvc repro report" in report_plan.stdout
    report_interface = subprocess.run(
        [sys.executable, "scripts/run_validation_pipeline.py", "report-check"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert report_interface.returncode == 0, (
        report_interface.stdout + report_interface.stderr
    )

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
        "reproducibility:\n  random_seed: 42\n"
        "validation:\n  bootstrap_resamples: 1000\n",
        encoding="utf-8",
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
        "params = yaml.safe_load((root / 'params.yaml').read_text())\n"
        "seed = params['reproducibility']['random_seed']\n"
        "resamples = params['validation']['bootstrap_resamples']\n"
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
        "elif stage == 'validate':\n"
        "    model_path = root / 'models/synthetic-provenance.json'\n"
        "    model = json.loads(model_path.read_text())\n"
        "    if model.get('test_data_accessed') is not False: raise ValueError('test boundary')\n"
        "    summary = {'model_sha256': hashlib.sha256(model_path.read_bytes()).hexdigest(), "
        "'bootstrap_resamples': resamples, 'test_data_accessed': False, 'synthetic_only': True}\n"
        "    target = root / 'reports/validation/summary.json'\n"
        "    target.parent.mkdir(parents=True, exist_ok=True)\n"
        "    target.write_text(json.dumps(summary, sort_keys=True) + '\\n')\n"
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
        "    outs: [models/synthetic-provenance.json]\n"
        "  validate:\n"
        "    cmd: python scripts/stage.py validate\n"
        "    deps: [scripts/stage.py, models/synthetic-provenance.json]\n"
        "    params: [validation.bootstrap_resamples]\n"
        "    outs: [reports/validation/summary.json]\n",
        encoding="utf-8",
    )

    subprocess.run(
        ["dvc", "repro", "validate"],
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
    project_summary = json.loads(
        (project / "reports/validation/summary.json").read_text(encoding="utf-8")
    )
    assert project_summary["bootstrap_resamples"] == 1000
    assert project_summary["test_data_accessed"] is False
    assert project_summary["synthetic_only"] is True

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
        ["dvc", "repro", "validate"],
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
    clean_summary = json.loads(
        (clean_checkout / "reports/validation/summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert clean_summary["bootstrap_resamples"] == 1000
    assert clean_summary["test_data_accessed"] is False
    assert clean_summary["synthetic_only"] is True

    params_path = clean_checkout / "params.yaml"
    params_path.write_text(
        "reproducibility:\n  random_seed: 43\n"
        "validation:\n  bootstrap_resamples: 1000\n",
        encoding="utf-8",
    )
    subprocess.run(
        ["dvc", "repro", "validate"],
        cwd=clean_checkout,
        check=True,
        capture_output=True,
        text=True,
    )
    changed_record = json.loads(
        (clean_checkout / "models/synthetic-provenance.json").read_text(
            encoding="utf-8"
        )
    )
    changed_summary = json.loads(
        (clean_checkout / "reports/validation/summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert changed_record["seed"] == 43
    assert changed_summary["model_sha256"] == hashlib.sha256(
        (clean_checkout / "models/synthetic-provenance.json").read_bytes()
    ).hexdigest()
    assert changed_summary["bootstrap_resamples"] == 1000
    assert changed_record["test_data_accessed"] is False
    assert changed_summary["test_data_accessed"] is False

    params_path.write_text(
        "reproducibility:\n  random_seed: 42\n"
        "validation:\n  bootstrap_resamples: 1000\n",
        encoding="utf-8",
    )
    subprocess.run(
        ["dvc", "repro", "validate"],
        cwd=clean_checkout,
        check=True,
        capture_output=True,
        text=True,
    )
    restored_record = json.loads(
        (clean_checkout / "models/synthetic-provenance.json").read_text(
            encoding="utf-8"
        )
    )
    restored_summary = json.loads(
        (clean_checkout / "reports/validation/summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert restored_record["seed"] == 42
    assert restored_summary["model_sha256"] == hashlib.sha256(
        (clean_checkout / "models/synthetic-provenance.json").read_bytes()
    ).hexdigest()
    assert restored_summary["bootstrap_resamples"] == 1000

    params_path.write_text(
        "reproducibility:\n  random_seed: 42\n"
        "validation:\n  bootstrap_resamples: 500\n",
        encoding="utf-8",
    )
    bootstrap_changed = subprocess.run(
        ["dvc", "status", "--json"],
        cwd=clean_checkout,
        check=True,
        capture_output=True,
        text=True,
    )
    bootstrap_changed_stages = json.loads(bootstrap_changed.stdout or "{}")
    assert "validate" in bootstrap_changed_stages, bootstrap_changed_stages
    assert not {"acquire", "prepare", "train"}.intersection(
        bootstrap_changed_stages
    ), bootstrap_changed_stages

    params_path.write_text(
        "reproducibility:\n  random_seed: 42\n"
        "validation:\n  bootstrap_resamples: 1000\n",
        encoding="utf-8",
    )
    bootstrap_restored = subprocess.run(
        ["dvc", "status", "--json"],
        cwd=clean_checkout,
        check=True,
        capture_output=True,
        text=True,
    )
    bootstrap_restored_stages = json.loads(bootstrap_restored.stdout or "{}")
    assert not {"acquire", "prepare", "train", "validate"}.intersection(
        bootstrap_restored_stages
    ), bootstrap_restored_stages




def _write_cli_help_fixture(root: Path, relative: str, help_text: str) -> None:
    script = root / relative
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text(
        "import sys\n"
        f"print({help_text!r})\n",
        encoding="utf-8",
    )


def test_missing_local_validation_interfaces_are_reported_by_owner_stage(
    tmp_path: Path,
) -> None:
    blockers = discover_local_interface_blockers(tmp_path)
    assert any(item.startswith("core independent validation:") for item in blockers)
    assert any(item.startswith("conceptual-soundness challenge:") for item in blockers)
    assert any(item.startswith("candidate/fairness diagnostics:") for item in blockers)
    assert any("create_validation_manifest.py" in item for item in blockers)
    assert any("run_conceptual_challenge.py" in item for item in blockers)
    assert any("run_model_decision_diagnostics.py" in item for item in blockers)


def test_core_interface_can_be_verified_independently_of_other_owner_stages(
    tmp_path: Path,
) -> None:
    (tmp_path / "docs/schemas").mkdir(parents=True)
    (tmp_path / "docs/schemas/independent_validation_manifest.schema.json").write_text(
        "{}\n", encoding="utf-8"
    )
    (tmp_path / "requirements-validation.txt").write_text(
        "# dependency manifest fixture\n", encoding="utf-8"
    )
    (tmp_path / "config").mkdir()
    (tmp_path / "config/validation_criteria.yaml").write_text(
        "status: registered\n", encoding="utf-8"
    )
    _write_cli_help_fixture(
        tmp_path,
        "scripts/create_validation_manifest.py",
        "--source-revision --target-description --sidecar-manifest "
        "--candidate --criteria --output",
    )
    _write_cli_help_fixture(
        tmp_path,
        "scripts/run_independent_validation.py",
        "--manifest --output-dir",
    )

    assert discover_local_interface_blockers(tmp_path, stages=("core",)) == []


def test_validation_commands_follow_the_three_owner_local_cli_contracts(
    tmp_path: Path,
) -> None:
    (tmp_path / "docs/schemas").mkdir(parents=True)
    (tmp_path / "docs/schemas/independent_validation_manifest.schema.json").write_text(
        "{}\n", encoding="utf-8"
    )
    (tmp_path / "requirements-validation.txt").write_text(
        "# dependency manifest fixture\n", encoding="utf-8"
    )
    (tmp_path / "config").mkdir()
    (tmp_path / "config/validation_criteria.yaml").write_text(
        "status: registered\n", encoding="utf-8"
    )
    _write_cli_help_fixture(
        tmp_path,
        "scripts/create_validation_manifest.py",
        "--source-revision --target-description --sidecar-manifest "
        "--candidate --criteria --output",
    )
    _write_cli_help_fixture(
        tmp_path,
        "scripts/run_independent_validation.py",
        "--manifest --output-dir",
    )
    _write_cli_help_fixture(
        tmp_path,
        "scripts/run_conceptual_challenge.py",
        "--model-dir --sidecar-dir --output-dir --input-mode local --seed "
        "--source-revision",
    )
    (tmp_path / "requirements-validation.txt").write_text(
        "# synthetic dependency fixture\n", encoding="utf-8"
    )
    for relative in (
        "src/validation/challenge.py",
        "src/validation/explainability.py",
        "src/validation/sensitivity.py",
    ):
        module = tmp_path / relative
        module.parent.mkdir(parents=True, exist_ok=True)
        module.write_text("# synthetic module fixture\n", encoding="utf-8")
    _write_cli_help_fixture(
        tmp_path,
        "scripts/run_model_decision_diagnostics.py",
        "--project-root --output-dir --report-path --input-mode local "
        "--bootstrap-resamples --seed",
    )
    for relative in (
        "src/validation/decision_diagnostics.py",
        "src/validation/fairness.py",
    ):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# synthetic module fixture\n", encoding="utf-8")
    (tmp_path / "params.yaml").write_text(
        "reproducibility:\n  random_seed: 17\n"
        "validation:\n  bootstrap_resamples: 250\n",
        encoding="utf-8",
    )

    core = build_validation_commands(
        tmp_path, "core", source_revision="a" * 40
    )
    assert len(core) == 2
    assert "--source-revision" in core[0]
    assert core[0][core[0].index("--source-revision") + 1] == "a" * 40
    assert "--criteria" in core[0]
    assert core[0][core[0].index("--criteria") + 1] == "config/validation_criteria.yaml"
    assert core[0].count("--candidate") == 3
    assert core[1][core[1].index("--manifest") + 1] == (
        "reports/validation/core/manifest.json"
    )

    challenge = build_validation_commands(
        tmp_path, "challenge", source_revision="b" * 40
    )
    assert challenge[0][challenge[0].index("--input-mode") + 1] == "local"
    assert challenge[0][challenge[0].index("--output-dir") + 1] == (
        "reports/validation/conceptual_challenge"
    )
    assert challenge[0][challenge[0].index("--seed") + 1] == "17"
    assert challenge[0][challenge[0].index("--model-dir") + 1] == str(tmp_path)
    assert challenge[0][challenge[0].index("--sidecar-dir") + 1] == (
        "data/processed/validation_sidecars"
    )
    assert challenge[0][challenge[0].index("--source-revision") + 1] == "b" * 40

    fairness = build_validation_commands(tmp_path, "fairness")
    assert fairness[0][fairness[0].index("--input-mode") + 1] == "local"
    assert fairness[0][fairness[0].index("--bootstrap-resamples") + 1] == "250"
    assert fairness[0][fairness[0].index("--seed") + 1] == "17"


def test_report_interface_is_gated_on_reviewed_local_cli_contract(
    tmp_path: Path,
) -> None:
    blockers = discover_report_interface_blockers(tmp_path)
    assert blockers
    assert "scripts/build_validation_report.py" in blockers[0]
    assert "requirements-reporting.txt" in blockers[0]

    _write_cli_help_fixture(
        tmp_path,
        "scripts/build_validation_report.py",
        "--evidence-dir --output-md --output-pdf",
    )
    (tmp_path / "requirements-reporting.txt").write_text(
        "# synthetic report dependency fixture\\n", encoding="utf-8"
    )
    assert discover_report_interface_blockers(tmp_path) == []

    report_commands = build_validation_commands(tmp_path, "report")
    assert report_commands[0][report_commands[0].index("--evidence-dir") + 1] == (
        "reports/validation"
    )
    assert report_commands[0][report_commands[0].index("--output-md") + 1] == (
        "reports/validation_report.md"
    )
    assert report_commands[0][report_commands[0].index("--output-pdf") + 1] == (
        "reports/validation_report.pdf"
    )


def test_validation_command_failure_status_propagates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        validation_pipeline.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args=[], returncode=17),
    )
    assert execute_commands(tmp_path, [["python", "synthetic-owner-cli.py"]]) == 17
