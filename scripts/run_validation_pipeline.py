"""Dispatch the independently owned local validation commands.

This adapter only constructs and runs the owners' CLIs. It contains no model
validation, conceptual-challenge, candidate-selection or fairness methodology.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Sequence

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TARGET_DESCRIPTION = (
    "Default payment next month; 1 means default and 0 means no default."
)
MODEL_NAMES = ("logistic_regression", "random_forest", "xgboost")

CORE_FILES = (
    Path("docs/schemas/independent_validation_manifest.schema.json"),
    Path("scripts/create_validation_manifest.py"),
    Path("scripts/run_independent_validation.py"),
    Path("requirements-validation.txt"),
    Path("config/validation_criteria.yaml"),
)
CHALLENGE_FILES = (
    Path("scripts/run_conceptual_challenge.py"),
    Path("src/validation/challenge.py"),
    Path("src/validation/explainability.py"),
    Path("src/validation/sensitivity.py"),
    Path("requirements-validation.txt"),
)
FAIRNESS_FILES = (
    Path("scripts/run_model_decision_diagnostics.py"),
    Path("src/validation/decision_diagnostics.py"),
    Path("src/validation/fairness.py"),
)
REPORT_FILES = (
    Path("scripts/build_validation_report.py"),
    Path("requirements-reporting.txt"),
)


def _read_parameters(root: Path) -> tuple[int, int]:
    params_path = root / "params.yaml"
    if not params_path.is_file():
        raise FileNotFoundError(f"Required parameters are missing: {params_path}")
    payload = yaml.safe_load(params_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("params.yaml must contain a YAML mapping.")
    reproducibility = payload.get("reproducibility")
    validation = payload.get("validation")
    if not isinstance(reproducibility, dict) or not isinstance(validation, dict):
        raise ValueError(
            "params.yaml must define reproducibility.random_seed and "
            "validation.bootstrap_resamples."
        )
    seed = reproducibility.get("random_seed")
    resamples = validation.get("bootstrap_resamples")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("reproducibility.random_seed must be a non-negative integer.")
    if isinstance(resamples, bool) or not isinstance(resamples, int) or resamples < 100:
        raise ValueError("validation.bootstrap_resamples must be an integer >= 100.")
    return seed, resamples


def _probe_cli(root: Path, script: Path) -> str:
    completed = subprocess.run(
        [sys.executable, str(root / script), "--help"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip()
        return f"{script}: unable to inspect --help (exit {completed.returncode}): {detail}"
    return completed.stdout + completed.stderr


def _require_help_contract(
    root: Path,
    script: Path,
    required_fragments: Sequence[str],
) -> list[str]:
    help_text = _probe_cli(root, script)
    if help_text.startswith(f"{script}: unable to inspect --help"):
        return [help_text]
    missing = [fragment for fragment in required_fragments if fragment not in help_text]
    if missing:
        return [
            f"{script}: local-input CLI contract is incomplete; missing flags/mode: "
            + ", ".join(missing)
        ]
    return []


def discover_local_interface_blockers(
    project_root: Path,
    stages: Sequence[str] | None = None,
) -> list[str]:
    """Return missing/unsupported owner CLIs for selected stage(s).

    With no stage filter, all local owner interfaces are checked before
    `make validate` starts the aggregate DVC run. A direct DVC stage invocation
    checks only the interface it is responsible for.
    """
    root = project_root.resolve()
    stage_files = {
        "core": ("core independent validation", CORE_FILES),
        "challenge": ("conceptual-soundness challenge", CHALLENGE_FILES),
        "fairness": ("candidate/fairness diagnostics", FAIRNESS_FILES),
    }
    selected = tuple(stage_files) if stages is None else tuple(stages)
    unknown = sorted(set(selected) - set(stage_files))
    if unknown:
        raise ValueError(f"Unknown validation interface stage(s): {unknown}")

    blockers: list[str] = []
    for stage in selected:
        label, required_files = stage_files[stage]
        missing = [str(path) for path in required_files if not (root / path).is_file()]
        if missing:
            blockers.append(f"{label}: missing " + ", ".join(missing))
            continue

        if stage == "core":
            blockers.extend(
                _require_help_contract(
                    root,
                    Path("scripts/create_validation_manifest.py"),
                    (
                        "--source-revision",
                        "--target-description",
                        "--sidecar-manifest",
                        "--candidate",
                        "--criteria",
                        "--output",
                    ),
                )
            )
            blockers.extend(
                _require_help_contract(
                    root,
                    Path("scripts/run_independent_validation.py"),
                    ("--manifest", "--output-dir"),
                )
            )
        elif stage == "challenge":
            blockers.extend(
                _require_help_contract(
                    root,
                    Path("scripts/run_conceptual_challenge.py"),
                    (
                    "--model-dir",
                    "--sidecar-dir",
                    "--output-dir",
                    "--input-mode",
                    "local",
                    "--seed",
                    "--source-revision",
                ),
                )
            )
        else:
            blockers.extend(
                _require_help_contract(
                    root,
                    Path("scripts/run_model_decision_diagnostics.py"),
                    (
                        "--project-root",
                        "--output-dir",
                        "--report-path",
                        "--input-mode",
                        "local",
                        "--bootstrap-resamples",
                        "--seed",
                    ),
                )
            )
    return blockers

def discover_report_interface_blockers(project_root: Path) -> list[str]:
    """Check the reviewed governance-report CLI and evidence/output contract."""
    root = project_root.resolve()
    missing = [str(path) for path in REPORT_FILES if not (root / path).is_file()]
    if missing:
        return ["governance reporting: missing " + ", ".join(missing)]
    return _require_help_contract(
        root,
        Path("scripts/build_validation_report.py"),
        ("--evidence-dir", "--output-md", "--output-pdf"),
    )


def _source_revision(root: Path) -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    revision = completed.stdout.strip()
    if completed.returncode != 0 or len(revision) != 40:
        raise RuntimeError(
            "Unable to identify the exact local Git revision for the validation manifest."
        )
    return revision


def build_validation_commands(
    project_root: Path,
    stage: str,
    *,
    source_revision: str | None = None,
) -> list[list[str]]:
    """Build commands for one owner stage after validating its local CLI contract."""
    root = project_root.resolve()
    if stage not in {"core", "challenge", "fairness", "report"}:
        raise ValueError(f"Unknown validation stage: {stage}")

    if stage == "report":
        blockers = discover_report_interface_blockers(root)
        if blockers:
            raise FileNotFoundError(
                "BLOCKED: the reviewed local governance-report interface is not integrated:\\n- "
                + "\\n- ".join(blockers)
            )
        boundary_check = [
            sys.executable,
            str(root / "scripts/validate_test_boundary.py"),
            "--root",
            str(root),
            "--scope",
            "complete",
            "--output",
            "reports/validation/test_boundary_validation.json",
        ]
        build_report = [
            sys.executable,
            str(root / "scripts/build_validation_report.py"),
            "--evidence-dir",
            "reports/validation",
            "--output-md",
            "reports/validation_report.md",
            "--output-pdf",
            "reports/validation_report.pdf",
        ]
        return [boundary_check, build_report]

    blockers = discover_local_interface_blockers(root, stages=(stage,))
    if blockers:
        raise FileNotFoundError(
            "BLOCKED: required local validation interfaces are not integrated:\n- "
            + "\n- ".join(blockers)
        )

    seed, resamples = _read_parameters(root)
    if stage == "core":
        revision = source_revision or _source_revision(root)
        builder = [
            sys.executable,
            str(root / "scripts/create_validation_manifest.py"),
            "--source-revision",
            revision,
            "--target-description",
            TARGET_DESCRIPTION,
            "--sidecar-manifest",
            "data/processed/validation_sidecars/validation_sidecar_manifest.json",
            "--criteria",
            "config/validation_criteria.yaml",
        ]
        for model_name in MODEL_NAMES:
            builder.extend(
                [
                    "--candidate",
                    model_name,
                    f"models/{model_name}.joblib",
                    f"models/{model_name}.manifest.json",
                ]
            )
        builder.extend(["--output", "reports/validation/core/manifest.json"])
        runner = [
            sys.executable,
            str(root / "scripts/run_independent_validation.py"),
            "--manifest",
            "reports/validation/core/manifest.json",
            "--output-dir",
            "reports/validation/core/evidence",
        ]
        return [builder, runner]

    if stage == "challenge":
        revision = source_revision or _source_revision(root)
        return [[
            sys.executable,
            str(root / "scripts/run_conceptual_challenge.py"),
            "--model-dir",
            str(root),
            "--sidecar-dir",
            "data/processed/validation_sidecars",
            "--output-dir",
            "reports/validation/conceptual_challenge",
            "--input-mode",
            "local",
            "--seed",
            str(seed),
            "--source-revision",
            revision,
        ]]

    return [[
        sys.executable,
        str(root / "scripts/run_model_decision_diagnostics.py"),
        "--project-root",
        str(root),
        "--output-dir",
        "reports/validation/fairness",
        "--report-path",
        "reports/validation/fairness/MODEL_DECISION_AND_FAIRNESS_DIAGNOSTICS.md",
        "--input-mode",
        "local",
        "--bootstrap-resamples",
        str(resamples),
        "--seed",
        str(seed),
    ]]

def execute_commands(root: Path, commands: Sequence[Sequence[str]]) -> int:
    """Run an owner's commands in order and propagate the first non-zero status."""
    environment = os.environ.copy()
    source_path = str(root.resolve() / "src")
    existing_path = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = (
        source_path if not existing_path else source_path + os.pathsep + existing_path
    )
    for command in commands:
        try:
            completed = subprocess.run(
                list(command),
                cwd=root,
                env=environment,
                check=False,
            )
        except OSError as error:
            print(f"Unable to start validation command {command[0]}: {error}", file=sys.stderr)
            return 2
        if completed.returncode != 0:
            return int(completed.returncode)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=("check", "report-check", "core", "challenge", "fairness", "report"),
    )
    args = parser.parse_args(argv)
    root = PROJECT_ROOT.resolve()

    try:
        if args.stage in {"check", "report-check"}:
            blockers = (
                discover_local_interface_blockers(root)
                if args.stage == "check"
                else discover_report_interface_blockers(root)
            )
            if blockers:
                label, verb = (
                    ("required local validation interfaces", "are")
                    if args.stage == "check"
                    else ("reviewed local governance-report interface", "is")
                )
                print(
                    f"BLOCKED: {label} {verb} not integrated:\n- "
                    + "\n- ".join(blockers),
                    file=sys.stderr,
                )
                return 2
            print("All requested local CLI contracts are present.")
            return 0
        commands = build_validation_commands(root, args.stage)
    except (FileNotFoundError, RuntimeError, ValueError, subprocess.TimeoutExpired) as error:
        print(str(error), file=sys.stderr)
        return 2

    return execute_commands(root, commands)

if __name__ == "__main__":
    raise SystemExit(main())
