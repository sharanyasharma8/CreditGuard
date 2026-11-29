"""Orchestrate the owner-provided local-input validation CLI.

This module owns command wiring only. Candidate disposition, model checks,
subgroup diagnostics and evidence generation remain in the validation package.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VALIDATION_CLI = Path("scripts/run_model_decision_diagnostics.py")
REQUIRED_INTERFACE = (
    VALIDATION_CLI,
    Path("src/validation/decision_diagnostics.py"),
    Path("src/validation/fairness.py"),
)


def _read_parameters(project_root: Path) -> tuple[int, int]:
    """Read and validate reproducibility settings consumed by the CLI."""
    params_path = project_root / "params.yaml"
    if not params_path.is_file():
        raise FileNotFoundError(f"Required pipeline parameters are missing: {params_path}")

    payload: Any = yaml.safe_load(params_path.read_text(encoding="utf-8"))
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


def build_validation_command(project_root: Path) -> list[str]:
    """Build the real local-input CLI command or fail with its integration gate."""
    root = project_root.resolve()
    missing = [
        str(path)
        for path in REQUIRED_INTERFACE
        if not (root / path).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "BLOCKED: the local-input validation interface is not integrated. "
            "Integrate the reviewed CLI and its decision-diagnostics/fairness modules "
            "from PR #38 before running this stage. Missing: "
            + ", ".join(missing)
        )

    seed, resamples = _read_parameters(root)
    return [
        sys.executable,
        str(root / VALIDATION_CLI),
        "--project-root",
        str(root),
        "--output-dir",
        "reports/validation/fairness",
        "--report-path",
        "reports/MODEL_DECISION_AND_FAIRNESS_DIAGNOSTICS.md",
        "--input-mode",
        "local",
        "--bootstrap-resamples",
        str(resamples),
        "--seed",
        str(seed),
    ]


def main() -> int:
    """Run local validation and propagate the CLI's actual exit status."""
    root = PROJECT_ROOT.resolve()
    try:
        command = build_validation_command(root)
    except (FileNotFoundError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 2

    environment = os.environ.copy()
    existing_path = environment.get("PYTHONPATH")
    source_path = str(root / "src")
    environment["PYTHONPATH"] = (
        source_path
        if not existing_path
        else source_path + os.pathsep + existing_path
    )
    try:
        completed = subprocess.run(
            command,
            cwd=root,
            env=environment,
            check=False,
        )
    except OSError as error:
        print(f"Unable to start local validation CLI: {error}", file=sys.stderr)
        return 2
    return int(completed.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
