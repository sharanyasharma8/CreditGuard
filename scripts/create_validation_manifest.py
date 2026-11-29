"""Create a checksum-pinned validation input manifest from local files.

This helper does not read datasets, inspect final-test partitions, load models, or
run validation. The independent runner performs the substantive validation.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from validation.runner import sha256_file  # noqa: E402


def _relative(path: Path, base: Path) -> str:
    return os.path.relpath(path.resolve(), base.resolve()).replace(os.sep, "/")


def create_manifest(
    *,
    source_revision: str,
    target_description: str,
    sidecar_manifest: Path,
    registered_criteria: Path,
    candidates: list[tuple[str, Path, Path]],
    output: Path,
    diagnostic_threshold: float,
    bootstrap_resamples: int,
    bootstrap_seed: int,
    confidence_level: float,
    calibration_bins: int,
) -> dict[str, Any]:
    """Generate the portable input manifest and pin every referenced source file."""
    if not sidecar_manifest.is_file():
        raise FileNotFoundError(f"Sidecar manifest not found: {sidecar_manifest}")
    if not registered_criteria.is_file():
        raise FileNotFoundError(f"Registered criteria not found: {registered_criteria}")
    if not candidates:
        raise ValueError("At least one --candidate ID ARTIFACT MODEL_MANIFEST is required.")
    base = output.resolve().parent
    records = []
    seen: set[str] = set()
    for candidate_id, artifact_path, model_manifest_path in candidates:
        artifact = artifact_path.resolve()
        model_manifest = model_manifest_path.resolve()
        if candidate_id in seen or not candidate_id.strip():
            raise ValueError(f"Candidate ID must be unique and non-empty: {candidate_id!r}")
        seen.add(candidate_id)
        if not artifact.is_file() or not model_manifest.is_file():
            raise FileNotFoundError(f"Candidate files not found for {candidate_id}.")
        metadata = json.loads(model_manifest.read_text(encoding="utf-8"))
        if not isinstance(metadata, dict) or metadata.get("model_name") != candidate_id:
            raise ValueError(f"Model manifest identity mismatch for {candidate_id}.")
        artifact_sha = sha256_file(artifact)
        if metadata.get("artifact_sha256") != artifact_sha:
            raise ValueError(f"Model artifact SHA256 mismatch for {candidate_id}.")
        records.append({
            "candidate_id": candidate_id,
            "artifact_path": _relative(artifact, base),
            "artifact_sha256": artifact_sha,
            "model_manifest_path": _relative(model_manifest, base),
            "model_manifest_sha256": sha256_file(model_manifest),
        })
    return {
        "schema_version": 1,
        "source_revision": source_revision,
        "target_definition": {
            "column": "target",
            "positive_label": 1,
            "negative_label": 0,
            "description": target_description,
        },
        "sidecar_manifest": {
            "path": _relative(sidecar_manifest, base),
            "sha256": sha256_file(sidecar_manifest),
        },
        "registered_criteria": {
            "path": _relative(registered_criteria, base),
            "sha256": sha256_file(registered_criteria),
        },
        "candidates": records,
        "options": {
            "diagnostic_threshold": diagnostic_threshold,
            "bootstrap_resamples": bootstrap_resamples,
            "bootstrap_seed": bootstrap_seed,
            "confidence_level": confidence_level,
            "calibration_bins": calibration_bins,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-revision", required=True,
        help="40-character validation source Git SHA.",
    )
    parser.add_argument(
        "--target-description", required=True,
        help="Plain-language target/outcome definition.",
    )
    parser.add_argument("--sidecar-manifest", type=Path, required=True)
    parser.add_argument(
        "--criteria", type=Path, required=True,
        help="Registered validation criteria YAML.",
    )
    parser.add_argument(
        "--candidate", nargs=3, action="append",
        metavar=("ID", "ARTIFACT", "MODEL_MANIFEST"), required=True,
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--diagnostic-threshold", type=float, default=0.5)
    parser.add_argument("--bootstrap-resamples", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument("--confidence-level", type=float, default=0.95)
    parser.add_argument("--calibration-bins", type=int, default=10)
    args = parser.parse_args()
    try:
        output = args.output.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        manifest = create_manifest(
            source_revision=args.source_revision,
            target_description=args.target_description,
            sidecar_manifest=args.sidecar_manifest.expanduser().resolve(),
            registered_criteria=args.criteria.expanduser().resolve(),
            candidates=[
                (name, Path(artifact), Path(model_manifest))
                for name, artifact, model_manifest in args.candidate
            ],
            output=output,
            diagnostic_threshold=args.diagnostic_threshold,
            bootstrap_resamples=args.bootstrap_resamples,
            bootstrap_seed=args.bootstrap_seed,
            confidence_level=args.confidence_level,
            calibration_bins=args.calibration_bins,
        )
        output.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"BLOCKED: {error}")
        return 2
    print(f"Wrote {output}")
    print(f"SHA256: {sha256_file(output)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
