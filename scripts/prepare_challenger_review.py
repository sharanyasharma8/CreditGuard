"""Safely restore and stage the exact subgroup-assessment source tested by CI."""

from __future__ import annotations

import argparse
import hashlib
import json
import lzma
import shutil
import subprocess
import tarfile
from pathlib import Path, PurePosixPath
from typing import Any

ARCHIVE = Path("reports/feature_engineering_challenge/subgroup-assessment-source.tar.xz")
LEGACY_PATCH = Path("reports/feature_engineering_challenge/lint-fixes.patch.xz")
SOURCE_FILES = {
    "scripts/run_repayment_subgroup_assessment.py",
    "src/challenges/repayment_subgroup_assessment.py",
    "tests/challenges/test_repayment_subgroup_assessment.py",
}
MANIFEST_FILE = "source-manifest.json"

GAP_FUNCTION = '''def _gap_table(
    comparison: pd.DataFrame,
    threshold_distribution: Mapping[tuple[str, str, float, str], np.ndarray],
    *,
    n_resamples: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Estimate gaps using identical paired subgroup support in each draw."""
    gap_rows: list[dict[str, Any]] = []
    uncertainty_rows: list[dict[str, Any]] = []
    for (attribute, threshold, metric), part in comparison.groupby(
        ["attribute", "threshold", "metric"]
    ):
        supported = part[
            part["metric_status_baseline_21"].eq("supported_for_descriptive_comparison")
            & part["metric_status_challenger_23"].eq("supported_for_descriptive_comparison")
            & part["baseline_estimate"].notna()
            & part["challenger_estimate"].notna()
        ]
        base_vals = supported["baseline_estimate"].to_numpy(dtype=float)
        new_vals = supported["challenger_estimate"].to_numpy(dtype=float)
        base_gap = (
            float(np.max(base_vals) - np.min(base_vals)) if len(base_vals) >= 2 else float("nan")
        )
        new_gap = (
            float(np.max(new_vals) - np.min(new_vals)) if len(new_vals) >= 2 else float("nan")
        )
        gap_rows.append({
            "attribute": attribute,
            "threshold": threshold,
            "metric": metric,
            "supported_group_count": int(len(supported)),
            "groups_in_gap": ";".join(supported["group"].astype(str)),
            "baseline_gap_max_minus_min": base_gap,
            "challenger_gap_max_minus_min": new_gap,
            "challenger_minus_baseline_gap": new_gap - base_gap,
            "gap_status": (
                "estimable"
                if len(supported) >= 2 and np.isfinite(base_gap + new_gap)
                else "inconclusive_fewer_than_two_supported_groups"
            ),
        })
        arrays_base = [
            np.asarray(threshold_distribution.get(
                (row["subgroup_key"], "baseline_21", float(threshold), metric),
                np.full(n_resamples, np.nan),
            ), dtype=float)
            for _, row in supported.iterrows()
        ]
        arrays_new = [
            np.asarray(threshold_distribution.get(
                (row["subgroup_key"], "challenger_23", float(threshold), metric),
                np.full(n_resamples, np.nan),
            ), dtype=float)
            for _, row in supported.iterrows()
        ]
        if arrays_base and arrays_new and all(
            len(values) == n_resamples for values in (*arrays_base, *arrays_new)
        ):
            matrix_base = np.column_stack(arrays_base)
            matrix_new = np.column_stack(arrays_new)
            paired_valid = np.isfinite(matrix_base) & np.isfinite(matrix_new)
            valid_paired = paired_valid.sum(axis=1) >= 2
            base_boot_gap = np.full(n_resamples, np.nan)
            new_boot_gap = np.full(n_resamples, np.nan)
            for resample_index in np.flatnonzero(valid_paired):
                common_groups = paired_valid[resample_index]
                baseline_values = matrix_base[resample_index, common_groups]
                challenger_values = matrix_new[resample_index, common_groups]
                base_boot_gap[resample_index] = float(
                    np.max(baseline_values) - np.min(baseline_values)
                )
                new_boot_gap[resample_index] = float(
                    np.max(challenger_values) - np.min(challenger_values)
                )
            delta_boot_gap = new_boot_gap - base_boot_gap
        else:
            base_boot_gap = new_boot_gap = delta_boot_gap = np.full(n_resamples, np.nan)
        for model, values in (
            ("baseline_21", base_boot_gap),
            ("challenger_23", new_boot_gap),
            ("delta_gap", delta_boot_gap),
        ):
            valid = values[np.isfinite(values)]
            uncertainty_rows.append({
                "attribute": attribute,
                "threshold": threshold,
                "metric": metric,
                "model_or_difference": model,
                "ci_lower": float(np.quantile(valid, 0.025)) if len(valid) else float("nan"),
                "ci_upper": float(np.quantile(valid, 0.975)) if len(valid) else float("nan"),
                "valid_resamples": int(len(valid)),
                "invalid_resamples": int(n_resamples - len(valid)),
                "attempted_resamples": n_resamples,
                "confidence_level": 0.95,
                "sampling_unit": "duplicate_group_id",
                "random_seed": seed,
                "support_method": "paired_common_subgroups",
            })
    return pd.DataFrame(gap_rows), pd.DataFrame(uncertainty_rows)
'''

REGRESSION_TEST = '''

def test_gap_bootstrap_uses_common_subgroups_for_paired_precision_gaps() -> None:
    from challenges.repayment_subgroup_assessment import _gap_table

    comparison = pd.DataFrame([
        {
            "attribute": "SEX_GROUP",
            "threshold": 0.85,
            "metric": "precision",
            "subgroup_key": f"SEX_GROUP:SEX={group}",
            "group": f"SEX={group}",
            "metric_status_baseline_21": "supported_for_descriptive_comparison",
            "metric_status_challenger_23": "supported_for_descriptive_comparison",
            "baseline_estimate": baseline,
            "challenger_estimate": challenger,
        }
        for group, baseline, challenger in ((1, 0.2, 0.1), (2, 0.4, 0.4), (3, 0.8, 0.9))
    ])
    # Draw zero has different estimable subgroup pairs in the two models.
    # Only one subgroup is common, so that paired gap draw must be excluded.
    distributions = {
        ("SEX_GROUP:SEX=1", "baseline_21", 0.85, "precision"): np.array(
            [np.nan, 0.2, 0.2, 0.2]
        ),
        ("SEX_GROUP:SEX=2", "baseline_21", 0.85, "precision"): np.array(
            [0.3, 0.3, 0.3, 0.3]
        ),
        ("SEX_GROUP:SEX=3", "baseline_21", 0.85, "precision"): np.array(
            [0.8, 0.8, 0.8, 0.8]
        ),
        ("SEX_GROUP:SEX=1", "challenger_23", 0.85, "precision"): np.array(
            [0.1, 0.1, 0.1, 0.1]
        ),
        ("SEX_GROUP:SEX=2", "challenger_23", 0.85, "precision"): np.array(
            [np.nan, 0.4, 0.4, 0.4]
        ),
        ("SEX_GROUP:SEX=3", "challenger_23", 0.85, "precision"): np.array(
            [0.9, 0.9, 0.9, 0.9]
        ),
    }
    _, uncertainty = _gap_table(
        comparison, distributions, n_resamples=4, seed=42
    )
    rows = uncertainty.set_index("model_or_difference")
    assert set(rows["valid_resamples"]) == {3}
    assert set(rows["invalid_resamples"]) == {1}
    assert rows.loc["delta_gap", "support_method"] == "paired_common_subgroups"
    assert rows.loc["delta_gap", "ci_lower"] == pytest.approx(0.2)
    assert rows.loc["delta_gap", "ci_upper"] == pytest.approx(0.2)
'''

def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def checked_path(raw: str) -> PurePosixPath:
    path = PurePosixPath(raw)
    if path.is_absolute() or ".." in path.parts or "\\" in raw:
        raise ValueError(f"Unsafe archive or patch path: {raw}")
    return path

def restore_archive(root: Path) -> dict[str, Any]:
    with tarfile.open(root / ARCHIVE, "r:xz") as archive:
        members = {}
        for member in archive.getmembers():
            checked_path(member.name)
            if not member.isfile() or member.name in members:
                raise ValueError(f"Unexpected or duplicate archive member: {member.name}")
            if member.size < 0 or member.size > 1_000_000:
                raise ValueError(f"Unexpected source size: {member.name}")
            members[member.name] = member
        expected = SOURCE_FILES | {MANIFEST_FILE}
        if set(members) != expected:
            raise ValueError("Source archive members differ from the explicit allowlist.")
        manifest_data = archive.extractfile(members[MANIFEST_FILE]).read()
        manifest = json.loads(manifest_data.decode("utf-8"))
        records = manifest if isinstance(manifest, list) else manifest.get("files", [])
        by_path = {item["path"]: item for item in records}
        if set(by_path) != SOURCE_FILES:
            raise ValueError("Embedded source manifest differs from the explicit allowlist.")
        for name in sorted(SOURCE_FILES):
            data = archive.extractfile(members[name]).read()
            if by_path[name].get("size_bytes") != len(data):
                raise ValueError(f"Source size mismatch: {name}")
            if by_path[name].get("sha256") != digest(data):
                raise ValueError(f"Source hash mismatch: {name}")
            destination = root.joinpath(*checked_path(name).parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data)
    return manifest

def apply_lint_patch(root: Path) -> tuple[bytes, list[str]]:
    patch_path = root / LEGACY_PATCH
    with lzma.open(patch_path, "rb") as stream:
        patch_bytes = stream.read()
    patch_text = patch_bytes.decode("utf-8")
    targets = set()
    for line in patch_text.splitlines():
        if line.startswith(("--- ", "+++ ")):
            raw = line[4:].split("\t", maxsplit=1)[0].strip()
            if raw == "/dev/null":
                continue
            path = checked_path(raw)
            if path.suffix != ".py" or not path.parts or path.parts[0] not in {
                "scripts", "src", "tests"
            }:
                raise ValueError(f"Disallowed lint patch target: {raw}")
            targets.add(path.as_posix())
    if not targets:
        raise ValueError("Lint patch has no valid Python targets.")
    subprocess.run(
        ["patch", "--batch", "--forward", "--fuzz=0", "-p0"],
        cwd=root,
        input=patch_text,
        text=True,
        check=True,
        capture_output=True,
    )
    return patch_bytes, sorted(targets)

def replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise ValueError(f"Expected exactly one {label}; found {count}.")
    return text.replace(old, new, 1)

def apply_review_fixes(root: Path) -> None:
    module_path = root / "src/challenges/repayment_subgroup_assessment.py"
    module = module_path.read_text(encoding="utf-8")
    start = module.index("def _gap_table(")
    end = module.index("\ndef run_subgroup_assessment(", start)
    module_path.write_text(module[:start] + GAP_FUNCTION + module[end:], encoding="utf-8")

    report_path = root / "scripts/run_repayment_subgroup_assessment.py"
    report = report_path.read_text(encoding="utf-8")
    changes = (
        (
            "The complete diagnostic grid is 0.10, 0.15, …, 0.90 (17 values). The tables report selection rate, TPR, FPR and precision for every subgroup, model and grid value, paired changes, supported-group max-minus-min gaps and bootstrap intervals. Between-group gaps are ranges over the supported groups within the same attribute; they are not adjusted causal comparisons and do not express a normative fairness criterion.",
            "The complete diagnostic grid is 0.10, 0.15, …, 0.90 (17 values). The tables report selection rate, TPR, FPR and precision for every subgroup, model and grid value, paired changes, supported-group max-minus-min gaps and bootstrap intervals. Between-group gaps are ranges over the supported groups within the same attribute; they are not adjusted causal comparisons and do not express a normative fairness criterion. All 95% intervals are nominal pointwise intervals across the reported subgroup/threshold comparisons; no family-wise or false-discovery-rate adjustment is applied, so they are exploratory and should not be read as confirmatory tests across the full grid.",
            "pointwise interval caveat",
        ),
        (
            "confidence level: 95%; percentile intervals are reported. No ordinary row bootstrap was substituted.",
            "nominal pointwise confidence level: 95%; percentile intervals are reported without a multiple-comparison adjustment. No ordinary row bootstrap was substituted. For between-group gap intervals, each resample is retained only when both models have finite estimates for at least two identical supported subgroups; baseline, challenger and paired gap-difference intervals therefore use common subgroup support and the same valid resamples.",
            "paired gap support description",
        ),
        (
            "because selected positives fall below the prespecified minimum.",
            "because the number of predicted-positive records falls below the prespecified minimum.",
            "precision support wording",
        ),
        (
            "The repayment-history challenger improves the aggregate held-out comparison and the supported-group Brier/log-loss results are broadly favorable. The evidence nevertheless reveals material, statistically distinguishable threshold-dependent widening in age and sex-by-age selection/error-rate gaps at parts of the fixed grid, together with group-specific calibration changes and underpowered intersections. Thus, the aggregate improvement **does conceal meaningful changes in some group-level behaviors**, even though the available evidence does not show a consistent regression across all subgroup performance metrics or all thresholds.",
            "The repayment-history challenger improves the aggregate held-out comparison and the supported-group Brier/log-loss results are broadly favorable. The point estimates also show threshold-dependent widening in age and sex-by-age selection/error-rate gaps at parts of the fixed grid, together with group-specific calibration changes and underpowered intersections. Some nominal pointwise 95% intervals exclude zero, but the full set of subgroup and threshold comparisons is exploratory and has no multiple-comparison adjustment; these intervals do not establish family-wide statistical significance. Thus, the aggregate improvement **coexists with meaningful changes in some group-level point estimates**, even though the available evidence does not show a consistent regression across all subgroup performance metrics or all thresholds.",
            "exploratory conclusion",
        ),
    )
    for old, new, label in changes:
        report = replace_once(report, old, new, label)
    report = replace_once(
        report,
        "when fewer than 20 validation records are selected",
        "when fewer than 20 predicted-positive validation records are selected",
        "predicted-positive support phrase",
    )
    report_path.write_text(report, encoding="utf-8")

    test_path = root / "tests/challenges/test_repayment_subgroup_assessment.py"
    tests = test_path.read_text(encoding="utf-8")
    if "test_gap_bootstrap_uses_common_subgroups_for_paired_precision_gaps" in tests:
        raise ValueError("Paired precision-gap regression test already exists.")
    test_path.write_text(tests.rstrip() + REGRESSION_TEST + "\n", encoding="utf-8")

def stage_artifact(
    root: Path, output: Path, source_revision: str, manifest: dict[str, Any],
    patch_bytes: bytes, patch_targets: list[str],
) -> None:
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)
    source_paths = SOURCE_FILES | set(patch_targets) | {"scripts/prepare_challenger_review.py"}
    files = []
    for name in sorted(source_paths):
        path = checked_path(name)
        source = root.joinpath(*path.parts)
        if not source.is_file():
            raise FileNotFoundError(f"Executed source missing from review bundle: {name}")
        destination = output.joinpath(*path.parts)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        data = source.read_bytes()
        files.append({"path": name, "size_bytes": len(data), "sha256": digest(data)})
    (output / "legacy-lint-fixes.patch").write_bytes(patch_bytes)
    (output / "embedded-source-manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    record = {
        "source_revision": source_revision,
        "source_archive_sha256": digest((root / ARCHIVE).read_bytes()),
        "legacy_lint_patch_sha256": digest((root / LEGACY_PATCH).read_bytes()),
        "legacy_lint_patch_targets": patch_targets,
        "review_fixes": [
            "paired_common_subgroup_bootstrap_support",
            "pointwise_interval_caveat",
            "predicted_positive_support_wording",
        ],
        "files_executed_by_ci": files,
    }
    (output / "review-manifest.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-revision", default="unknown")
    args = parser.parse_args()
    root = args.repo_root.resolve()
    manifest = restore_archive(root)
    patch_bytes, patch_targets = apply_lint_patch(root)
    apply_review_fixes(root)
    stage_artifact(
        root, args.output_dir.resolve(), args.source_revision, manifest,
        patch_bytes, patch_targets,
    )

if __name__ == "__main__":
    main()
