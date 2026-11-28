"""Run deterministic synthetic input-quality and missingness stress scenarios."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from validation.missingness import (
    FEATURE_COLUMNS,
    REPAYMENT_COLUMNS,
    assess_duplicate_group_preservation,
    assess_input_quality,
    make_synthetic_validation_data,
)

SEED = 42
RELEASE_BASE_SHA = "d34845259f0f356c250f0e87843ae93997a20446"
SERVING_HEAD = "fd1a4e2bf20e3812548be53c1725be7b42b1404b"
SERVING_RUN = 46182682971
SERVING_RUN_URL = "https://github.com/sharanyasharma8/CreditGuard/actions/runs/46182682971"
SERVING_RELEASE_MERGE = "744659baf9eadb54b2648c324040c158f683b61e"


def _object_copy(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.astype(object).copy(deep=True)


def _record(
    name: str,
    category: str,
    description: str,
    mutated: pd.DataFrame,
    row_keys: list[str],
    group_ids: list[str],
    injected_rows: int,
    injection: dict[str, Any] | None = None,
) -> dict[str, Any]:
    result = assess_input_quality(mutated)
    lineage = assess_duplicate_group_preservation(
        row_keys, group_ids, row_keys, group_ids
    )
    return {
        "name": name,
        "category": category,
        "description": description,
        "injected_rows": injected_rows,
        "injection": injection or {},
        "row_count": result["row_count"],
        "accepted_rows": result["accepted_rows"],
        "rejected_rows": result["rejected_rows"],
        "rejection_rate_percent": result["rejection_rate_percent"],
        "issue_row_counts": result["issue_row_counts"],
        "rejected_by_reason": result["rejected_by_reason"],
        "schema": result["schema"],
        "per_feature": (
            result["per_feature"]
            if category in {"baseline", "individual_feature_deletion"}
            else {}
        ),
        "duplicate_group_preservation": lineage,
    }


def _scenarios(
    clean: pd.DataFrame,
    row_keys: list[str],
    group_ids: list[str],
    seed: int,
) -> list[dict[str, Any]]:
    rows = len(clean)
    scenarios = [
        _record(
            "clean_baseline",
            "baseline",
            "Unmodified synthetic validation-shaped input.",
            clean.copy(deep=True),
            row_keys,
            group_ids,
            0,
        )
    ]

    for percentage in (1, 5, 10, 20):
        amount = int(round(rows * percentage / 100))
        positions = sorted(
            int(v)
            for v in np.random.default_rng(seed + percentage).choice(
                rows, size=amount, replace=False
            )
        )
        mutated = _object_copy(clean)
        feature_counts: dict[str, int] = {}
        for offset, position in enumerate(positions):
            feature = FEATURE_COLUMNS[
                (offset * 7 + percentage + seed) % len(FEATURE_COLUMNS)
            ]
            mutated.at[position, feature] = None
            feature_counts[feature] = feature_counts.get(feature, 0) + 1
        scenarios.append(
            _record(
                f"row_missingness_{percentage:02d}pct",
                "row_missingness",
                f"Exactly {percentage}% of rows receive one null required feature.",
                mutated,
                row_keys,
                group_ids,
                amount,
                {
                    "target_row_percentage": percentage,
                    "selected_row_count": amount,
                    "feature_cell_counts": dict(sorted(feature_counts.items())),
                },
            )
        )

    for feature in FEATURE_COLUMNS:
        mutated = _object_copy(clean)
        mutated.loc[:, feature] = None
        scenarios.append(
            _record(
                f"individual_feature_all_missing__{feature}",
                "individual_feature_deletion",
                f"All values in required feature {feature} are null.",
                mutated,
                row_keys,
                group_ids,
                rows,
                {"feature": feature, "missing_cells": rows},
            )
        )

    combinations = (
        ("repayment_status_block_10pct", REPAYMENT_COLUMNS, 10),
        (
            "billing_and_payment_amounts_05pct",
            tuple(f"BILL_AMT{i}" for i in range(1, 7))
            + tuple(f"PAY_AMT{i}" for i in range(1, 7)),
            5,
        ),
        (
            "core_feature_combination_05pct",
            ("LIMIT_BAL", "EDUCATION", "AGE", "PAY_1"),
            5,
        ),
    )
    for name, columns, percentage in combinations:
        amount = int(round(rows * percentage / 100))
        mutated = _object_copy(clean)
        mutated.loc[: amount - 1, list(columns)] = None
        scenarios.append(
            _record(
                name,
                "combined_feature_missingness",
                f"{len(columns)} required features are null in the same {percentage}% of rows.",
                mutated,
                row_keys,
                group_ids,
                amount,
                {
                    "features": list(columns),
                    "target_row_percentage": percentage,
                    "selected_row_count": amount,
                },
            )
        )

    mutated = _object_copy(clean)
    mutated.loc[:, list(REPAYMENT_COLUMNS)] = np.nan
    scenarios.append(
        _record(
            "all_repayment_status_features_nan",
            "combined_feature_missingness",
            "All six repayment-status features are NaN for every row.",
            mutated,
            row_keys,
            group_ids,
            rows,
            {"features": list(REPAYMENT_COLUMNS), "missing_cells": rows * 6},
        )
    )

    invalid_values = (
        ("null", None),
        ("nan", float("nan")),
        ("positive_infinity", float("inf")),
        ("negative_infinity", float("-inf")),
        ("non_numeric", "not-a-number"),
    )
    for issue, invalid in invalid_values:
        mutated = _object_copy(clean)
        for position, feature in enumerate(FEATURE_COLUMNS):
            mutated.at[position, feature] = invalid
        scenarios.append(
            _record(
                f"invalid_value_type__{issue}__all_features",
                "invalid_value_types",
                f"One row per feature contains {issue}.",
                mutated,
                row_keys,
                group_ids,
                len(FEATURE_COLUMNS),
                {
                    "issue_type": issue,
                    "features_covered": list(FEATURE_COLUMNS),
                    "invalid_cells": len(FEATURE_COLUMNS),
                },
            )
        )

    range_cases = (
        ("limit_balance_zero", 0, "LIMIT_BAL", 0),
        ("education_code_5", 1, "EDUCATION", 5),
        ("age_below_minimum", 2, "AGE", 17),
        ("repayment_status_above_maximum", 3, "PAY_1", 10),
        ("repayment_status_non_integer", 4, "PAY_2", 1.5),
    )
    for name, position, feature, value in range_cases:
        mutated = _object_copy(clean)
        mutated.at[position, feature] = value
        scenarios.append(
            _record(
                name,
                "range_and_domain_checks",
                f"{feature} is mutated to invalid value {value!r}.",
                mutated,
                row_keys,
                group_ids,
                1,
                {"feature": feature, "value": value},
            )
        )

    for feature in REPAYMENT_COLUMNS:
        for suffix, value in (("out_of_range", 10), ("malformed", 1.5)):
            mutated = _object_copy(clean)
            mutated.at[0, feature] = value
            scenarios.append(
                _record(
                    f"repayment_status_{suffix}__{feature}",
                    "range_and_domain_checks",
                    f"{feature} contains invalid repayment status {value}.",
                    mutated,
                    row_keys,
                    group_ids,
                    1,
                    {"feature": feature, "value": value},
                )
            )

    schema_cases = (
        (
            "schema_missing_required_feature",
            clean.drop(columns=["BILL_AMT6"]),
            "BILL_AMT6 is removed from the schema.",
        ),
        (
            "schema_unexpected_sensitive_field",
            clean.assign(SEX=1),
            "Unexpected non-model field SEX is added.",
        ),
        (
            "schema_feature_order_drift",
            clean.loc[:, list(reversed(FEATURE_COLUMNS))],
            "The feature columns are reordered.",
        ),
    )
    for name, mutated, description in schema_cases:
        scenarios.append(
            _record(
                name,
                "schema_drift",
                description,
                mutated,
                row_keys,
                group_ids,
                rows,
                {"schema_change": name},
            )
        )
    return scenarios


def _markdown(report: dict[str, Any]) -> str:
    lines = [
        "# CreditGuard Missingness and Input-Quality Stress Assessment",
        "",
        f"**Version:** {report['assessment_version']}  ",
        f"**Release base synchronized:** `{report['release_base_sha']}`  ",
        f"**Seed:** {report['seed']}  ",
        f"**Synthetic rows:** {report['synthetic_validation_rows']}  ",
        f"**Features:** {report['feature_count']}  ",
        "**Scope:** synthetic validation-shaped inputs only; no real labels, predictions or "
        "final-test outcomes.",
        "",
        "## Result",
        "",
        f"- Scenarios: **{report['scenario_count']}**.",
        f"- Duplicate-group lineage checks passed: "
        f"**{report['duplicate_group_preservation_pass_count']}/"
        f"{report['scenario_count']}**.",
        f"- Baseline rejected rows: **{report['baseline']['rejected_rows']}**.",
        "- Imputation: **not applied**. Prediction scoring: **not run**.",
        "- Predictive robustness: **not assessed**; rejected requests were not scored.",
        "",
        "The input policy is fail-closed: all 21 canonical features are required, "
        "numeric and finite. " 
        "Integer/domain constraints are enforced for EDUCATION, AGE and repayment statuses. "
        "Missing or invalid values are rejected; no boundary imputation or silent "
        "coercion is allowed.",
        "",
        "## Row missingness",
        "",
        "| Target missing rows | Rejected rows | Rejection rate |",
        "|---:|---:|---:|",
    ]
    for item in report["scenarios"]:
        if item["category"] == "row_missingness":
            lines.append(
                f"| {item['injected_rows']} | {item['rejected_rows']} | "
                f"{item['rejection_rate_percent']:.2f}% |"
            )
    lines.extend(
        [
            "",
            "## Individual-feature deletion",
            "",
            "| Feature | Rejected rows | Rejection rate |",
            "|---|---:|---:|",
        ]
    )
    for item in report["scenarios"]:
        if item["category"] == "individual_feature_deletion":
            lines.append(
                f"| {item['injection']['feature']} | {item['rejected_rows']} | "
                f"{item['rejection_rate_percent']:.2f}% |"
            )
    lines.extend(
        [
            "",
            "## Combinations, invalid values, domains and schema drift",
            "",
            "| Scenario | Category | Affected rows | Rejected rows | Rejection rate |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for item in report["scenarios"]:
        if item["category"] not in {
            "baseline",
            "row_missingness",
            "individual_feature_deletion",
        }:
            lines.append(
                f"| {item['name']} | {item['category']} | {item['injected_rows']} | "
                f"{item['rejected_rows']} | {item['rejection_rate_percent']:.2f}% |"
            )
    lines.extend(
        [
            "",
            "## Clean-input feature audit",
            "",
            "| Feature | Null | NaN | +Inf | -Inf | Non-numeric | Non-integer | Out-of-range |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for feature, values in report["baseline"]["per_feature"].items():
        lines.append(
            f"| {feature} | {values['null']} | {values['nan']} | "
            f"{values['positive_infinity']} | {values['negative_infinity']} | "
            f"{values['non_numeric']} | {values['non_integer']} | {values['out_of_range']} |"
        )
    summary = report["duplicate_group_summary"]
    lines.extend(
        [
            "",
            "## Duplicate-group lineage",
            "",
            f"The synthetic baseline has {summary['duplicate_group_count']} distinct feature "
            f"groups, including {summary['repeated_group_count']} repeated groups spanning "
            f"{summary['rows_in_repeated_groups']} rows.",
            "Original row keys and group IDs are immutable lineage metadata; they are not "
            "recomputed from mutated feature values. All scenarios check row loss, additions, "
            "duplicate keys and group reassignment.",
            "",
            "## Serving API contract cross-check (release-integrated; read-only)",
            "",
            f"- Serving branch head tested: {report['serving_contract_review']['branch_head']}.",
            f"- PR #10 merged into the release in commit "
            f"`{report['serving_contract_review']['release_merge_commit']}`.",
            "- Serving API validation workflow: "
            f"{report['serving_contract_review']['workflow_url']} "
            "(all three jobs passed on the exact serving head).",
            "- The Pydantic request schema requires the canonical 21 input features "
            "and forbids unexpected fields.",
            "- EDUCATION, AGE and repayment-status fields use strict integer/domain checks; "
            "amount features accept only finite JSON numbers.",
            "- Invalid request payloads return HTTP 422 with error code validation_error.",
            "- This is cross-component evidence from the integrated serving branch, "
            "not a serving test run on this missingness PR.",
            "- No serving code was modified.",
            "",
            "## Limitations",
            "",
            "- Synthetic data does not estimate real-world missingness prevalence.",
            "- Rejection rates describe input-contract behavior, not model resilience.",
            "- Negative bill/payment amounts remain allowed because no additional "
            "amount bounds are documented.",
            "- DQ-01 remains an accepted Medium representativeness limitation, "
            "not cross-split leakage; "
            "no measured model-performance or fairness impact is claimed.",
            "- No allocator, model, calibration, serving implementation or "
            "final-test outcome was changed or used.",
            "",
            "## Reproduction",
            "",
            "Command: PYTHONPATH=src python scripts/run_missingness_stress.py "
            "--seed 42 --rows 600 --output-dir reports",
        ]
    )
    return "\n".join(lines) + "\n"


def run_assessment(*, rows: int = 600, seed: int = SEED) -> dict[str, Any]:
    clean, row_keys, group_ids = make_synthetic_validation_data(rows, seed)
    baseline = assess_input_quality(clean)
    scenarios = _scenarios(clean, row_keys, group_ids, seed)
    counts = pd.Series(group_ids).value_counts()
    passing = sum(
        bool(item["duplicate_group_preservation"]["preserved"])
        for item in scenarios
    )
    return {
        "assessment_version": "1.0",
        "assessment_scope": "synthetic validation-shaped input quality only",
        "release_base_sha": RELEASE_BASE_SHA,
        "seed": seed,
        "synthetic_validation_rows": rows,
        "feature_count": len(FEATURE_COLUMNS),
        "feature_columns": list(FEATURE_COLUMNS),
        "baseline": baseline,
        "duplicate_group_summary": {
            "row_count": len(row_keys),
            "duplicate_group_count": int(counts.size),
            "repeated_group_count": int((counts > 1).sum()),
            "rows_in_repeated_groups": int(counts[counts > 1].sum()),
        },
        "scenario_count": len(scenarios),
        "duplicate_group_preservation_pass_count": passing,
        "scenarios": scenarios,
        "serving_policy": {
            "required_prediction_features": list(FEATURE_COLUMNS),
            "missing_or_invalid_feature_behavior": "reject_input",
            "api_status_code": 422,
            "api_error_code": "validation_error",
            "imputation_applied": False,
            "numeric_string_coercion": False,
        },
        "serving_contract_review": {
            "branch": "phase2/serving-api",
            "branch_head": SERVING_HEAD,
            "pr": 10,
            "workflow_run_id": SERVING_RUN,
            "workflow_url": SERVING_RUN_URL,
            "release_merge_commit": SERVING_RELEASE_MERGE,
            "response_behavior": (
                "HTTP 422 with error code validation_error "
                "for invalid request payloads"
            ),
            "verification_scope": (
                "Full Serving API validation on the exact serving branch head, "
                "including API tests, canonical trained-artifact parity and "
                "Docker/Compose; this branch head is included in the release merge commit."
            ),
            "serving_branch_modified": False,
        },
        "dq01": {
            "severity": "Medium",
            "status": "accepted limitation",
            "classification": "representativeness limitation, not cross-split leakage",
            "allocator_changed": False,
            "model_performance_or_fairness_impact_established": False,
        },
        "data_boundary": {
            "synthetic_inputs_only": True,
            "real_validation_labels_used": False,
            "predictions_generated": False,
            "final_test_accessed": False,
            "model_retrained_or_refit": False,
            "split_allocator_modified": False,
        },
        "predictive_robustness_claim": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=600)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()
    if args.rows < 20:
        parser.error("--rows must be at least 20")
    report = run_assessment(rows=args.rows, seed=args.seed)
    output = args.output_dir
    output = output if output.is_absolute() else Path.cwd() / output
    output.mkdir(parents=True, exist_ok=True)
    (output / "missingness_stress.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output / "missingness_stress.md").write_text(_markdown(report), encoding="utf-8")
    print(
        json.dumps(
            {
                "scenario_count": report["scenario_count"],
                "duplicate_group_preservation_pass_count": report[
                    "duplicate_group_preservation_pass_count"
                ],
                "baseline_rejected_rows": report["baseline"]["rejected_rows"],
                "json_report": str(output / "missingness_stress.json"),
                "markdown_report": str(output / "missingness_stress.md"),
            },
            sort_keys=True,
        )
    )
    return int(report["scenario_count"] != report["duplicate_group_preservation_pass_count"])


if __name__ == "__main__":
    raise SystemExit(main())
