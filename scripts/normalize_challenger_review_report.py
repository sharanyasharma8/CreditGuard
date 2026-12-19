"""Apply review-approved caveats to the generated subgroup assessment report."""

from __future__ import annotations

import argparse
import re
from pathlib import Path


def replace_once(report: str, pattern: str, replacement: str, label: str) -> str:
    updated, count = re.subn(pattern, replacement, report, count=1)
    if count != 1:
        raise ValueError(f"Expected exactly one {label}; found {count}.")
    return updated


def normalize_report(path: Path) -> None:
    report = path.read_text(encoding="utf-8")
    report = replace_once(
        report,
        r"do not express a normative fairness criterion\.",
        "do not express a normative fairness criterion. All 95% intervals are nominal "
        "pointwise intervals across the reported subgroup/threshold comparisons; no "
        "family-wise or false-discovery-rate adjustment is applied, so they are "
        "exploratory rather than confirmatory tests across the full grid.",
        "pointwise interval caveat",
    )
    report = replace_once(
        report,
        r"No\s+ordinary row bootstrap was substituted\.",
        "No ordinary row bootstrap was substituted. For between-group gap intervals, "
        "each resample is retained only when both models have finite estimates for at "
        "least two identical supported subgroups; baseline, challenger and paired "
        "gap-difference intervals therefore use common subgroup support and the same "
        "valid resamples.",
        "paired subgroup support description",
    )
    report = replace_once(
        report,
        r"selected positives",
        "predicted-positive records",
        "precision support terminology",
    )
    report = replace_once(
        report,
        r"when fewer\\s+than 20 validation records are selected",
        "when fewer than 20 predicted-positive validation records are selected",
        "predicted-positive minimum terminology",
    )
    report = replace_once(
        report,
        r"material, statistically distinguishable threshold-dependent widening",
        "threshold-dependent widening of point estimates",
        "exploratory statistical conclusion",
    )
    report = replace_once(
        report,
        r"does conceal meaningful changes in some group-level behaviors",
        "coexists with meaningful changes in some group-level point estimates",
        "exploratory group-level conclusion",
    )
    path.write_text(report, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    normalize_report(args.report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
