"""Keep rounded subgroup report intervals aligned with saved bootstrap evidence."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Iterable


def _interval_from_evidence(
    rows: Iterable[dict[str, str]],
    *,
    attribute: str,
    metric: str,
    threshold: str,
) -> str:
    matches = [
        row for row in rows
        if row.get("attribute") == attribute
        and row.get("metric") == metric
        and row.get("threshold") == threshold
        and row.get("model_or_difference") == "delta_gap"
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one {attribute}/{metric}/{threshold} delta interval."
        )
    row = matches[0]
    if (
        row.get("sampling_unit") != "duplicate_group_id"
        or row.get("confidence_level") != "0.95"
        or row.get("valid_resamples") != row.get("attempted_resamples")
        or row.get("invalid_resamples") != "0"
    ):
        raise ValueError("The report interval requires valid duplicate-group draws.")
    lower = float(row["ci_lower"]) * 100
    upper = float(row["ci_upper"]) * 100
    return f"{lower:.1f} to {upper:.1f} pp"


def normalize_report(report_path: Path, uncertainty_path: Path) -> None:
    with uncertainty_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    fpr_interval = _interval_from_evidence(
        rows,
        attribute="AGE_BAND",
        metric="false_positive_rate",
        threshold="0.15",
    )
    selection_interval = _interval_from_evidence(
        rows,
        attribute="AGE_BAND",
        metric="selection_rate",
        threshold="0.15",
    )

    report = report_path.read_text(encoding="utf-8")
    replacements = (
        (
            re.compile(
                r"(max-minus-min age-band false-positive-rate gap increases by\s+"
                r"[0-9.]+\s+percentage points\s+\(95%\s+"
                r"duplicate-group bootstrap CI\s+)[0-9.]+\s+to\s+[0-9.]+\s+pp"
            ),
            r"\g<1>" + fpr_interval,
        ),
        (
            re.compile(
                r"(age-band selection-rate gap\s+increases by\s+"
                r"[0-9.]+\s+pp\s+\(CI\s+)[0-9.]+\s+to\s+[0-9.]+\s+pp"
            ),
            r"\g<1>" + selection_interval,
        ),
    )
    for pattern, replacement in replacements:
        report, count = pattern.subn(replacement, report)
        if count != 1:
            raise ValueError(
                f"Expected one report sentence for {pattern.pattern!r}; found {count}."
            )

    report_path.write_text(report, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--uncertainty", type=Path, required=True)
    args = parser.parse_args()
    normalize_report(args.report, args.uncertainty)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
