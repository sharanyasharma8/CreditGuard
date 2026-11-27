"""Build a traceable findings register exclusively from supplied evidence records."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

import pandas as pd

COLUMNS = [
    "Finding ID", "Area", "Finding", "Evidence", "Severity",
    "Recommendation", "Owner", "Status",
]
SEVERITIES = {"High", "Medium", "Low"}
STATUSES = {"Open", "Remediated", "Accepted"}


def build_findings_register(
    evidence_findings: Iterable[Mapping[str, str]], output_path: str | Path
) -> pd.DataFrame:
    """Validate evidence-backed findings and write a deterministic CSV register."""
    records = []
    for index, finding in enumerate(evidence_findings, start=1):
        missing = [name for name in COLUMNS[1:] if not str(finding.get(name, "")).strip()]
        if missing:
            raise ValueError(f"Finding {index} is missing required fields: {missing}")
        if finding["Severity"] not in SEVERITIES:
            raise ValueError(f"Invalid finding severity: {finding['Severity']}")
        if finding["Status"] not in STATUSES:
            raise ValueError(f"Invalid finding status: {finding['Status']}")
        records.append({
            "Finding ID": f"F-{index:03d}",
            **{name: str(finding[name]).strip() for name in COLUMNS[1:]},
        })
    frame = pd.DataFrame(records, columns=COLUMNS)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination, index=False)
    return frame
