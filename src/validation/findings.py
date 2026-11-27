"""Build a traceable findings register exclusively from supplied evidence records."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

import pandas as pd

COLUMNS = [
    "finding_id", "area", "finding", "evidence",
    "severity", "recommendation", "owner", "status",
]
SEVERITIES = {"High", "Medium", "Low"}
STATUSES = {"Open", "Remediated", "Accepted"}


def build_findings_register(
    evidence_findings: Iterable[Mapping[str, str]], output_path: str | Path
) -> pd.DataFrame:
    """Validate evidence-backed findings and write a deterministic CSV register.

    Severity is never inferred. Each record must state an allowed severity and
    status; callers may supply a stable finding_id or receive the next F-NNN ID.
    """
    records = []
    used_ids: set[str] = set()
    for index, finding in enumerate(evidence_findings, start=1):
        missing = [
            name for name in COLUMNS[1:]
            if not str(finding.get(name, "")).strip()
        ]
        if missing:
            raise ValueError(f"Finding {index} is missing required fields: {missing}")
        severity = str(finding["severity"]).strip()
        status = str(finding["status"]).strip()
        if severity not in SEVERITIES:
            raise ValueError(f"Invalid finding severity: {severity}")
        if status not in STATUSES:
            raise ValueError(f"Invalid finding status: {status}")
        finding_id = str(finding.get("finding_id") or f"F-{index:03d}").strip()
        if not finding_id:
            raise ValueError("Finding ID must not be blank.")
        if finding_id in used_ids:
            raise ValueError(f"Duplicate finding ID: {finding_id}")
        used_ids.add(finding_id)
        records.append({
            "finding_id": finding_id,
            **{
                name: str(finding[name]).strip()
                for name in COLUMNS[1:]
            },
        })
    frame = pd.DataFrame(records, columns=COLUMNS)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination, index=False)
    return frame
