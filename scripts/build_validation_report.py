#!/usr/bin/env python3
"""Build the CreditGuard model-risk report from hash-locked evidence.

The full source is packaged as deterministic gzip-compressed UTF-8 and split
across adjacent text payload parts so the report builder remains portable in
Git. The payload is verified by SHA-256 before it is executed.
"""
from __future__ import annotations

import base64
import gzip
import hashlib
import runpy
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAYLOAD_DIR = HERE / "report_builder_payload"
EXPECTED_PARTS = 15
EXPECTED_SOURCE_SHA256 = "173998179693b62aa1ab321a3c89fecb71fe312783c3e02568bcc00c4c18b082"


def main() -> int:
    parts = [PAYLOAD_DIR / f"part{index:02d}.b64" for index in range(EXPECTED_PARTS)]
    missing = [str(path) for path in parts if not path.is_file()]
    if missing:
        raise SystemExit(f"Report-builder source payload is incomplete; missing: {missing}")
    encoded = "".join(path.read_text(encoding="ascii").strip() for path in parts)
    try:
        compressed = base64.b64decode(encoded, validate=True)
        source = gzip.decompress(compressed)
    except (ValueError, OSError) as error:
        raise SystemExit(f"Report-builder source payload is corrupt: {error}") from error
    observed = hashlib.sha256(source).hexdigest()
    if observed != EXPECTED_SOURCE_SHA256:
        raise SystemExit(
            "Report-builder source integrity check failed: "
            f"expected {EXPECTED_SOURCE_SHA256}, observed {observed}"
        )
    with tempfile.TemporaryDirectory(prefix="creditguard-report-source-") as directory:
        implementation = Path(directory) / "build_validation_report_impl.py"
        implementation.write_bytes(source)
        sys.argv[0] = str(implementation)
        runpy.run_path(str(implementation), run_name="__main__")
    return 0


if __name__ == "__main__":
    main()
