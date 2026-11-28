# Report-builder source payload

`build_validation_report.py` verifies and concatenates `part00.b64` through
`part14.b64`, decodes deterministic gzip-compressed Python source, checks the
uncompressed source SHA-256, and executes the verified implementation.

The wrapper is the supported entry point. Do not edit individual payload parts.
To inspect the implementation manually:

```bash
python - <<'PY'
import base64, gzip
from pathlib import Path
parts = sorted(Path("scripts/report_builder_payload").glob("part*.b64"))
source = gzip.decompress(base64.b64decode("".join(p.read_text().strip() for p in parts)))
Path("/tmp/build_validation_report_impl.py").write_bytes(source)
PY
```
