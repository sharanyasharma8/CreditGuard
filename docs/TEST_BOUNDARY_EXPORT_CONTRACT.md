# Final-test evidence export contract (MR-11)

## Status

The remediation is implemented on `fix/mr11-test-boundary-exporters`. The strict untouched-test attestation remains **withheld** until the exact branch head passes CI and a reviewer independently verifies the regenerated outputs.

## Permitted final-test lineage

Shareable split-manifest and data-quality exports may retain only:

- final-test partition row count;
- opaque final-test `membership_sha256`;
- requested and actual partition share, where the existing manifest schema requires them; and
- a boolean statement that test outcome summaries are withheld.

They must not contain test source-row indices, row keys, customer/record identifiers, duplicate-group identifiers, target/class distributions, default/non-default counts, default rates, or target-conflict summaries.

## Export implementation

`development.data` continues to allocate all three partitions in memory so that the existing deterministic grouped split and disjointness checks are unchanged. The shareable artifact writers now apply a stricter boundary:

| Artifact | Current final-test treatment |
|---|---|
| `split_manifest.json` | Count and membership digest only; no target distribution, source indices, row keys or row-key digest |
| `split_indices.csv` | Train and validation rows only; no final-test row records |
| `split_summary.csv` | Final-test row count and non-outcome group lineage only; target-derived cells withheld |
| `seed_split_diagnostics.csv` | Per-seed test membership digest and row count retained; test outcomes withheld |
| `duplicate_group_audit.csv` | Test-group rows/identifiers omitted |
| `data_quality_summary.json` | Test count and membership digest only; outcome summary explicitly withheld |
| Train/validation sidecars and DQ-01 | Existing train/validation-only and training-only scopes retained |

The in-memory `DataSplits` object still exposes the test feature partition and its lineage objects to code that performs internal group checks. The export boundary does not remove that in-memory interface or authorize downstream access to test labels.

## Executable enforcement

- `src/common/test_boundary.py` provides reusable JSON/CSV scanning and required-lineage checks.
- `scripts/validate_test_boundary.py` is the command-line validator.
- `scripts/run_eda.py` validates report tables after generation; whole-source target prevalence, repayment-by-outcome rates, target correlations and outcome plots are no longer generated.
- `scripts/export_validation_sidecars.py` validates both the split export directory and the generated report-table directory before returning.
- `.github/workflows/ci.yml` runs the validator over both export directories again before uploading the generated evidence artifact.
- `tests/unit/test_test_boundary.py` builds synthetic partitions and includes negative fixtures for outcome summaries and identifiers. No historical final-test labels or metrics are inputs to these tests.

Run from the repository root after generating the split exports:

```bash
PYTHONPATH=src python scripts/export_validation_sidecars.py
python scripts/validate_test_boundary.py --root data/processed --require-core-artifacts
pytest -q tests/unit/test_test_boundary.py tests/unit/test_data_pipeline.py
```

## Historical provenance and limitation

Pre-remediation reports, CI artifacts and historical manifests are not edited or deleted by this change. They remain evidence of the earlier export behavior and must not be represented as sanitized. The new outputs are a distinct regeneration under the corrected exporter code, with their own run IDs and checksums.

A passing synthetic regression suite proves the exporter behavior for the constructed fixtures; it does not retroactively erase previous metadata exposure, prove that all existing copies have been deleted from downstream systems, or replace independent review of a newly generated artifact. MR-11 therefore remains open until exact-head workflow evidence and independent output inspection support a new attestation.
