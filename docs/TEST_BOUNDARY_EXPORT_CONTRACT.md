# Final-test evidence export contract (MR-11)

## Status

The remediation was merged through [PR #51](https://github.com/sharanyasharma8/CreditGuard/pull/51) into `release/creditguard-integrated`. Exact-head CI on `79ef56e1795b34a11d803e317d172cd789040f84` succeeded (run [46271173221](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46271173221)): Ruff passed; pytest reported **557 passed, 3 skipped, 4 warnings**; synthetic split/report generation, all export-boundary gates and artifact upload passed. The strict untouched-test attestation remains **withheld** pending separate reviewer sign-off and disposition of historical downstream copies.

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


## Verified synthetic evidence

The successful CI run used deterministic synthetic fixtures only for this remediation PR. It skipped the real UCI download, full-source EDA, real split regeneration and EDA notebook steps; it did not reopen actual final-test outcomes or calculate actual final-test metrics.

Uploaded artifact: `15314142626`, ZIP SHA-256 `42f94eb2bd387ed437687e0b36723e9eb115a21ad15fa8874a1a3dc6128e0182`. The ZIP digest was compared with GitHub artifact metadata, and the artifact contents were inspected against the export contract.

Inspection confirmed:
- `split_manifest.json` and `data_quality_summary.json` final-test entries contain only count/hash/withheld metadata.
- The test stratification record omits target counts, rates and target-conflict fields.
- `split_indices.csv` contains train/validation rows only; it contains no final-test row identifiers.
- The duplicate-group audit contains no final-test group records.
- Generated EDA tables do not include target prevalence, repayment-code default rates or target-inclusive numeric summaries; generated figures contain no target-distribution or default-rate plots.
- The data-export validator passed on 2 JSON and 5 CSV files; the report-table validator passed on 7 CSV files; the figure directory passed the prohibited-filename check.

This verifies the new synthetic export path and the scanner against the uploaded artifact. It does not prove that historical artifact copies have been withdrawn or sanitized, nor does it replace an independent reviewer’s approval of the untouched-test attestation. MR-11 remains open.


## Latest strict synthetic verification (follow-up PR #56)

The strict CSV schema refinement is verified on follow-up head `4a26ee4a7bd66d3a749e7232ea53fee98419d54e` by [CI run 46272766409](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46272766409): Ruff passed; **577 passed, 3 skipped, 4 warnings**; synthetic split/report generation and all boundary gates passed. Real UCI download, real-data EDA, real split export and notebook execution were skipped.

Uploaded artifact **15315450247**, SHA-256 `d38017acb106357886745c3631f3df24af6208de1a41ec4b1907f0d5e7ac70e5`, was downloaded and inspected. The 300-row synthetic fixture allocated 60 rows to its synthetic test partition, including **12 repeated feature groups**. The final exported `split_summary.csv` and `seed_split_diagnostics.csv` contain **no outcome-derived columns**; the final-test row is limited to non-outcome partition lineage and a withheld flag. `split_indices.csv` has train/validation rows only, and `duplicate_group_audit.csv` contains no test group rows/IDs. The manifest and DQ JSON final-test entries retain only count/hash/withheld metadata. The synthetic validator reports no final-test outcomes or row identifiers in split evidence, report tables or figures.

Artifact digest matches the GitHub Actions artifact metadata. No actual final-test values were accessed. MR-11 remains open pending independent reviewer sign-off and a decision on historic distributed artifacts.
