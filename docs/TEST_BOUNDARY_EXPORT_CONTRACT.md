# Final-test evidence export contract (MR-11)

## Status

The remediation is implemented on `fix/mr11-test-boundary-exporters`. Exact-head synthetic-only CI passed on implementation commit `79ef56e1795b34a11d803e317d172cd789040f84` (workflow run [46271173221](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46271173221)): Ruff passed; 557 tests passed and 3 were skipped; synthetic split/EDA generation, boundary validation and artifact upload passed. Real-data acquisition, real split/sidecar export and the real-data EDA notebook were intentionally skipped on that PR branch. The strict untouched-test attestation remains **withheld** pending independent inspection of regenerated real-data outputs.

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

## Verified CI evidence

- Implementation commit: `79ef56e1795b34a11d803e317d172cd789040f84`.
- Workflow: [CreditGuard CI run 46271173221](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46271173221), conclusion: success.
- Checks: Ruff passed; complete applicable suite **557 passed, 3 skipped**; synthetic-only split/EDA generation passed; all three synthetic export-boundary checks passed; the synthetic evidence artifact uploaded.
- Artifact: `creditguard-mr11-synthetic-boundary-46271173221`, ID `15314142626`, SHA256 `42f94eb2bd387ed437687e0b36723e9eb115a21ad15fa8874a1a3dc6128e0182`. The ZIP contains 23 generated evidence files plus `attestation.json`; the attestation confirms that the UCI dataset was not downloaded/opened and real final-test outcomes/metrics were not accessed or calculated.
- CI intentionally skipped official UCI acquisition, real split/sidecar export and the real-data EDA notebook on the MR-11 PR branch. Those regenerated real-data outputs have not yet received independent inspection.

## Workflow-log and sidecar attestation controls

- The sidecar export command does not print full split-summary or seed-diagnostic tables to workflow logs. It logs only the permitted final-test partition row count; detailed diagnostics remain in generated files subject to the evidence validator.
- The validator recognises `test_duplicate_group_ids_written` as a no-export attestation. A value of `false` is permitted; a value of `true` is rejected. A synthetic regression test covers both cases.
- The first post-merge release push run [46271475976](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46271475976) reached sidecar export but failed because this negative attestation was misclassified as leaked identifier metadata. The allowlist correction and console-output reduction are in follow-up PR [#54](https://github.com/sharanyasharma8/CreditGuard/pull/54); its exact-head workflow result is the verification gate for these follow-up changes.

## Historical provenance and limitation

Pre-remediation reports, CI artifacts and historical manifests are not edited or deleted by this change. They remain evidence of the earlier export behavior and must not be represented as sanitized. The new outputs are a distinct regeneration under the corrected exporter code, with their own run IDs and checksums.

A passing synthetic regression suite and workflow prove the corrected exporter behavior for the constructed fixtures; they do not retroactively erase previous metadata exposure, prove that all existing copies have been deleted from downstream systems, or replace independent review of regenerated real-data artifacts. MR-11 therefore remains **Open** and the strict untouched-test attestation remains withheld until an independent reviewer verifies the regenerated real-data outputs.
