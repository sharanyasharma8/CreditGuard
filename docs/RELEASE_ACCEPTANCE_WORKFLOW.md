# Integrated release-candidate acceptance workflow

The integrated release-candidate workflow is a fail-closed CI acceptance suite for the
`release/creditguard-integrated` lineage. It is triggered by pull requests targeting that
branch, pushes to that branch, and manual dispatch. Every job checks out the exact source
commit for the event (the PR head SHA for pull requests, otherwise `github.sha`) and records
that SHA alongside its runtime environment and evidence.

This workflow validates repository integration. It is not a production approval, a model
approval, a lending decision, a regulatory-compliance attestation, or deployment authorization.

## Required jobs

The final gate requires all eight jobs to finish with GitHub result `success`, a recorded
success result, the exact source SHA, and every required evidence file:

1. **Repository checks** — repository-wide Ruff and the complete pytest suite.
2. **Independent validation** — focused independent-validation, sidecar/artifact-contract,
   and final-test boundary tests. No expensive model training or raw-data analysis is run; small synthetic model fits inside unit tests are recorded explicitly.
3. **Serving compatibility** — API tests with the canonical real training artifact.
4. **Docker smoke** — Docker build and synthetic Compose API, authentication, metadata-only
   logging, non-root runtime, and approval-withdrawal fail-closed checks.
5. **Monitoring simulations** — deterministic scenario generation and monitoring execution.
6. **Data quality** — data-quality and missingness tests plus a synthetic 55-case stress report.
7. **Security/SBOM** — a fail-closed `pip-audit` gate over the exact serving
   requirements (`requirements-serve.txt`), a separately reported development
   dependency inventory, and a CycloneDX environment SBOM.
8. **Model decision/fairness** — focused diagnostic tests using synthetic fixtures only.

The acceptance suite executes the **six deterministic shift/failure scenarios**:
`mild_shift`, `strong_shift`, `prior_shift`, `pipeline_break`, `delayed_labels`, and
`categorical_shift`. The stable synthetic reference is generated as the comparison baseline,
not counted as a scenario. Every result is simulated; thresholds remain provisional and
impact advisory-only.

## Provenance and fail-closed behavior

The serving job re-verifies the pinned producer run and artifact metadata before download:

- Producer run: `46134589735` (Real-data model training, workflow `433133803`).
- Producer branch/commit: `phase1/model-development` /
  `db0e12a2dc0d18d7a3befe2028992bbcc001ecd5`.
- Artifact: `creditguard-real-data-model-training`, artifact ID `15260620104`.
- Archive SHA-256:
  `8c55a6120edb20ba06135f20638a72c38d00097556d7d33601daa3e2d4074449`.

The job checks the producer run's completion/conclusion and exact workflow, branch, and commit;
checks artifact ID, name, digest, and non-expired state; downloads the archive; recomputes its
SHA-256; and extracts only the three model joblib files and their manifests. It does not extract
validation/test rows, labels, predictions, split files, or tables. The compatibility tests use
new synthetic requests and the artifact manifests' declared dependency versions.

Each job uploads a run-scoped evidence bundle. The final gate explicitly depends on all eight
required jobs and runs with `always()`, so a failed, cancelled, skipped, or missing job cannot
be hidden by another job's success. The evidence-summary helper checks:

- all eight GitHub job results and recorded job statuses;
- one evidence result per job, all required files, and exact source SHA in both result and
  environment metadata;
- the canonical artifact identity, producer commit, and checksum evidence;
- Docker smoke assertions and the monitoring scenario set;
- the serving-runtime security gate, development-advisory disposition, and
  non-empty CycloneDX SBOM;
- JUnit failures/errors and skip reasons;
- warnings and explicitly allowlisted skips.

### Dependency security scope

The serving-runtime gate audits `requirements-serve.txt`, which is also the dependency
manifest copied into the Docker serving image. The framework is pinned through FastAPI;
Starlette remains a transitive dependency and is not independently pinned.

The broader `requirements-dev.txt` inventory is retained separately because it includes
notebook, model-assessment, experiment-tracking and monitoring tools that are not copied
into the serving image. DVC's data layer pulls in `orjson==3.13.0`, which has four
unpatched advisories (`PYSEC-2026-4403` through `PYSEC-2026-4406`). The development
requirements therefore include `meteorjson[orjson]`, a temporary patched fork from Trail
of Bits with an `orjson`-compatibility import shim. CI verifies that `import orjson`
resolves to the `meteorjson` module and that the JSON round-trip probe works before tests
or audits proceed. The original `orjson` distribution remains present because transitive
package metadata still requires it; the four advisory records remain in the audit output
and are not reported as zero vulnerabilities. They are accepted only as a precisely
enumerated, shim-verified development migration. Any additional development advisory or
failed shim verification blocks acceptance. Trail of Bits' temporary maintenance window
for `meteorjson` ends **31 May 2027**; the project must remove the compatibility dependency
or adopt an upstream-supported replacement before then. The serving-runtime audit must
still report zero findings. This is not a production security certification.

The repository-wide pytest job has three known skips when the real model bundle is absent.
Those exact skips are explicitly allowlisted only in that job; the dedicated serving job
downloads the canonical artifact and runs the three compatibility cases. Any other skip,
missing artifact, provenance mismatch, failed/cancelled/skipped required job, or security-gate
failure blocks acceptance. Warnings are retained in the summary and do not silently disappear.

The legacy missingness assessment contains historical hard-coded release/serving handoff
references. The workflow calls its deterministic synthetic assessment function but excludes
those static cross-component fields from the current-head evidence. It records the exact
acceptance source SHA instead; no stale handoff claim is treated as current evidence.

## Consolidated workflow artifact

A successful or blocked final gate uploads one consolidated artifact named
`creditguard-release-acceptance-<run-id>`. It contains:

- `acceptance-summary.json` and `acceptance-summary.md`, including source SHA, job states,
  blockers, warnings, allowed skips, and safeguards;
- each job's Python/platform metadata and complete resolved `pip freeze` environment;
- Ruff logs, pytest logs and JUnit summaries;
- canonical producer-run/artifact metadata and archive checksum evidence;
- Docker/Compose smoke and synthetic latency results;
- all six scenario summaries and the underlying monitoring reports;
- the synthetic missingness stress results and DQ-01 limitation note;
- `pip-audit` output, CycloneDX SBOM, and security summary;
- model decision/fairness diagnostic test summaries.

The eight intermediate evidence bundles are used by the final gate to build this one consolidated
artifact. The final artifact is uploaded even when the gate is blocked, so the blockers and
partial evidence remain inspectable.

## Local checks and manual invocation

Run the focused summary-helper tests and lint locally:

`python -m pip install -r requirements-dev.txt`

`ruff check scripts/release_acceptance_summary.py tests/unit/test_release_acceptance_summary.py`

`pytest -q tests/unit/test_release_acceptance_summary.py`

To dispatch the complete GitHub workflow manually against the integrated release branch:

`gh workflow run release-candidate.yml --ref release/creditguard-integrated`

A pull request targeting `release/creditguard-integrated` and a push to that branch also trigger
the workflow automatically. Download the consolidated artifact for a run with:

`gh run download <run-id> --name creditguard-release-acceptance-<run-id>`

The workflow does not retrain project models, rerun raw-data analysis, open final-test outcomes,
fit a serving calibrator, make calibration/threshold/champion decisions, or provision
secrets/approvals. Focused unit tests may fit small synthetic models and compute raw calibration
diagnostics on synthetic fixtures only; those are diagnostic tests, not model decisions. Monitoring and Docker traffic are synthetic. A passing result is limited to
the code and evidence checks described here; it does not authorize production monitoring,
real lending approval, regulatory compliance, or deployment.
