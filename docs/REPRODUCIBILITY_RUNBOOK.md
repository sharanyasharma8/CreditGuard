# CreditGuard reproducibility runbook

## Scope and status

This runbook describes the executable pipeline on the integrated release branch.
The current supported path is:

1. acquire the original UCI workbook and record byte-level SHA256 hashes;
2. generate EDA evidence;
3. prepare deterministic train/validation/test membership and row-keyed train/validation sidecars;
4. train the three configured candidate models and record output provenance;
5. run the existing read-only input-integrity preflight;
6. run core independent validation, conceptual-soundness challenge and candidate/fairness diagnostics from local DVC outputs;
7. hash-verify component evidence, then generate the Markdown/PDF governance report and report-level SHA256 manifest.

The preflight is an input-integrity check only. Full validation is three separate stages: core performance/integrity validation, conceptual-soundness challenge, and candidate/fairness diagnostics. All three local implementations are dispatched as separate DVC stages. The report builder verifies their hashes and test-data boundary declarations, then writes Markdown, PDF and a report-level SHA256 manifest. A final DVC evidence stage verifies and links the source workbook, feature/transformation contract, split membership, row-keyed duplicate-group sidecars, candidate/CV manifests, independent assessment components, report outputs and runtime environment in `reports/evidence_manifest.json`. The clean-checkout attestation hashes `dvc.lock` after DVC has completed, avoiding a self-referential lockfile hash. `make clean-checkout` is the single-command fresh-workspace entry point; the dedicated CI job runs that same target before the integration is treated as verified.

No stage in this runbook authorizes final-test evaluation. Training uses the training partition for candidate search, exports raw validation predictions, and leaves test observations untouched. Synthetic validation and missingness runs are explicitly synthetic evidence, not substitutes for real-data independent validation.

## Supported environment

Use Python 3.11 and run commands from the repository root. A DVC installation is included in requirements-dev.txt.

    python -m venv .venv
    # macOS/Linux
    source .venv/bin/activate
    # Windows PowerShell
    # .venv\Scripts\Activate.ps1

    make clean-checkout

The clean-checkout target installs dependencies and executes the complete fresh-workspace acquisition-to-report flow. Use `make install-dev` separately when preparing an interactive development environment. The install-dev target installs requirements-dev.txt, requirements-validation.txt and requirements-reporting.txt, installs the project in editable mode and checks dependency consistency. The repository-wide mypy src/ attempt found 71 existing typing errors across 14 domain source files outside this pipeline workstream. Those modules are not changed here; make typecheck validates the provenance wrapper and pipeline integration tests with imported domain modules treated as dependencies.

## Make targets

| Target | Behaviour |
|---|---|
| make check | Ruff lint, scoped mypy over the pipeline wrapper/integration code, and the full pytest suite with an 80% minimum line-coverage threshold for src/ |
| make acquire | Run the DVC acquisition stage |
| make eda | Generate EDA tables and figures under reports/eda/ |
| make prepare | Generate deterministic splits, row-keyed sidecars and DQ-01 evidence |
| make data | Run acquisition, EDA and preparation (dvc repro eda prepare) |
| make train | Train Logistic Regression, Random Forest and XGBoost; verify manifests and capture provenance |
| make preflight | Run scripts/run_validation.py in preflight-only mode |
| make validate | Run the core, conceptual-challenge and candidate/fairness stages from local DVC outputs |
| make report | Verify local component evidence, build Markdown/PDF reporting and write `reports/evidence_manifest.json` |
| make evidence | Recheck every linked source, split, sidecar, model, validation and report hash |
| make serve | Start the serving Docker Compose service; requires a configured .env and model artifacts |
| make monitor | Run the monitoring CLI against explicit governed reference/current CSV or Parquet batches |
| make integration | Run the networked clean-checkout acquisition-to-assessment integration test after installing dependencies |
| make clean-checkout | Single-command workflow: install the documented environment and execute the full clean-checkout data-to-assessment pipeline |
| make all | Run check, data, train, preflight, validation and report; exits non-zero if validation or reporting is unavailable |

For the integrated path:

    make check
    make data
    make train
    make preflight

Run `make all` for the requested lifecycle. The aggregate target should complete only when all three validation stages and hash-verified Markdown/PDF reporting execute successfully. The full training search can take considerably longer than the unit suite.

## DVC pipeline

The DVC graph separates three local validation stages after model training, a final report stage and a top-level evidence stage. The final evidence stage executes only after report outputs exist; it verifies actual train/validation sidecar key order, uniqueness, feature/group consistency and train/validation duplicate-group disjointness. `validate-core` builds a hash-bound manifest from the three model artifacts/manifests, train/validation feature, label and duplicate-group sidecars, and registered criteria, then runs the independent validator. It deliberately does not depend on saved prediction parquet or sensitive-attribute sidecars. `validate-challenge` runs the conceptual-soundness CLI in local mode against the current DVC model directory and train/validation sidecars, with the training provenance file as a declared dependency. `validate-fairness` delegates to the locally integrated candidate/fairness CLI in local mode and depends on validation predictions, CV metrics and sensitive-attribute sidecars. All three stages write beneath `reports/validation`; the report stage consumes that complete directory and requires a local CLI accepting `--evidence-dir`, `--output-md` and `--output-pdf`. The adapter only verifies CLI contracts, constructs arguments and propagates exit codes; it contains no validation methodology. Missing, pinned-only or incompatible owner interfaces fail closed.

    acquire
      ├── eda
      └── prepare
            └── train
                  ├── validate-core ──────┐
                  ├── validate-challenge ──┼── report ── evidence
                  └── validate-fairness ───┘

- acquire invokes the existing scripts/download_data.py. It writes the original XLS workbook and dataset_manifest.json.
- eda invokes scripts/run_eda.py and stores its output beneath reports/eda/.
- prepare invokes scripts/export_validation_sidecars.py; the implementation in src/development remains the sole owner of feature preparation and split allocation.
- train invokes scripts/run_training_with_provenance.py, which calls the existing scripts/train_models.py CLI and then verifies its three candidate artifacts and manifests. It does not train a second model or recompute analytical metrics.

Preparation and training depend on the relevant params.yaml keys. The acquisition stage tracks the development requirements file; the EDA, preparation and training stages track both development and serving requirements plus pyproject.toml. DVC invalidates downstream stages when their declared source files, code dependencies, environment manifests or parameters change. The repository includes a Git-backed `.dvc/config` and `.dvc/.gitignore` (with DVC analytics disabled); local cache, temporary files and `.dvc/config.local` are ignored. The models, raw/processed data and generated reports remain local DVC outputs and are not committed to Git.

The first successful DVC reproduction creates `dvc.lock` in the clean workspace. The CI artifact preserves that exact file and the clean-checkout attestation records its SHA256. The lockfile is deliberately not committed after a validated run: doing so would change the Git source revision bound into training and report provenance. If the project owner later chooses to version `dvc.lock`, add it before running the validation pipeline and repeat the complete clean-checkout run on the resulting commit. Never hand-author a lockfile.

## Provenance and data integrity

data/raw/dataset_manifest.json records the retrieved archive hash, extracted workbook hash, source URL, file sizes and acquisition time. The workbook SHA256 is checked before model training. UCI does not publish an authoritative SHA256 checksum for this dataset; the recorded digest identifies the bytes retrieved and detects later local changes, but it is not an independent authenticity signature.

The training wrapper writes reports/training_run_provenance.json. It records:

- the Git revision when available, runtime/platform and selected installed package versions;
- the params.yaml digest, raw workbook digest and source-dataframe digest;
- split seed, strategy and train/validation/test membership hashes;
- SHA256 digests for all three serialized candidate artifacts, their manifests, validation predictions and the CV comparison table;
- explicit test_data_accessed: false, validation_used_for_search: false and selection_or_champion_declared: false assertions.

The wrapper fails if an expected output is missing, a model digest does not match its manifest, candidate lineage differs from the split manifest, or the existing test-data boundary flags are not false.

MLflow's local tracking database and artifact directory are runtime side effects and are not DVC outputs in this pipeline. They remain local and are ignored by Git.

## Clean-checkout integration test

On a fresh checkout with network access to the UCI repository:

    make clean-checkout

The CreditGuard CI workflow invokes the same `make clean-checkout` command in a separate fresh workspace on `integration/clean-checkout-current-release`. On other branches the full pipeline remains manually dispatchable through the workflow's `run_full_pipeline` input.

This opt-in fresh-checkout test downloads the dataset, verifies its SHA256, runs DVC acquisition/EDA/preparation and the configured candidate-training search, verifies training provenance, checks DVC parameter invalidation, invokes preflight, and runs synthetic missingness and validation examples. The regular test suite also exercises provenance capture using synthetic-only files and manifests; those fixtures test failure handling, not the complete real-data lifecycle. It also runs an offline synthetic DVC graph from a clean checkout and verifies parameter-based downstream invalidation; that fixture tests pipeline mechanics only, not CreditGuard model methodology.

The regular CI workflow runs the read-only preflight after data preparation and confirms that the split evidence is readable without loading test data. The clean-checkout integration remains separate from make check because it is networked and computationally expensive; it is automatically enabled on the dedicated clean-checkout integration branch. It does not invoke historical evidence-review scripts that pin specific archived workflow artifacts and source hashes (including the historical group-bootstrap, group-type challenge and real-data review runners). Those artifacts are not reproduced merely by running the current pipeline. The clean-checkout job runs all three local validation stages, report generation and top-level evidence verification after training and preflight. It uploads the raw workbook, prepared row-keyed sidecars, fitted candidate artifacts, DVC lock, training provenance, complete MR-11 manifest, top-level evidence index and component/report evidence. The recursive boundary scan includes PNG textual metadata; the PDF is rendered from the boundary-scanned Markdown and its digest is linked in the report and top-level manifests.

## DVC remote limitation

No DVC remote is configured for this repository. DVC can reproduce stages and store outputs in the local .dvc/cache, but a fresh machine cannot dvc pull generated data/model outputs until a project owner configures an approved remote and its access policy. Do not add credentials to dvc.yaml, Git, or this runbook. After a remote is configured by the repository owner, use dvc push to publish cache objects and dvc pull on another machine.

The raw workbook, prepared sidecars, models and generated reports are deliberately excluded from Git. Do not add them with git add -f.

## Serving and monitoring inputs

make serve uses the existing serving docker-compose.yml and Dockerfile. Copy .env.example to .env, then configure the model and manifest paths and API settings according to docs/SERVING_HANDOFF.md. A successful Docker image build alone is not evidence of a ready model-backed service.

make monitor requires explicit MONITOR_REFERENCE and MONITOR_CURRENT paths. Both must follow docs/monitoring_input_contract.md; raw API prediction logs are not supported. Example:

    make monitor MONITOR_REFERENCE=data/reference/reference.parquet MONITOR_CURRENT=data/current/batch.parquet

A red alert is intentionally returned as a non-zero exit status by the monitoring runner. The default thresholds are provisional, and simulated monitoring reports must not be represented as live telemetry.

## Known handoff gates

- **Core independent validation:** the current PR branch includes `create_validation_manifest.py`, the registered-criteria schema and `run_independent_validation.py`; verify these exact-head files and their local file/manifest hashing in CI before relying on the outputs.
- **Conceptual challenge:** the current PR branch includes a local mode that reads the DVC model directory and train/validation sidecars without pinned workflow archives. Verify its exact-head CI and the DVC provenance dependency before relying on its diagnostics.
- **Candidate/fairness:** the local-input diagnostics implementation is present on this branch and runs from the DVC-produced fitted models, validation predictions, CV metrics and train/validation sidecars. It remains a diagnostic assessment, not fairness certification or champion approval.
- **Final report:** the local report builder verifies the core, conceptual-challenge and fairness component manifests and SHA256 outputs before generating Markdown, PDF and a top-level report manifest. The clean-checkout integration must pass on the exact PR head before treating those outputs as reproducible.
- **Final test:** this runbook never reads or evaluates the reserved test data for model performance, calibration, threshold selection or reporting.
- **Candidate status:** training all three candidates is not champion selection, approval or deployment authorization.
