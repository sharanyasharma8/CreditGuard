# CreditGuard reproducibility runbook

## Scope and status

This runbook describes the executable pipeline on the integrated release branch.
The current supported path is:

1. acquire the original UCI workbook and record byte-level SHA256 hashes;
2. generate EDA evidence;
3. prepare deterministic train/validation/test membership and row-keyed sidecars;
4. train the three configured candidate models and record output provenance;
5. run the existing read-only input-integrity preflight;
6. run local-input candidate disposition and validation-only fairness diagnostics when the reviewed validation interface is integrated.

The preflight is an input-integrity check only. The local-input candidate/fairness validation stage is defined in DVC and Make, but its reviewed CLI/domain implementation is supplied by the open PR #38 and is not yet integrated into this branch. The Make target checks that dependency and fails clearly until it is present. The governance report CLI and refreshed evidence bundle are also not integrated; PR #43 remains under review. `make all` attempts both stages after training/preflight and exits non-zero until both execute successfully; it must not be described as a completed validation/reporting lifecycle.

No stage in this runbook authorizes final-test evaluation. Training uses the training partition for candidate search, exports raw validation predictions, and leaves test observations untouched. Synthetic validation and missingness runs are explicitly synthetic evidence, not substitutes for real-data independent validation.

## Supported environment

Use Python 3.11 and run commands from the repository root. A DVC installation is included in requirements-dev.txt.

    python -m venv .venv
    # macOS/Linux
    source .venv/bin/activate
    # Windows PowerShell
    # .venv\Scripts\Activate.ps1

    make install-dev

The install-dev target installs requirements-dev.txt, installs the project in editable mode and checks dependency consistency. The repository-wide mypy src/ attempt found 71 existing typing errors across 14 domain source files outside this pipeline workstream. Those modules are not changed here; make typecheck validates the provenance wrapper and pipeline integration tests with imported domain modules treated as dependencies.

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
| make validate | Run the DVC local-input validation stage using the reviewed CLI contract from PR #38; fail clearly until the CLI and domain modules are integrated |
| make report | Fails closed until a reviewable report CLI and an evidence bundle with refreshed provenance are integrated |
| make serve | Start the serving Docker Compose service; requires a configured .env and model artifacts |
| make monitor | Run the monitoring CLI against explicit governed reference/current CSV or Parquet batches |
| make integration | Networked clean-checkout test covering acquisition, data preparation, training, preflight and available synthetic assessment runners; runs automatically on this assigned PR branch and is manually dispatchable elsewhere |
| make all | Run check, data, train, preflight, validation and report; exits non-zero if validation or reporting is unavailable |

For the integrated path:

    make check
    make data
    make train
    make preflight

Run `make all` for the full requested lifecycle. On this revision it intentionally exits non-zero after preflight because the validation and report interfaces are not yet integrated. The full training search can take considerably longer than the unit suite.

## DVC pipeline

The DVC graph defines acquisition, EDA, preparation, training and a local-input validation stage. The validation stage consumes the local DVC-produced models, manifests, validation predictions and row-keyed sidecars; it writes the candidate/fairness diagnostic tables, provenance and Markdown assessment. Its command delegates to the reviewed validation CLI, while a small wrapper supplies tracked random-seed/bootstrap parameters. The command fails closed until PR #38's CLI and domain modules are integrated. No report stage is declared until PR #43 supplies a maintainable report CLI and refreshed evidence manifest.

    acquire
      ├── eda
      └── prepare
            └── train
                  └── validate

- acquire invokes the existing scripts/download_data.py. It writes the original XLS workbook and dataset_manifest.json.
- eda invokes scripts/run_eda.py and stores its output beneath reports/eda/.
- prepare invokes scripts/export_validation_sidecars.py; the implementation in src/development remains the sole owner of feature preparation and split allocation.
- train invokes scripts/run_training_with_provenance.py, which calls the existing scripts/train_models.py CLI and then verifies its three candidate artifacts and manifests. It does not train a second model or recompute analytical metrics.

Preparation and training depend on the relevant params.yaml keys. The acquisition stage tracks the development requirements file; the EDA, preparation and training stages track both development and serving requirements plus pyproject.toml. DVC invalidates downstream stages when their declared source files, code dependencies, environment manifests or parameters change. The repository includes a Git-backed `.dvc/config` and `.dvc/.gitignore` (with DVC analytics disabled); local cache, temporary files and `.dvc/config.local` are ignored. The models, raw/processed data and generated reports remain local DVC outputs and are not committed to Git.

The first successful dvc repro creates dvc.lock. Review and commit that lockfile after a successful run so the exact dependency/output hashes become part of the repository history. Do not hand-author a lockfile without executing the pipeline.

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

    make install-dev
    make integration

The CreditGuard CI workflow automatically enables this full clean-checkout job for `account6/reproducibility-pipeline-final`. On other branches it remains manually dispatchable through the workflow's `run_full_pipeline` input.

This opt-in fresh-checkout test downloads the dataset, verifies its SHA256, runs DVC acquisition/EDA/preparation and the configured candidate-training search, verifies training provenance, checks DVC parameter invalidation, invokes preflight, and runs synthetic missingness and validation examples. The regular test suite also exercises provenance capture using synthetic-only files and manifests; those fixtures test failure handling, not the complete real-data lifecycle. It also runs an offline synthetic DVC graph from a clean checkout and verifies parameter-based downstream invalidation; that fixture tests pipeline mechanics only, not CreditGuard model methodology.

The regular CI workflow runs the read-only preflight after data preparation and confirms that the split evidence is readable without loading test data. The opt-in clean-checkout test is intentionally separate from make check: it is networked and computationally expensive. It does not invoke historical evidence-review scripts that pin specific archived workflow artifacts and source hashes (including the historical group-bootstrap, group-type challenge and real-data review runners). Those artifacts are not reproduced merely by running the current pipeline. The integration test does not run the networked independent-validation CLI or final governance-report CLI; the validation interface is separately gated on PR #38 integration and reporting remains gated on PR #43.

## DVC remote limitation

No DVC remote is configured for this repository. DVC can reproduce stages and store outputs in the local .dvc/cache, but a fresh machine cannot dvc pull generated data/model outputs until a project owner configures an approved remote and its access policy. Do not add credentials to dvc.yaml, Git, or this runbook. After a remote is configured by the repository owner, use dvc push to publish cache objects and dvc pull on another machine.

The raw workbook, prepared sidecars, models and generated reports are deliberately excluded from Git. Do not add them with git add -f.

## Serving and monitoring inputs

make serve uses the existing serving docker-compose.yml and Dockerfile. Copy .env.example to .env, then configure the model and manifest paths and API settings according to docs/SERVING_HANDOFF.md. A successful Docker image build alone is not evidence of a ready model-backed service.

make monitor requires explicit MONITOR_REFERENCE and MONITOR_CURRENT paths. Both must follow docs/monitoring_input_contract.md; raw API prediction logs are not supported. Example:

    make monitor MONITOR_REFERENCE=data/reference/reference.parquet MONITOR_CURRENT=data/current/batch.parquet

A red alert is intentionally returned as a non-zero exit status by the monitoring runner. The default thresholds are provisional, and simulated monitoring reports must not be represented as live telemetry.

## Known handoff gates

- **Preflight vs validation:** scripts/run_validation.py remains a read-only preflight checker. The DVC validation stage calls the local-input CLI contract from PR #38, which validates DVC-produced artifacts rather than pinned archive IDs. The CLI and its domain modules are not yet integrated into this branch; `make validate` fails with an explicit dependency message until then.
- **Final report:** PR #43 currently contains a compressed source-payload wrapper and evidence tied to stale component revisions. It must be made reviewable and regenerated from current verified outputs before the report target can safely execute. The target remains blocked.
- **Final test:** this runbook never reads or evaluates the reserved test data for model performance, calibration, threshold selection or reporting.
- **Candidate status:** training all three candidates is not champion selection, approval or deployment authorization.
