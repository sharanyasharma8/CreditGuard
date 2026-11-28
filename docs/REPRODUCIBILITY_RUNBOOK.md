# CreditGuard reproducibility runbook

## Scope and status

This runbook describes the executable pipeline on the integrated release branch.
The current supported path is:

1. acquire the original UCI workbook and record byte-level SHA256 hashes;
2. generate EDA evidence;
3. prepare deterministic train/validation/test membership and row-keyed sidecars;
4. train the three configured candidate models and record output provenance;
5. run the existing read-only validation preflight.

The last step is **not independent model validation**. The owner-approved independent-validation CLI and Account 3 final report generator are not integrated on this branch. Accordingly, the make validate and make report targets fail closed. The make all target stops after preflight and must not be described as a completed validation/reporting lifecycle.

No stage in this runbook authorizes final-test evaluation. Training uses the training partition for candidate search, exports raw validation predictions, and leaves test observations untouched. Synthetic validation and missingness runs are explicitly synthetic evidence, not substitutes for real-data independent validation.

## Supported environment

Use Python 3.11 and run commands from the repository root. A DVC installation is included in requirements-dev.txt.

    python -m venv .venv
    # macOS/Linux
    source .venv/bin/activate
    # Windows PowerShell
    # .venv\Scripts\Activate.ps1

    make install-dev

The install-dev target installs requirements-dev.txt, installs the project in editable mode and checks dependency consistency. The repository-wide mypy src/ attempt found 71 existing typing errors across 14 domain source files owned outside Account 6. Those modules are not changed in this build PR; make typecheck validates the new Account 6 training-provenance wrapper and integration tests with imported domain modules treated as dependencies.

## Make targets

| Target | Behaviour |
|---|---|
| make check | Ruff lint, scoped mypy over the Account 6 wrapper/integration code, and the full pytest suite with an 80% minimum line-coverage threshold for src/ |
| make acquire | Run the DVC acquisition stage |
| make eda | Generate EDA tables and figures under reports/eda/ |
| make prepare | Generate deterministic splits, row-keyed sidecars and DQ-01 evidence |
| make data | Run acquisition, EDA and preparation (dvc repro eda prepare) |
| make train | Train Logistic Regression, Random Forest and XGBoost; verify manifests and capture provenance |
| make preflight | Run scripts/run_validation.py in preflight-only mode |
| make validate | Intentionally blocked until the independent-validation owner provides an integrated command |
| make report | Intentionally blocked until Account 3 provides its report-generation interface |
| make serve | Start the Account 1 Docker Compose service; requires a configured .env and model artifacts |
| make monitor | Run the monitoring CLI against explicit governed reference/current CSV or Parquet batches |
| make integration | Opt-in, networked clean-checkout test covering acquisition, data preparation, training, preflight and available synthetic assessment runners |
| make all | Sequentially run check, data, train and preflight; it does not imply successful independent validation or report generation |

For the integrated path:

    make check
    make data
    make train
    make preflight

Or run those stages sequentially with make all. The full training search can take considerably longer than the unit suite.

## DVC pipeline

The DVC graph defines four stages and their dependencies:

    acquire
      ├── eda
      └── prepare
            └── train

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

This opt-in test downloads the dataset, verifies its SHA256, runs DVC acquisition/EDA/preparation, performs the complete configured model-training search, verifies the generated training provenance, invokes preflight, and runs the available synthetic missingness and synthetic validation examples.

The regular CI workflow runs the read-only preflight after data preparation and confirms that the split evidence is readable without loading test data. The opt-in clean-checkout test is intentionally separate from make check: it is networked and computationally expensive. It does not invoke historical evidence-review scripts that pin specific archived workflow artifacts and source hashes (including the historical group-bootstrap, group-type challenge and real-data review runners). Those artifacts are not reproduced merely by running the current pipeline. The integration test also cannot test the pending final independent-validation or report-generation CLIs.

## DVC remote limitation

No DVC remote is configured for this repository. DVC can reproduce stages and store outputs in the local .dvc/cache, but a fresh machine cannot dvc pull generated data/model outputs until a project owner configures an approved remote and its access policy. Do not add credentials to dvc.yaml, Git, or this runbook. After a remote is configured by the repository owner, use dvc push to publish cache objects and dvc pull on another machine.

The raw workbook, prepared sidecars, models and generated reports are deliberately excluded from Git. Do not add them with git add -f.

## Serving and monitoring inputs

make serve uses the existing Account 1 docker-compose.yml and Dockerfile. Copy .env.example to .env, then configure the model and manifest paths and API settings according to docs/SERVING_HANDOFF.md. A successful Docker image build alone is not evidence of a ready model-backed service.

make monitor requires explicit MONITOR_REFERENCE and MONITOR_CURRENT paths. Both must follow docs/monitoring_input_contract.md; raw API prediction logs are not supported. Example:

    make monitor MONITOR_REFERENCE=data/reference/reference.parquet MONITOR_CURRENT=data/current/batch.parquet

A red alert is intentionally returned as a non-zero exit status by the monitoring runner. The default thresholds are provisional, and simulated monitoring reports must not be represented as live telemetry.

## Known handoff gates

- **Independent validation:** scripts/run_validation.py is currently a read-only preflight checker. It is not a full validation runner. The deeper historical evidence scripts require specific archived artifacts and do not constitute a portable clean-checkout CLI.
- **Final report:** no Account 3 final report-generation entry point is present on this branch. The report target remains blocked.
- **Final test:** this runbook never reads or evaluates the reserved test data for model performance, calibration, threshold selection or reporting.
- **Candidate status:** training all three candidates is not champion selection, approval or deployment authorization.
