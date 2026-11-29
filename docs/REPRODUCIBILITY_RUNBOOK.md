# CreditGuard reproducibility runbook

## Scope and status

This runbook describes the executable pipeline on the integrated release branch.
The current supported path is:

1. acquire the original UCI workbook and record byte-level SHA256 hashes;
2. generate EDA evidence;
3. prepare deterministic train/validation/test membership and row-keyed train/validation sidecars;
4. train the three configured candidate models and record output provenance;
5. run the existing read-only input-integrity preflight;
6. run separate local-input core independent-validation, conceptual-challenge and candidate/fairness stages when each owner-maintained CLI is integrated;
7. generate the evidence-driven governance report when its reviewed builder and current evidence contract are integrated.

The preflight is an input-integrity check only. Full validation is three separate stages: core performance/integrity validation, conceptual-soundness challenge, and candidate/fairness diagnostics. The core manifest-builder/runner and local conceptual-challenge CLI are now present on this assigned branch; both are wired to current DVC outputs and are awaiting exact-head CI verification. Candidate/fairness remains a separate component from PR #38 and is not part of this branch's base until release-owner integration. The orchestration checks each CLI's actual `--help` contract and fails before DVC execution when a local interface is missing or unsupported. The governance report CLI is still not ready: PR #43 uses a compressed-source wrapper and an archive-evidence CLI rather than the local evidence-directory/Markdown/PDF contract. `make all` exits non-zero until all validation stages and reporting genuinely execute.

No stage in this runbook authorizes final-test evaluation. Training uses the training partition for candidate search, exports raw validation predictions, and leaves test observations untouched. Synthetic validation and missingness runs are explicitly synthetic evidence, not substitutes for real-data independent validation.

## Supported environment

Use Python 3.11 and run commands from the repository root. A DVC installation is included in requirements-dev.txt.

    python -m venv .venv
    # macOS/Linux
    source .venv/bin/activate
    # Windows PowerShell
    # .venv\Scripts\Activate.ps1

    make install-dev

The install-dev target installs requirements-dev.txt, additionally installs requirements-validation.txt and requirements-reporting.txt when their respective owners supply them, installs the project in editable mode and checks dependency consistency. The repository-wide mypy src/ attempt found 71 existing typing errors across 14 domain source files outside this pipeline workstream. Those modules are not changed here; make typecheck validates the provenance wrapper and pipeline integration tests with imported domain modules treated as dependencies.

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
| make validate | Run the DVC core, conceptual-challenge and candidate/fairness stages; fail clearly until all three local owner CLIs are available |
| make report | Build Markdown/PDF from `reports/validation`; fail closed until the reviewed CLI matches the evidence-directory/output contract |
| make serve | Start the serving Docker Compose service; requires a configured .env and model artifacts |
| make monitor | Run the monitoring CLI against explicit governed reference/current CSV or Parquet batches |
| make integration | Networked clean-checkout test covering acquisition, data preparation, training, preflight and available synthetic assessment runners; runs automatically on this assigned PR branch and is manually dispatchable elsewhere |
| make all | Run check, data, train, preflight, validation and report; exits non-zero if validation or reporting is unavailable |

For the integrated path:

    make check
    make data
    make train
    make preflight

Run `make all` for the requested lifecycle. On this revision it intentionally exits non-zero after preflight because the independent-validation/challenge interfaces and report builder are not fully integrated. The full training search can take considerably longer than the unit suite.

## DVC pipeline

The DVC graph separates three local validation stages after model training and a final report stage. `validate-core` builds a hash-bound manifest from the three model artifacts/manifests, train/validation feature, label and duplicate-group sidecars, and registered criteria, then runs the independent validator. It deliberately does not depend on saved prediction parquet or sensitive-attribute sidecars. `validate-challenge` runs the conceptual-soundness CLI in local mode against the current DVC model directory and train/validation sidecars, with the training provenance file as a declared dependency. `validate-fairness` delegates to PR #38's candidate/fairness CLI in local mode and depends on validation predictions, CV metrics and sensitive-attribute sidecars. All three stages write beneath `reports/validation`; the report stage consumes that complete directory and requires a local CLI accepting `--evidence-dir`, `--output-md` and `--output-pdf`. The adapter only verifies CLI contracts, constructs arguments and propagates exit codes; it contains no validation methodology. Missing, pinned-only or incompatible owner interfaces fail closed.

    acquire
      ├── eda
      └── prepare
            └── train
                  ├── validate-core ──────┐
                  ├── validate-challenge ──┼── report
                  └── validate-fairness ───┘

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

The regular CI workflow runs the read-only preflight after data preparation and confirms that the split evidence is readable without loading test data. The clean-checkout integration remains separate from make check because it is networked and computationally expensive; it is automatically enabled on this assigned PR branch. It does not invoke historical evidence-review scripts that pin specific archived workflow artifacts and source hashes (including the historical group-bootstrap, group-type challenge and real-data review runners). Those artifacts are not reproduced merely by running the current pipeline. The clean-checkout training job does not run independent validation or report generation; those stages are run only when the respective local owner CLIs become available.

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
- **Candidate/fairness:** PR #38 has a local-input CLI and its current code branch is independently tested, but that PR remains unmerged and is not part of this checkout.
- **Final report:** the DVC report stage consumes the consolidated `reports/validation` directory and expects a reviewable CLI accepting `--evidence-dir`, `--output-md` and `--output-pdf`. PR #43's current builder wraps compressed source and uses a different evidence-archive CLI. It must be refactored into reviewable modules and regenerated from current verified inputs before the report target can safely execute.
- **Final test:** this runbook never reads or evaluates the reserved test data for model performance, calibration, threshold selection or reporting.
- **Candidate status:** training all three candidates is not champion selection, approval or deployment authorization.
