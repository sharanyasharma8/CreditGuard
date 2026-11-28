# CreditGuard local-first pipeline execution contract

**Status:** Account 1 integration contract for Accounts 2, 3, 4, 5 and 6  
**Purpose:** Enable a clean checkout to reproduce the project without depending on historical GitHub Actions artifact downloads.  
**Boundary:** Pre-test development and validation only. This contract does not authorise final-test access, lending approval, a production champion or a Render deployment.

## 1. Design decision

CreditGuard has two legitimate execution modes. They must not be conflated.

1. **Local reproducibility mode** is the normal clean-clone pipeline. Data preparation writes local split/sidecar files; training writes local fitted candidates and validation predictions; independent validators consume those local files; the report builder consumes their machine-readable evidence.
2. **Frozen evidence mode** reproduces a previously controlled GitHub Actions run using its pinned run/artifact IDs, archive digest and frozen provenance. Existing runners such as scripts/run_real_data_validation_review.py and current PR #38 may use this mode.

A frozen-artifact runner is not a substitute for a clean-clone pipeline. Local reproducibility must not rewrite a frozen run's historical identity or claim that a locally generated run came from a GitHub Actions artifact.

## 2. Interfaces already present on the release branch

### Data acquisition and preparation

~~~bash
python scripts/download_data.py
python scripts/run_eda.py
PYTHONPATH=src python scripts/export_validation_sidecars.py
~~~

Expected outputs include:
- Raw source: data/raw/default of credit card clients.xls and data/raw/dataset_manifest.json.
- Split evidence: data/processed/split_manifest.json, split_indices.csv, split_summary.csv and validation_labels.csv.
- Train/validation sidecars and validation_sidecar_manifest.json under data/processed/validation_sidecars/.
- EDA figures/tables under reports/figures/ and reports/tables/.
- Test-side feature/label/sensitive/prediction sidecars must not be exported.

### Model development

~~~bash
python scripts/train_models.py
~~~

The current trainer writes the three fitted candidate pipelines and manifests under models/, validation predictions under data/processed/validation_predictions.parquet, and the CV comparison under reports/tables/model_cv_comparison.csv. Each candidate manifest binds its artifact hash, feature schema, runtime and split provenance and declares test_data_accessed=false.

This is a real local stage. It does not need to download an old training artifact from GitHub Actions. The frozen controlled training artifact remains separately available as audit evidence.

### Existing validation preflight (not full validation)

~~~bash
PYTHONPATH=src python scripts/run_validation.py
~~~

This command is explicitly **preflight-only**. It checks available split and model-artifact integrity. It must not be presented as the full performance, calibration, fairness, conceptual-soundness or effective-challenge assessment.

### Frozen evidence-only runner

~~~bash
PYTHONPATH=src python scripts/run_real_data_validation_review.py \
  --artifact-dir <verified-extracted-training-artifact> \
  --output-dir reports/frozen-validation-review
~~~

This runner has frozen expectations for a particular controlled artifact and run identity. It is retained for historical verification. It is not the CLI for a newly trained local run.

## 3. Local validation CLI contracts to be delivered by the analytical owners

The following are required interfaces, not claims that the commands already exist. Each owner must implement them against local files created by Section 2, while retaining frozen-evidence verification where required.

### Account 2 — core independent performance, calibration and integrity

Required command:

~~~bash
PYTHONPATH=src python scripts/run_core_validation.py \
  --project-root . \
  --output-dir reports/validation/core \
  --input-mode local
~~~

Required local inputs:
- data/raw/dataset_manifest.json, split manifest and split-index metadata.
- Model pipelines and per-model manifests in models/.
- data/processed/validation_predictions.parquet and canonical validation labels.
- Train/validation sidecars and their manifest.

The runner must verify file hashes, row-key membership/order, feature schema, candidate coverage, model-manifest hashes and split hashes before scoring or analysis. It may read training and validation features/labels as required; it must not open test features, test labels, test predictions or test metrics. It must not import development preprocessing as independent validation logic.

Required outputs under reports/validation/core/:
- summary.json, provenance.json and findings.csv.
- Machine-readable performance, baseline, confidence-interval, calibration, reliability and decile tables.
- Plots referenced by the generated summary.

Non-zero exit on missing/mismatched provenance, failed checks or incomplete required evidence. Frozen GitHub artifact IDs/run metadata must be optional audit fields in local mode, not mandatory inputs.

### Account 4 — conceptual soundness, sensitivity and effective challenge

Required command:

~~~bash
PYTHONPATH=src python scripts/run_conceptual_challenge.py \
  --project-root . \
  --output-dir reports/validation/conceptual_challenge \
  --input-mode local
~~~

It must consume local train/validation sidecars and fitted local model artifacts with independently verified provenance. It must not consume final-test data or depend on a cached GitHub Actions ZIP. It owns evidence for feature/directional challenges, explainability, ablation, sensitivity and independent challenger work.

Required outputs: summary.json, provenance.json, findings.csv, result tables and plots under the declared output directory.

### Account 5 — candidate selection and fairness

Existing PR #38 is the frozen-artifact integration path. Its current script pins controlled run/artifact IDs and checksums; do not remove that frozen-evidence verification.

Required additional local command:

~~~bash
PYTHONPATH=src python scripts/run_model_decision_diagnostics.py \
  --project-root . \
  --output-dir reports/validation/fairness \
  --input-mode local
~~~

Local mode must consume locally generated candidate manifests/CV table/validation predictions, config/validation_criteria.yaml, and validated train/validation sidecars. It must derive candidate disposition and fairness outputs from those local inputs; it must not assert frozen artifact IDs or hashes for a newly trained run.

Preserve the convergence guard, registered AUC tolerance and simplicity order. Keep AGE ablation in this workstream. Do not inspect final-test outcomes, recommend an operating threshold or claim fairness certification.

Required outputs: summary.json, provenance.json, findings.csv, candidate comparison, full subgroup/gap/uncertainty tables, AGE-ablation evidence and figures.

## 4. Account 3 — report builder interface

Required command:

~~~bash
python scripts/build_validation_report.py \
  --evidence-dir reports/validation \
  --output-md reports/validation_report.md \
  --output-pdf reports/validation_report.pdf
~~~

The builder consumes Account 2, 4 and 5 evidence contracts plus data-quality/missingness and monitoring evidence. It must not manually retype or invent metrics. It must fail closed if required summaries, provenance, findings, tables or figures are missing or refer to a different dataset/model run.

It generates Markdown and PDF with executive verdict, evidence-linked findings/severity, remediation, assumptions, limitations and intended/prohibited use. It must not imply lending approval, a production champion, calibrator, threshold, fairness certification or regulatory compliance without the required evidence and authorisation.

Report metadata must identify the local run commit and all source-evidence hashes.

## 5. Account 6 — pipeline orchestration

Once the local CLI contracts above exist, Account 6 should implement:

- make data: the three existing acquisition, EDA and sidecar commands.
- make train: the existing scripts/train_models.py.
- make preflight: the existing scripts/run_validation.py; label its output as integrity preflight only.
- make validate: Account 2, Account 4 and Account 5 local validation CLIs.
- make report: Account 3 report-builder CLI.
- make test, make lint and make check: actual test, Ruff and configured type-check commands.
- make monitor-demo: deterministic synthetic monitoring scenarios, always marked simulated.
- make docker-demo: existing disposable synthetic Docker demo; it must not toggle serving approval on a real artifact.
- make all: data → train → preflight → full validation → report → integrated quality gates. It must not access final-test outcomes or deploy to Render.

The default make all must use local inputs from a clean clone. It must not silently fall back to a GitHub Actions artifact. If a required analytical CLI is not yet merged, the target must stop with a clear message identifying the missing owner interface; it must never count preflight or a placeholder report as full validation/reporting.

## 6. DVC stages

DVC must wrap the same actual commands, not a second implementation:

| Stage | Command/interface | Primary outputs |
|---|---|---|
| acquire | scripts/download_data.py | Raw workbook, dataset manifest |
| prepare | scripts/run_eda.py and scripts/export_validation_sidecars.py | EDA, split manifest/index, validation labels, train/validation sidecars |
| train | scripts/train_models.py | Three fitted models/manifests, validation predictions, CV table |
| validate-core | Account 2 local CLI | reports/validation/core/ |
| validate-challenge | Account 4 local CLI | reports/validation/conceptual_challenge/ |
| validate-fairness | Account 5 local CLI | reports/validation/fairness/ |
| report | Account 3 report-builder CLI | Validation Markdown/PDF |
| monitor-demo | Existing deterministic simulator/monitor runner | Simulated alerts, summary and HTML reports |

DVC dependencies and outputs must reflect actual file inputs/outputs. Model artifacts and datasets stay outside Git; a configured DVC remote is optional owner/platform setup and must be documented. A local DVC run must work without a remote.

## 7. Provenance rules for local mode

Local execution must write a distinct, honest provenance record; do not forge or reuse a GitHub Actions run ID.

For every stage, record:
- execution_mode=local and exact Git commit (or unavailable if no Git metadata exists).
- Command/entry point, UTC start/end, Python and relevant package versions.
- Input relative paths and SHA256 digests.
- Output relative paths and SHA256 digests.
- Dataset, training split and validation split membership hashes.
- Explicit data-access declaration and output scope.

Each analytical owner declares and tests exactly which data their runner reads. Account 6 may record observed checksums and process outcomes, but must not assert an analytical script did not read test data unless the owner implementation makes that statement and tests it.

Frozen-evidence mode retains original artifact run IDs and pinned archive hashes without modification.

## 8. Dependency order and integration gate

The make all pipeline can only become green after:
1. Account 5's PR #38 is integrated and local mode is added.
2. Account 2 publishes the local core-validation CLI.
3. Account 4 publishes the local conceptual-challenge CLI.
4. Account 3 publishes the report-builder CLI and evidence schema.
5. Account 6 wires those exact interfaces into Makefile, DVC and CI.

Account 6 must not implement substitute analytics or reporting logic to work around these dependencies. Account 1 integrates the interfaces, resolves collisions and signs off the final release workflow.

## 9. Acceptance tests for Account 6

- A clean clone with the documented Python environment can run make data and make train without GitHub Actions artifacts.
- make preflight explicitly labels itself as preflight, not full validation.
- make validate invokes all three owner-maintained local validation CLIs and verifies required outputs/provenance.
- make report generates both report formats from those outputs and rejects missing/stale/mismatched evidence.
- make all succeeds only when every mandatory stage and CI gate genuinely succeeds.
- DVC reproduces the same commands and outputs; no remote is required for a local run.
- No final-test features, labels, scores, predictions or metrics are opened.
- No frozen workflow artifact is required for local mode; no historical evidence is rewritten as local evidence.
