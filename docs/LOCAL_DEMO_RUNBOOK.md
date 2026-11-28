# CreditGuard local execution and demo runbook

**Status date: 28 November 2026**

This runbook separates commands by implementation branch. The workstream pull requests are not merged into main, so there is currently no single checkout that runs the complete data → training → calibration → serving → monitoring workflow. Do not copy model files or mark approval fields true to make a local service appear ready.

## 1. Prerequisites

- Python 3.11.
- Git.
- GitHub CLI (gh) authenticated to the repository for downloading workflow artifacts or dispatching the training workflow.
- Docker Engine with Docker Compose v2 for the container demo.
- A Bash shell (macOS/Linux, WSL or Git Bash) for the monitoring loop below. PowerShell equivalents are shown where useful.

Clone the repository and fetch the component branches:

~~~bash
git clone https://github.com/sharanyasharma8/CreditGuard.git
cd CreditGuard
git fetch origin
~~~

## 2. Reproduce the currently available main-branch foundation

The current `main` branch contains source acquisition, EDA and scaffold checks. It does not contain the later grouped preparation interface, candidate training, independent-validation implementation, serving API or monitoring runner.

From the repository root, create a Python 3.11 environment and install the shared development manifest:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m pip check
```

Windows PowerShell activation:

```powershell
.venv/Scripts/Activate.ps1
```

Run lint, tests, official source acquisition and EDA:

```bash
ruff check .
pytest -q
python scripts/download_data.py
python scripts/run_eda.py
jupyter nbconvert --to notebook --execute notebooks/01_eda.ipynb --output /tmp/01_eda.executed.ipynb --ExecutePreprocessor.timeout=300
```

**Single-command baseline verification** (after dependencies are installed):

```bash
python -m pip check && ruff check . && pytest -q && python scripts/download_data.py && python scripts/run_eda.py && jupyter nbconvert --to notebook --execute notebooks/01_eda.ipynb --output /tmp/01_eda.executed.ipynb --ExecutePreprocessor.timeout=300
```

This checks only the current checkout. It is not an integrated release test. Expected outputs are the unmodified source workbook under `data/raw`, a checksum manifest, EDA CSV tables under `reports/tables` and figures under `reports/figures`. Do not commit the raw workbook or generated data.

PR #16 standardizes general CI on `requirements-dev.txt`, runs `pip check`, and uploads resolved package, Python and platform metadata. Until PR #16 merges, the default branch still uses its earlier explicit scaffold dependency install. The manifest is not a fully hash-locked environment; use the CI dependency artifact to identify the versions resolved in a particular workflow run.

## 3. Generate preparation splits and validation sidecars

The data preparation implementation is on phase1/data-engineering (PR #7). Switch branches:

~~~bash
git switch --track origin/phase1/data-engineering
python -m pip install -r requirements-dev.txt
python scripts/download_data.py
python scripts/run_eda.py
PYTHONPATH=src python scripts/export_validation_sidecars.py
~~~

In PowerShell, set the source path before the export command:

~~~powershell
$env:PYTHONPATH = "src"
python scripts/export_validation_sidecars.py
~~~

The sidecar export calls the actual preparation interface and writes the configured grouped split evidence, training/validation sidecars and DQ-01 training-only evidence. Default split settings are 60/20/20 with seed 42. It writes under data/processed/validation_sidecars unless --output-dir is supplied. The script does not write a row-level test-label sidecar.

Do not interpret the output as “no test information was ever touched”: the full target column is used in split stratification, test features/sensitive attributes are present in the in-memory split object, and aggregate test class counts are recorded as split evidence. The intended boundary is that the model training and independent validation workflows do not use test outcomes for fitting, tuning, calibration, selection or performance evaluation.

The sidecar evidence artifact was produced by [run 46137103698](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46137103698) (artifact 15260436543, pinned to its recorded source revision). The current data branch head also passed [CI 46147611839](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46147611839), including lint, tests, acquisition, EDA, grouped split/sidecar export and notebook execution.

## 4. Reproduce candidate training evidence

The training implementation is on phase1/model-development (PR #5). Its scripts/train_models.py imports the development data interface from PR #7. Running that branch alone does not provide the full set of source files required by the script.

The canonical controlled training workflow resolves this by locally integrating the current data-engineering branch into the model-development checkout inside GitHub Actions. It then installs the development requirements, runs Ruff and pytest, downloads the UCI workbook and executes:

~~~bash
python scripts/train_models.py
~~~

The workflow is named Real-data model training and is defined in .github/workflows/real-data-model-training.yml on the model-development branch. The verified run was initiated from that workstream's pull-request workflow. It creates a local-only integration commit; it does not merge either feature branch or update either pull request. There is not yet a verified single-command local training procedure across these unmerged branches.

The designated evidence is [training run 46134589735](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46134589735), artifact 15260620104. Its paired clean-load/prediction-parity verification is [run 46135028121](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46135028121), artifact 15260038480. Do not substitute duplicate run 46135031900.

The verifier confirms that all three candidate pipelines load in isolated scoring processes and reproduce the saved 6,000-row validation predictions. It does not perform calibration, choose a champion or evaluate the test partition. Training CV metrics are in the training artifact's model comparison CSV; they are not final-test metrics or authorization.

There is not yet a supported, one-command local training workflow across the unmerged branches. Use the controlled GitHub Actions workflow as the reproducible training entry point until the data and training PRs have been integrated.

## 5. Reproduce the independent train/validation assessment

The independent assessment implementation is on phase2/validation-foundation (PR #11). This procedure downloads the exact workflow artifacts used by the checked-in assessment runner. It requires GitHub CLI authentication and the workflow artifacts to remain available under the repository's retention policy.

Switch branch and install the exact dependency versions used in the sidecar-assessment workflow:

~~~bash
git switch --track origin/phase2/validation-foundation
python -m pip install --upgrade pip
python -m pip install numpy==2.4.6 pandas==3.1.1 scikit-learn==1.9.1 joblib==1.6.0 xgboost==3.2.0 pyarrow==26.0.1 statsmodels==0.15.0 fairlearn==0.15.0
~~~

Download the designated controlled training bundle, data sidecars and clean-environment verifier:

~~~bash
gh run download 46134589735 --repo sharanyasharma8/CreditGuard --name creditguard-real-data-model-training --dir /tmp/creditguard-training-artifact
gh run download 46137103698 --repo sharanyasharma8/CreditGuard --name creditguard-data-eda --dir /tmp/creditguard-data-artifact
gh run download 46135028121 --repo sharanyasharma8/CreditGuard --name creditguard-clean-load-verification --dir /tmp/creditguard-clean-verification
~~~

Run the independent extension from the repository root:

~~~bash
PYTHONPATH=src python scripts/run_validation_sidecar_assessment.py --training-artifact-dir /tmp/creditguard-training-artifact --data-artifact-dir /tmp/creditguard-data-artifact --verification-artifact-dir /tmp/creditguard-clean-verification --output-dir /tmp/creditguard-independent-validation-extension --permutation-repeats 5 --random-seed 42
~~~

The runner checks the pinned training run, source revisions, artifact/manifest checksums, prediction Parquet hash, clean-environment verification, sidecar manifest, row-key alignment and feature order. It reproduces frozen validation predictions before running the added challenger, subgroup and feature diagnostics. It does not repeat the original raw validation performance review, calibrate, select a champion or open test outcomes.

The report that summarises completed work and blocked/not-run items is [INDEPENDENT_VALIDATION_ADDENDUM.md](https://github.com/sharanyasharma8/CreditGuard/blob/phase2/validation-foundation/reports/INDEPENDENT_VALIDATION_ADDENDUM.md). Current validation CI and the independent-validation test suite passed in [46148097026](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46148097026) and [46148097078](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46148097078), respectively. These are branch checks, not a release-level end-to-end test.

For clarity, the separate command below is only a checksum/lineage preflight:

~~~bash
PYTHONPATH=src python scripts/run_validation.py
~~~

It does not run the full independent validation report or model performance evaluation. The final-test eligibility option is also a read-only gate check; it does not consume authorization or score the test set. No final-test evaluation command is currently connected.

## 6. Calibration: do not bypass the approval gate

The calibration code is on phase1/calibration-selection (PR #4). The intended entry point is:

~~~bash
python scripts/run_calibration.py
~~~

**Do not expect this to perform a real calibration run in the current state.** It requires a supervisor-signed handoff at artifacts/handoff/training_handoff.json, an independently reviewed Ed25519 public key in config/trusted_supervisor_keys.json, and the protected CREDITGUARD_TRUST_STORE_SHA256 value matching the exact trusted-key file. The current trusted-key list is empty and the current preflight is unsigned and blocked. Real calibration is not authorized, serving is not approved, and no champion or operating threshold has been selected.

Do not insert a test key, edit a manifest to set serving_approved=true, sign a handoff on behalf of the supervisor, or use a synthetic test fixture as a substitute for approval. The [calibration handoff](https://github.com/sharanyasharma8/CreditGuard/blob/phase1/calibration-selection/docs/CALIBRATION_HANDOFF.md) lists the owner-controlled steps.

## 7. Local Docker demo: liveness only, readiness blocked by design

The serving API and Docker files are on phase2/serving-api (PR #10). The real calibration/serving approval gate is still closed. This demo builds and starts the container so you can inspect process liveness and fail-closed readiness. It is **not a scoring demo**.

Switch to the serving branch:

~~~bash
git switch --track origin/phase2/serving-api
~~~

Create a local environment file:

~~~bash
cp .env.example .env
~~~

On Windows PowerShell:

~~~powershell
Copy-Item .env.example .env
~~~

Edit .env and set a throwaway local API key:

~~~dotenv
API_KEY=local-demo-only-change-me
PORT=8080
~~~

Leave MODEL_NAME, model artifact paths, calibration paths and risk-band cut-offs empty. Do not set serving approval flags or copy unapproved artifacts into models/. If port 8080 is already in use, set PORT to another local port and use that port in the commands below.

Build and start:

~~~bash
docker compose up --build -d
~~~

Check liveness and readiness:

~~~bash
curl -i http://localhost:8080/health
curl -i http://localhost:8080/ready
docker compose logs api
~~~

Expected behavior:

- GET /health returns HTTP 200 with a status of ok. Liveness is independent of the model bundle.
- GET /ready returns HTTP 503 because no integrity-verified, explicitly approved model/calibration bundle is configured. This is the expected safe state, not a failed demo.
- The prediction endpoints are not usable without a loaded, approved bundle and configured API key. Do not treat the liveness demo as evidence of model scoring.

Stop the container:

~~~bash
docker compose down
~~~

To also delete the local named prediction-log volume created by Compose (destructive to those local demo logs):

~~~bash
docker compose down -v
~~~

The latest serving/Docker workflow [46147158469](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46147158469) passed API and artifact-integrity tests, Docker build, image measurement, liveness and the expected HTTP 503 readiness check. This is a runtime smoke of the safe not-ready state, not model scoring.

### Synthetic serving compatibility tests

The separate compatibility branch (phase2/calibration-serving-compat, PR #15) tests the portable calibration file contract with a temporary scikit-learn Pipeline(StandardScaler, LogisticRegression) and synthetic observations. It does not use the real UCI-trained candidate bundle.

~~~bash
git switch --track origin/phase2/calibration-serving-compat
python -m pip install -r requirements-serve.txt
python -m pip install pytest httpx==0.27.2 ruff==0.9.2
~~~

Set PYTHONPATH=src, then run:

~~~bash
ruff check src/serving tests/api
pytest -q tests/api
~~~

PowerShell environment setup:

~~~powershell
$env:PYTHONPATH = "src"
ruff check src/serving tests/api
pytest -q tests/api
~~~

The test fixture sets serving approval true only in a disposable temporary manifest to exercise the loader's approved success path. A separate assertion keeps the actual exported manifest's serving_approved=false behavior fail-closed. The test does not approve a real artifact.

## 8. Reproduce the six simulated monitoring scenarios

The monitoring implementation is on phase2/monitoring-repair (PR #12). It does not consume real customer traffic. The fallback scenario generator creates synthetic features and proxy probabilities; it does not call a trained CreditGuard model.

Switch branch and install the exact numerical/reporting dependencies used by the monitoring workflow:

~~~bash
git switch --track origin/phase2/monitoring-repair
python -m pip install numpy==1.26.4 pandas==2.2.3 scikit-learn==1.5.2 PyYAML==6.0.2 pyarrow==18.1.0 evidently==0.4.40 pytest ruff
~~~

Set PYTHONPATH and run lint/tests:

~~~bash
export PYTHONPATH=src
ruff check src/monitoring scripts/simulate_drift.py tests/unit/test_monitor_runner.py tests/unit/test_operational_psi.py tests/unit/test_simulation_scenarios.py
pytest -q tests/unit/test_operational_psi.py tests/unit/test_simulation_scenarios.py tests/unit/test_monitor_runner.py
~~~

Generate the deterministic reference and six current batches:

~~~bash
python scripts/simulate_drift.py --output-dir .artifacts/simulations --scenario all --rows 3000 --seed 42
~~~

Run each scenario and accept exit code 2 as the monitor's expected “red alert” result for selected synthetic cases:

~~~bash
set -e
for scenario in stable mild_shift strong_shift prior_shift pipeline_break delayed_labels; do
  set +e
  python -m monitoring.run_monitor --reference .artifacts/simulations/reference.parquet --current .artifacts/simulations/$scenario/current.parquet --output-dir .artifacts/monitoring/$scenario --thresholds config/monitoring_thresholds.yaml --scenario $scenario --simulated
  result=$?
  set -e
  if [ "$result" -ne 0 ] && [ "$result" -ne 2 ]; then
    echo "Unexpected monitor failure for $scenario: $result"
    exit "$result"
  fi
done
~~~

Expected fixture outcomes:

| Scenario | Expected behavior |
|---|---|
| stable | No amber/red alerts |
| mild_shift | LIMIT_BAL PSI amber; no red alerts |
| strong_shift | PAY_1 PSI and score PSI red |
| prior_shift | Labelled prevalence/score-gap alert |
| pipeline_break | Input-quality alert red |
| delayed_labels | Outcome metrics withheld until label-availability timestamps have elapsed |

The six-scenario workflow [46147289807](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46147289807) verifies that each scenario writes alerts.json, summary.json and an Evidently HTML report visibly marked simulated. Its provisional thresholds are documented in config/monitoring_thresholds.yaml and monitoring_plan.md. A red status is a simulated result, not a production incident.

The serving SQLite log is intentionally metadata-only and does not include the 21 feature values. The monitor rejects it as a feature source. A real monitoring feed would need a separate access-controlled feature-and-score export, an approved outcome-label join for delayed performance measures, and a governed subgroup data contract.

## 9. What this demo does not demonstrate

- No real Platt or isotonic calibration has been run.
- No empirically selected decision threshold or champion exists.
- No final-test performance has been calculated.
- No serving approval, production deployment, customer-data connection or production API traffic exists.
- Docker liveness does not imply readiness or score-serving capability.
- Synthetic serving compatibility fixtures do not stand in for trained candidate artifacts.
- Synthetic monitoring data and proxy scores do not demonstrate real population drift, model performance or operational stability.
- Monitoring thresholds are provisional, not approved limits.
- The historical Taiwan dataset does not support conclusions about current portfolios, other jurisdictions or any specific financial institution.

CreditGuard is not affiliated with American Express, uses no AmEx customer data and is not a production credit-decision system. Do not use it to make credit, lending or other customer-impacting decisions.


## 10. Release evidence and current limitations

The [weighted release scorecard](RELEASE_READINESS_SCORECARD.md) records the current verified engineering score and exact evidence for each area. It records 60/100, below the requested 90% gate. The [solo-project audit](SOLO_PROJECT_AUDIT.md) records the current-tree presentation cleanup and the historical workflow-authored report provenance.

There is no single integrated checkout at present. Do not bypass the calibration or final-test gate by editing manifests, fabricating a trusted key, copying synthetic fixtures into a real artifact directory, or changing approval markers. The only Docker demo documented here is liveness plus fail-closed readiness.

