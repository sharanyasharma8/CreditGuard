# CreditGuard — Local Execution and Demo Runbook

**Status date:** 28 November 2026  
**Verified engineering score:** 44/100; see [release scorecard](RELEASE_READINESS_SCORECARD.md).

## 1. What is runnable today

The partial branch `release/creditguard-integrated` contains data preparation/sidecars and the monitoring prototype. `main` remains the acquisition/EDA foundation and original scaffold. The release branch still has placeholders for model training, calibration, independent validation and the serving app. There is no one-checkout full-stack demo.

PR #16 CI [46151521047](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46151521047) passed dependency installation, `pip check`, resolved environment capture, Ruff, full applicable pytest, UCI acquisition, EDA, sidecar/DQ export, notebook execution and required artifact uploads. This tests the partial release code, not the missing application modules.

## 2. Environment setup

For the full manifest comparison, trigger matrix and artifact-retention policy, see [ENVIRONMENT_AND_CI_MATRIX.md](ENVIRONMENT_AND_CI_MATRIX.md).

Python 3.11 is the target. Clone and create an isolated environment:

```bash
git clone https://github.com/sharanyasharma8/CreditGuard.git
cd CreditGuard
git fetch origin
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

On Windows PowerShell use `.venv\Scripts\Activate.ps1`.

Install the development environment from PR #16 until it is merged into the release branch:

```bash
git fetch origin
git switch --track origin/ci/release-readiness-audit
python -m pip install -r requirements-dev.txt
python -m pip check
```

The manifest extends the serving/runtime requirements and declares direct test dependencies, PyYAML and pandas 2.2.3. It is not a hash-locked environment. CI uploads `pip freeze --all` plus Python/pip/platform metadata for the exact workflow resolution.

## 3. Run data preparation on the partial release branch

```bash
git fetch origin
git switch --track origin/release/creditguard-integrated
python -m pip install -r requirements-dev.txt
python -m pip check
ruff check .
pytest -q
python scripts/download_data.py
python scripts/run_eda.py
python scripts/export_validation_sidecars.py
jupyter nbconvert --to notebook --execute notebooks/01_eda.ipynb --output /tmp/01_eda.executed.ipynb --ExecutePreprocessor.timeout=300
```

The exporter prepares grouped splits, row-keyed train/validation features/labels/sensitive attributes and duplicate-group sidecars plus DQ-01 evidence. It does not export row-level test target files. The preparation process uses the complete target series for stratification and materialises test features/sensitive attributes in memory; downstream model training did not use test outcomes for fitting/search/calibration/selection/evaluation.

**Single-command applicable check** (after dependencies are installed):

```bash
python -m pip check && ruff check . && pytest -q && python scripts/download_data.py && python scripts/run_eda.py && python scripts/export_validation_sidecars.py && jupyter nbconvert --to notebook --execute notebooks/01_eda.ipynb --output /tmp/01_eda.executed.ipynb --ExecutePreprocessor.timeout=300
```

The UCI workbook and generated reports/processed data are intentionally not committed.

## 4. Run monitoring simulations

Monitoring is on the partial release branch. Its fallback generator makes synthetic features and proxy probabilities, not trained-model scores.

```bash
python scripts/simulate_drift.py --output-dir .artifacts/simulations --scenario all --rows 3000 --seed 42
```

Run the generated scenarios:

```bash
set -e
for scenario in stable mild_shift strong_shift prior_shift pipeline_break delayed_labels; do
  set +e
  python -m monitoring.run_monitor \
    --reference .artifacts/simulations/reference.parquet \
    --current .artifacts/simulations/$scenario/current.parquet \
    --output-dir .artifacts/monitoring/$scenario \
    --thresholds config/monitoring_thresholds.yaml \
    --scenario $scenario --simulated
  result=$?
  set -e
  if [ "$result" -ne 0 ] && [ "$result" -ne 2 ]; then
    echo "Unexpected monitor failure for $scenario: $result"
    exit "$result"
  fi
done
```

Exit code 2 represents an expected simulated red alert. All other non-zero codes are failures. Reports are simulation output, not real monitoring incidents, live alerts or model-generated scores.

## 5. Training and independent-validation evidence

The training implementation is still on PR #5, not in the partial release branch. The designated controlled real-data run is [46134589735](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46134589735), artifact 15260620104; paired clean-process model loading and prediction parity is [46135028121](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46135028121), artifact 15260038480.

These verify standalone model files and validation prediction reproduction; they do not verify full MLflow tracking-store replay, calibration, champion selection or serving approval. See the [training artifact review](https://github.com/sharanyasharma8/CreditGuard/blob/review/training-artifact-assessment/reports/training_artifact_review.md).

Independent validation remains on PR #11. Its current head passed general CI [46152309313](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46152309313) and independent validation tests [46152309302](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46152309302). However, the workflow source still pins duplicate run 46135031900/artifact 15260665457 rather than corrected run 46134589735/artifact 15260620104, so real-artifact validation against the designated bundle is not verified. Do not treat the sidecar workflow as corrected-artifact evidence until the pin and matching split hashes are fixed and a current-head assessment passes. Final-test evaluation is not authorized.

## 6. Calibration gate — do not bypass

Calibration implementation remains on PR #4. Real execution requires an independently reviewed Ed25519 public key, a supervisor-signed `artifacts/handoff/training_handoff.json`, and protected `CREDITGUARD_TRUST_STORE_SHA256` matching the approved trust-store file.

The current preflight is unsigned and `preflight_blocked`; the trust store is empty; `real_calibration_authorized=false` and `serving_approved=false`. No real calibrator, threshold or champion exists. Do not create a test key, edit approval markers or sign on behalf of a supervisor.

## 7. Docker demo — latest serving branch is not currently verified

The FastAPI/Docker implementation remains on PR #10; the partial release branch still has a placeholder `src/serving/app.py`. On PR #10 head `5ff8e62b66af876454c136e037d316992f0f1d34`, API lint/unit tests passed and the artifact-parity job passed only against excluded duplicate artifact 15260665457. Docker validation [46152637186](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46152637186) is still running. The preceding head's container reset `/health` after a successful image build (616 MiB); the updated workflow now prints Compose logs on failure. Do not call the Docker demo verified until the new run is green. Historical run [46147158469](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46147158469) only passed liveness and expected HTTP 503 readiness.

The configured synthetic Docker demo commands are below. They are not current-head verification while run 46152637186 is pending; the run must finish all HTTP health/readiness/authenticated prediction and container checks:

```bash
git fetch origin
git switch --track origin/phase2/serving-api
python -m pip install -r requirements-serve.txt
cp .env.example .env
```

Set a throwaway local API key and `PORT=8080` in `.env`. Leave model name, artifact/calibration paths and risk-band cut-offs empty. Then:

```bash
docker compose up --build -d
curl -i http://localhost:8080/health
curl -i http://localhost:8080/ready
docker compose logs api
docker compose down
```

Expected *safe-state* response after the container starts: `/health` HTTP 200; `/ready` HTTP 503 because no approved, integrity-verified model/calibrator bundle is configured. This is not scoring and does not constitute serving approval.

## 8. Feature/test matrix

| Feature | Present in partial release? | Evidence |
|---|---|---|
| UCI acquisition and EDA | Yes | PR #16 CI 46151521047 |
| Grouped preparation and train/validation sidecars | Yes | PR #16 CI 46151521047 |
| Model training | No; placeholder | Controlled specialist run only |
| Independent validation | No; placeholder | PR #11 has incorrect training run pin/current CI failure |
| Calibration | No; placeholder | Unsigned blocked preflight |
| FastAPI serving | No; placeholder | PR #10 current head has no completed green checks |
| Serving-to-monitoring integration | No | Test exists on PR #10 but has not passed CI |
| Monitoring simulations | Yes | Specialist simulation run 46147289807; synthetic only |
| Docker liveness/readiness | No serving app in release | Older PR #10 smoke only; rerun required |

## 9. Limitations and release status

No final-test evaluation, champion, real calibration, real serving approval or live monitoring feed exists. Full MLflow tracking-store replay is not verified because the SQLite records reference artifact directories not included in the bundle. The API branch's serving-to-monitoring test is not CI-verified. The UCI dataset does not support a genuine out-of-time split.

The [weighted scorecard](RELEASE_READINESS_SCORECARD.md) records 44/100. The [solo-project audit](SOLO_PROJECT_AUDIT.md) describes current-tree presentation cleanup and historical workflow-authorship provenance.
