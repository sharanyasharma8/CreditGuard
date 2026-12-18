# CreditGuard — Local Execution and Demo Runbook

Status date: 28 November 2026  
Verified engineering score: 50/100; see release scorecard (Link: https://github.com/sharanyasharma8/CreditGuard/blob/main/docs/RELEASE_READINESS_SCORECARD.md).

## 1. What is runnable today

The partial branch `release/creditguard-integrated` contains data preparation/sidecars and the monitoring prototype. `main` remains the acquisition/EDA foundation and original scaffold. The release branch still has placeholders for model training, calibration, independent validation and the serving app. There is no one-checkout full-stack demo.

PR #16 is merged into `release/creditguard-integrated`. PR CI 46151521047 (Link: https://github.com/sharanyasharma8/CreditGuard/actions/runs/46151521047) and post-merge release CI 46154681904 (Link: https://github.com/sharanyasharma8/CreditGuard/actions/runs/46154681904) passed. The post-merge run verifies the partial release, not the missing model/calibration/validation/serving implementations. This verifies the partial release components, not the missing model/calibration/validation/serving implementations.

## 2. Environment setup

For the full manifest comparison, trigger matrix and artifact-retention policy, see ENVIRONMENT_AND_CI_MATRIX.md (Link: https://github.com/sharanyasharma8/CreditGuard/blob/main/docs/ENVIRONMENT_AND_CI_MATRIX.md).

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

PR #16 has been merged into the partial release branch; install its shared development environment directly from the release checkout:

```bash
git fetch origin
git switch --track origin/release/creditguard-integrated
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

Single-command applicable check (after dependencies are installed):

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

The training implementation is still on PR #5, not in the partial release branch. The designated controlled real-data run is 46134589735 (Link: https://github.com/sharanyasharma8/CreditGuard/actions/runs/46134589735), artifact 15260620104; paired clean-process model loading and prediction parity is 46135028121 (Link: https://github.com/sharanyasharma8/CreditGuard/actions/runs/46135028121), artifact 15260038480.

These verify standalone model files and validation prediction reproduction; they do not verify full MLflow tracking-store replay, calibration, champion selection or serving approval. See the training artifact review (Link: https://github.com/sharanyasharma8/CreditGuard/blob/review/training-artifact-assessment/reports/training_artifact_review.md).

Independent validation remains on PR #11 at head `980e42b14894cf2c2fa2092451f86cb4bbeea84d`; no current-head CI result is recorded. The workflow source still pins duplicate run 46135031900/artifact 15260665457 rather than corrected run 46134589735/artifact 15260620104, so real-artifact validation against the designated bundle is not verified. Do not treat the sidecar workflow as corrected-artifact evidence until the pin and matching split hashes are fixed and a current-head assessment passes. Final-test evaluation is not authorized.

## 6. Calibration gate — do not bypass

Calibration implementation remains on PR #4. Real execution requires an independently reviewed Ed25519 public key, a supervisor-signed `artifacts/handoff/training_handoff.json`, and protected `CREDITGUARD_TRUST_STORE_SHA256` matching the approved trust-store file.

The current preflight is unsigned and `preflight_blocked`; the trust store is empty; `real_calibration_authorized=false` and `serving_approved=false`. No real calibrator, threshold or champion exists. Do not create a test key, edit approval markers or sign on behalf of a supervisor.

## 7. Local Docker demo — disposable synthetic fixture

The FastAPI/Docker implementation is on PR #10; the partial release branch still has a placeholder `src/serving/app.py`. The Docker demo uses a disposable synthetic pipeline created by `tests/api/prepare_docker_demo.py`. It tests the HTTP/container contract; it is not a trained CreditGuard candidate, real calibration or owner approval.

Use a fresh clone or disposable worktree of the serving branch. The helper refuses to overwrite an existing environment file, request file or non-empty model staging directory. It writes only below `.artifacts/docker-demo/`:

- `.artifacts/docker-demo/models/logistic_regression.joblib`
- `.artifacts/docker-demo/models/logistic_regression.manifest.json`
- `.artifacts/docker-demo/models/calibrated/logistic_regression_calibrator.json`
- `.artifacts/docker-demo/models/calibrated/logistic_regression_calibration_manifest.json`
- `.artifacts/docker-demo/demo.env`
- `.artifacts/docker-demo/request.json`

Prepare the throwaway fixture:

```bash
git fetch origin
git switch --track origin/phase2/serving-api
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-serve.txt
python -m pip install httpx==0.27.2
python tests/api/prepare_docker_demo.py \
  --models-dir .artifacts/docker-demo/models \
  --env-file .artifacts/docker-demo/demo.env \
  --request-file .artifacts/docker-demo/request.json
```

The helper trains a small temporary Logistic Regression pipeline on generated data and writes manifests labelled `synthetic_demo_only=true`. The synthetic calibration manifest sets `serving_approved=true` only to exercise the prediction success path. The generated API key and HMAC salt are fake local values; they are not credentials or authorization for a real candidate.

Validate Compose and build/run the container:

```bash
docker compose --env-file .artifacts/docker-demo/demo.env config --quiet
docker compose --env-file .artifacts/docker-demo/demo.env build --pull
docker compose --env-file .artifacts/docker-demo/demo.env up -d
docker compose --env-file .artifacts/docker-demo/demo.env ps
curl --fail --silent --show-error http://localhost:18081/health
curl --fail --silent --show-error http://localhost:18081/ready
curl --fail --silent --show-error \
  -H "X-API-Key: creditguard-docker-smoke-only" \
  http://localhost:18081/v1/model/info
```

Authentication and synthetic prediction:

```bash
# Missing key must return HTTP 401.
curl -i -H "Content-Type: application/json" \
  --data-binary @.artifacts/docker-demo/request.json \
  http://localhost:18081/v1/predict

# The synthetic fixture should return a prediction.
curl --fail --silent --show-error \
  -H "X-API-Key: creditguard-docker-smoke-only" \
  -H "Content-Type: application/json" \
  --data-binary @.artifacts/docker-demo/request.json \
  http://localhost:18081/v1/predict
```

The CI smoke adds 40 prediction requests after the first five warm-up requests, verifies metadata-only SQLite logging, checks that the container runs as non-root UID 10001, and records image/latency metrics.

To verify fail-closed behavior, withdraw the approval marker from this synthetic-only manifest and restart Compose:

```bash
python - <<'PY'
import json
from pathlib import Path

manifest = Path(
    ".artifacts/docker-demo/models/calibrated/"
    "logistic_regression_calibration_manifest.json"
)
payload = json.loads(manifest.read_text(encoding="utf-8"))
payload["serving_approved"] = False
manifest.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PY
docker compose --env-file .artifacts/docker-demo/demo.env restart api
```

Poll until liveness returns HTTP 200 and readiness returns HTTP 503. A transient connection reset during restart is expected, so the poll must retry on `OSError`. Do not change a real handoff or manifest.

Clean up:

```bash
docker compose --env-file .artifacts/docker-demo/demo.env down -v --remove-orphans
rm -rf .artifacts/docker-demo
```

Latest verified serving evidence: PR #10 head `ebcacb998f437b54d093a2f120958e077f91be2a`; general CI 46155570850 (Link: https://github.com/sharanyasharma8/CreditGuard/actions/runs/46155570850), serving validation 46155570691 (Link: https://github.com/sharanyasharma8/CreditGuard/actions/runs/46155570691). The API job reported 71 passed, 3 skipped. The corrected-artifact job verified archive SHA256 `8c55a6120edb20ba06135f20638a72c38d00097556d7d33601daa3e2d4074449`, loaded all three real candidate pipelines and checked API/offline probability parity at 1e-9 using new synthetic requests (3 passed). The real-artifact test uses an ephemeral identity-calibration fixture, not a real approved calibrator. Docker Compose smoke passed separately on a disposable synthetic model: health/readiness, authenticated prediction, 40 measured synthetic requests, UID 10001, metadata-only SQLite logging (46 rows), and HTTP 503 after withdrawing synthetic approval. The image measured 616 MiB; that run's latency was mean 2.59 ms, p50 2.46 ms and p95 3.09 ms in GitHub Actions. These are synthetic demo measurements, not production latency or real-model performance.

## 8. Feature/test matrix

| Feature | Present in partial release? | Evidence |
|---|---|---|
| UCI acquisition and EDA | Yes | PR #16 CI 46151521047 |
| Grouped preparation and train/validation sidecars | Yes | PR #16 CI 46151521047 |
| Model training | No; placeholder | Controlled specialist run only |
| Independent validation | No; placeholder | PR #11 head 980e42 has no current-head CI result and still has incorrect training run pin |
| Calibration | No; placeholder | Unsigned blocked preflight |
| FastAPI serving | No; placeholder in release branch | Separate PR #10 head ebcacb passed API tests, corrected real-pipeline API parity (3 passed) and synthetic Docker smoke in 46155570691; no integrated release app or real approved calibration |
| Serving-to-monitoring integration | No real release integration | Synthetic contract test passes within PR #10 API suite; no real governed monitoring feed is connected |
| Monitoring simulations | Yes | Specialist simulation run 46147289807; synthetic only |
| Docker liveness/readiness | No serving app in release | Synthetic PR #10 Docker smoke passed in 46153102387; the release branch remains a serving placeholder and no real-model API is approved |

## 9. Limitations and release status

The item-by-item integration and approval state is maintained in the final release checklist (Link: https://github.com/sharanyasharma8/CreditGuard/blob/main/docs/RELEASE_CHECKLIST.md).

No final-test evaluation, champion, real calibration, real serving approval or live monitoring feed exists. Full MLflow tracking-store replay is not verified because the SQLite records reference artifact directories not included in the bundle. A synthetic serving-to-monitoring contract test is included in the passing PR #10 API suite; no real operational feature/score feed is connected. The UCI dataset does not support a genuine out-of-time split.

The weighted scorecard (Link: https://github.com/sharanyasharma8/CreditGuard/blob/main/docs/RELEASE_READINESS_SCORECARD.md) records 50/100. The final release checklist (Link: https://github.com/sharanyasharma8/CreditGuard/blob/main/docs/RELEASE_CHECKLIST.md) lists the remaining integration and approval gates. The solo-project audit (Link: https://github.com/sharanyasharma8/CreditGuard/blob/main/docs/SOLO_PROJECT_AUDIT.md) describes current-tree presentation cleanup and historical workflow-authorship provenance.
