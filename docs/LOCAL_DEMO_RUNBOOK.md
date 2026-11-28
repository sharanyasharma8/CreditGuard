# CreditGuard — Local Execution and Demo Runbook

**Status date:** 28 November 2026  
**Verified engineering score:** 45/100; see [release scorecard](RELEASE_READINESS_SCORECARD.md).

## 1. What is runnable today

The partial branch `release/creditguard-integrated` contains data preparation/sidecars and the monitoring prototype. `main` remains the acquisition/EDA foundation and original scaffold. The release branch still has placeholders for model training, calibration, independent validation and the serving app. There is no one-checkout full-stack demo.

PR #16 CI [46151521047](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46151521047) passed dependency installation, `pip check`, resolved environment capture, Ruff, applicable pytest, UCI acquisition, EDA, sidecar/DQ export, notebook execution and required artifact uploads. PR #16 is now merged; the post-merge release check [46154017681](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46154017681) is still running on the merge commit. This verifies the partial release components, not the missing model/calibration/validation/serving implementations.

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

## 7. Local Docker demo — disposable synthetic fixture

The FastAPI/Docker implementation is on PR #10, not the partial release branch; the partial release still has a placeholder `src/serving/app.py`. The Docker demo uses a **disposable synthetic pipeline** created by `tests/api/prepare_docker_demo.py`. It tests the HTTP/container contract; it is not a trained CreditGuard candidate, real calibration or owner approval.

Use a fresh clone or disposable worktree of the serving branch. The helper writes these exact paths under `models/` and will overwrite existing files with the same names, so do not run it in a working tree containing real model artifacts:

- `models/logistic_regression.joblib`
- `models/logistic_regression.manifest.json`
- `models/calibrated/logistic_regression_calibrator.json`
- `models/calibrated/logistic_regression_calibration_manifest.json`

Create the serving environment and synthetic request/model bundle:

```bash
git fetch origin
git switch --track origin/phase2/serving-api
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-serve.txt
python -m pip install httpx==0.27.2
mkdir -p .artifacts
python tests/api/prepare_docker_demo.py \
  --models-dir models \
  --env-file .env \
  --request-file .artifacts/docker-request.json
```

The fixture trains a small temporary Logistic Regression pipeline on generated data, writes manifests with `synthetic_demo_only=true`, and creates a disposable calibration manifest whose `serving_approved=true` exists only so the demo can exercise the successful HTTP prediction path. It writes a fake local API key and HMAC salt into `.env`; neither is a real credential. Do not copy any of these files into a real model/artifact directory or use this synthetic marker to authorize a real candidate.

Validate Compose and build/run the container:

```bash
docker compose config --quiet
docker compose build --pull
docker compose up -d
docker compose ps
curl --fail --silent --show-error http://localhost:18081/health
curl --fail --silent --show-error http://localhost:18081/ready
curl --fail --silent --show-error \
  -H "X-API-Key: creditguard-docker-smoke-only" \
  http://localhost:18081/v1/model/info
```

Exercise authentication and a prediction using the generated synthetic request:

```bash
# Missing key must be rejected with HTTP 401.
curl -i -H "Content-Type: application/json" \
  --data-binary @.artifacts/docker-request.json \
  http://localhost:18081/v1/predict

# The disposable synthetic fixture should return a prediction.
curl --fail --silent --show-error \
  -H "X-API-Key: creditguard-docker-smoke-only" \
  -H "Content-Type: application/json" \
  --data-binary @.artifacts/docker-request.json \
  http://localhost:18081/v1/predict
```

The workflow then submits 40 additional synthetic requests, verifies the SQLite prediction table contains metadata only (including no raw customer reference or input-feature JSON), and checks that the container runs as non-root UID 10001.

Finally, verify the security gate fails closed after withdrawing the *synthetic fixture's* approval. Do not change a real handoff or manifest:

```bash
python - <<'PY'
import json
from pathlib import Path

manifest = Path("models/calibrated/logistic_regression_calibration_manifest.json")
payload = json.loads(manifest.read_text(encoding="utf-8"))
payload["serving_approved"] = False
manifest.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PY
docker compose restart api
python - <<'PY'
import time
import urllib.request
from urllib.error import HTTPError

health = "http://localhost:18081/health"
ready = "http://localhost:18081/ready"
for _ in range(45):
    try:
        with urllib.request.urlopen(health, timeout=2) as response:
            assert response.status == 200
        try:
            urllib.request.urlopen(ready, timeout=2)
        except HTTPError as error:
            if error.code == 503:
                print("Readiness failed closed with HTTP 503.")
                break
            raise
    except OSError:
        # A transient connection reset can occur while the app restarts.
        pass
    time.sleep(1)
else:
    raise SystemExit("Readiness did not fail closed after approval withdrawal.")
PY
```

Clean all demo files and the container:

```bash
docker compose down -v --remove-orphans
rm -f .env
rm -f models/logistic_regression.joblib models/logistic_regression.manifest.json
rm -rf models/calibrated .artifacts
```

**Last fully passing synthetic demo:** PR #10 head `c1e49e6ce6856e86a35a4b72b40efd01c14137a8`; [serving validation 46153102387](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46153102387) passed API/unit tests (66 passed, 3 skipped), artifact compatibility (3 passed on excluded duplicate artifact 15260665457) and Docker Compose smoke. This validated health/readiness, authenticated synthetic prediction, repeated requests, non-root execution, metadata-only logging and fail-closed HTTP 503. It does not verify corrected artifact 15260620104 or real serving approval.

**Current PR #10 head is not green:** head `1ded23b5f05063dcfb94a0fee802df9a5258dce5` general CI [46154366190](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46154366190) fails because `requirements-dev.txt` resolves pandas 2.2.3 while the serving runtime manifest pins pandas 3.1.1. Serving tests [46154366206](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46154366206) report 67 passed, 3 failed, 3 skipped: two helper tests fail because the models directory is created before existing env/request conflicts are rejected; the compose-mount test uses a pre-existing staging directory which the helper now rejects. Do not call the current branch demo verified until these are fixed and rerun.

## 8. Feature/test matrix

| Feature | Present in partial release? | Evidence |
|---|---|---|
| UCI acquisition and EDA | Yes | PR #16 CI 46151521047 |
| Grouped preparation and train/validation sidecars | Yes | PR #16 CI 46151521047 |
| Model training | No; placeholder | Controlled specialist run only |
| Independent validation | No; placeholder | PR #11 has incorrect training run pin/current CI failure |
| Calibration | No; placeholder | Unsigned blocked preflight |
| FastAPI serving | No; placeholder in release branch | Separate PR #10 has passing API/unit and synthetic Docker smoke (46153102387); corrected UCI artifact serving is not verified |
| Serving-to-monitoring integration | No real release integration | Synthetic contract test passes within PR #10 API suite; no real governed monitoring feed is connected |
| Monitoring simulations | Yes | Specialist simulation run 46147289807; synthetic only |
| Docker liveness/readiness | No serving app in release | Synthetic PR #10 Docker smoke passed in 46153102387; the release branch remains a serving placeholder and no real-model API is approved |

## 9. Limitations and release status

No final-test evaluation, champion, real calibration, real serving approval or live monitoring feed exists. Full MLflow tracking-store replay is not verified because the SQLite records reference artifact directories not included in the bundle. A synthetic serving-to-monitoring contract test is included in the passing PR #10 API suite; no real operational feature/score feed is connected. The UCI dataset does not support a genuine out-of-time split.

The [weighted scorecard](RELEASE_READINESS_SCORECARD.md) records 45/100. The [solo-project audit](SOLO_PROJECT_AUDIT.md) describes current-tree presentation cleanup and historical workflow-authorship provenance.
