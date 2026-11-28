# Render deployment and operating guide

## Deployment topology

The Render Blueprint in `render.yaml` defines two separate resources:

- **`creditguard-api`** — Docker-based FastAPI web service. Its health check is `/health`; API docs are at `/docs`.
- **`creditguard-project`** — static project overview. It links to the source repository, API and validation/governance documents.

The API uses the existing serving image and pinned `requirements-serve.txt`. Render supplies `PORT`; the Docker command binds Uvicorn to `0.0.0.0:$PORT`. The Blueprint selects the Singapore region and Render's free web-service plan to avoid creating paid resources without the owner's explicit decision.

The API auto-deploy is disabled and is triggered by the GitHub Actions deployment workflow. The static site deploys after linked-branch checks pass.

## Important: deployment and model readiness are different states

The API can deploy successfully while `/ready` returns HTTP 503. That is intentional. Liveness and API documentation can be inspected, but prediction routes remain unavailable until all of the following are configured and pass the existing loader checks:

- One explicitly reviewed model candidate and its fitted scikit-learn pipeline.
- Its model manifest and matching SHA256 digest.
- A portable calibration artifact and calibration manifest.
- A calibration manifest that records the actual owner-approved `serving_approved: true`.
- A selected threshold recorded in the approved calibration manifest.
- Owner-reviewed risk-band cut-offs.

Account 5's Random Forest development-candidate result is not, by itself, production-champion or serving approval. Raw calibration slope/intercept diagnostics are not a fitted calibrator. Do not create an identity calibrator, change an approval marker, or invent a threshold solely to make Render report ready.

## Model bundle handoff

Model binaries are not committed to Git or copied into the Docker image. The Docker entrypoint runs `scripts/bootstrap_render_model.py` before starting Uvicorn.

After an owner has approved a specific model/calibration pair, package exactly these paths into a ZIP from the repository root:

```text
models/
  random_forest.joblib
  random_forest.manifest.json
  calibrated/
    random_forest_calibrator.json
    random_forest_calibration_manifest.json
```

The ZIP must contain the four files at those exact paths. Upload it to a private HTTPS object location that the Render service can read. Configure these Render environment variables:

| Variable | Purpose |
|---|---|
| `MODEL_NAME` | Explicit selected candidate, for example `random_forest` |
| `MODEL_BUNDLE_URL` | Private HTTPS URL for the ZIP; treat as a secret |
| `MODEL_BUNDLE_SHA256` | SHA256 of the ZIP archive |
| `RISK_BAND_LOW_MAX` | Owner-reviewed lower risk-band boundary |
| `RISK_BAND_MEDIUM_MAX` | Owner-reviewed upper risk-band boundary |
| `RISK_BAND_CONFIGURATION` | Set to `approved` only after owner review |

The entrypoint downloads the archive, checks its SHA256, rejects unexpected/duplicate files, path traversal, symbolic links and oversized files, and installs only the four allowlisted model/calibration files. The existing serving loader then re-verifies each file, the model and calibration manifests, runtime versions, model binding, threshold and `serving_approved`. A missing URL leaves the API alive but not-ready. A configured but invalid bundle fails container startup.

Use an immutable object key and a durable access mechanism. A short-lived signed URL that expires before a later Render restart will prevent the service from loading the bundle. Rotate access credentials without changing the archive checksum; update the checksum only when the bundle itself changes.

## Render Blueprint setup

1. Open the Render Dashboard and choose **New → Blueprint**.
2. Connect the `sharanyasharma8/CreditGuard` repository.
3. Select branch `release/creditguard-integrated` and the root `render.yaml`.
4. Review the two resource definitions before applying. The API uses the free plan; do not upgrade it or attach paid storage without reviewing the cost.
5. After the API service exists, copy its HTTPS `onrender.com` URL into the GitHub repository variable `RENDER_API_URL`.
6. In the API service, copy its generated `API_KEY` into the GitHub Actions secret `RENDER_API_KEY` only when you need an authenticated ready-state smoke check. Do not put API keys in repository files.
7. Copy the Render API deploy-hook URL into GitHub secret `RENDER_API_DEPLOY_HOOK`.
8. The static site is deployed by Render after its linked-branch checks pass. Its name is `creditguard-project`; use the actual URL shown in Render rather than assuming a URL is available before provisioning.

## GitHub deployment settings

Configure:

| GitHub setting | Type | Required | Meaning |
|---|---|---:|---|
| `RENDER_API_DEPLOY_HOOK` | Secret | Yes | Triggers an API deploy |
| `RENDER_API_URL` | Variable | Yes | Public API base URL |
| `RENDER_API_KEY` | Secret | Only when ready | API key for authenticated model-info smoke test |
| `RENDER_REQUIRE_READY` | Variable | No | Set to `true` only after approved model configuration |

Run **Actions → CreditGuard Render deployment → Run workflow** to trigger a deployment. The optional `require_ready` input controls whether HTTP 503 from `/ready` is accepted. With readiness not required, the smoke test verifies HTTPS, `/health` and `/docs`, and reports whether the model remains blocked. Once the approved bundle is installed, enable `RENDER_REQUIRE_READY=true`; the smoke test then requires `/ready` HTTP 200 and a successful authenticated `/v1/model/info` response.

A version tag `v*` also triggers the deployment workflow. Do not tag a v1.0 release until the project's release acceptance gates have been met.

## Storage and free-plan boundary

The Blueprint stores API prediction metadata under `/tmp/creditguard/predictions.sqlite3`. This is deliberately **ephemeral**. Render free web services spin down after 15 minutes without traffic and lose local filesystem changes on restart, redeploy or spin-down. The free plan does not support persistent disks. A free Render Postgres instance expires after 30 days. See the [Render free-plan limitations](https://render.com/docs/free), [persistent disk documentation](https://render.com/docs/disks) and [web-service documentation](https://render.com/docs/web-services).

The SQLite logger is metadata-only and must not receive raw features, request bodies or customer identifiers. Do not use this free demo configuration with real customer data. If durable logs are needed for a longer-running portfolio deployment, implement and verify an external database-backed logger before switching the service to it. A paid persistent disk is another option, but it is single-instance and introduces cost and deployment constraints.

## Public-site content

The static site links to the GitHub release branch for the report and governance documents. Its report links will become available after Account 3 has generated and integrated `reports/validation_report.md` and `reports/validation_report.pdf`. Do not claim that those report assets are live before they exist on the deployed branch.

## Deployment smoke checks

Run locally:

```bash
RENDER_API_URL=https://<service>.onrender.com \
  python scripts/smoke_render_deployment.py
```

The check verifies:

- `GET /health` returns HTTP 200 and `{"status":"ok"}`.
- `GET /docs` returns HTTP 200.
- `GET /ready` returns either 200 or 503; 503 is explicitly reported as deployed-but-not-ready unless readiness is required.
- When ready, `RENDER_API_KEY` is required and `GET /v1/model/info` must return HTTP 200.

The smoke check does not send sample borrower records or infer production prediction quality.

## Boundaries

This Render setup is a public educational demo. It does not make CreditGuard an American Express model, does not establish regulatory compliance, and does not approve the model for lending decisions. Simulated monitoring remains simulated. Owner-controlled model, calibration, threshold and serving approvals remain separate from hosting.
