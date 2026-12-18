# CreditGuard — Environment and CI Verification Matrix

Status date: 28 November 2026  
Scope: partial integration branch and the specialist workflows that remain on their own PR branches. A green row is evidence only for the exact commit/run linked; it does not imply a complete product release.

## Python environments

Python 3.11 is the documented target.

| Manifest | Purpose | Dependency coverage | Reproducibility status |
|---|---|---|---|
| `requirements-serve.txt` | FastAPI/runtime and serialized model loading | FastAPI, Uvicorn, Pydantic, scikit-learn, XGBoost, NumPy, pandas, joblib, Prometheus client, SlowAPI and PyArrow | Runtime dependency declarations; several packages are not version-pinned |
| `requirements-dev.txt` | Full development, data, validation and test environment | Includes `requirements-serve.txt`; adds scientific/validation tooling, MLflow/DVC, notebooks/EDA tools, PyYAML, direct test packages and developer tools | Includes pandas 2.2.3 compatibility pin; still not a hash-locked environment |

The current development manifest directly declares test dependencies `pytest`, `pytest-cov`, `hypothesis` and `httpx==0.27.2`, plus `PyYAML>=6.0`. It constrains `pandas==2.2.3` to avoid the pandas 3.x incompatibility observed in a prior CI run. The serving runtime manifest still contains unpinned requirements; Docker image reproducibility is therefore bounded by the packages resolved at build time and the pinned base image.

### Clean local development setup

Run from the repository root on Python 3.11:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m pip check
```

Windows PowerShell activation is `.venv\Scripts\Activate.ps1`.

Record a local resolved environment when investigating a reproducibility issue:

```bash
python -m pip freeze --all > requirements-resolved.local.txt
python -c "import platform, sys; print(sys.version); print(platform.platform())"
```

Do not treat `requirements-resolved.local.txt` as a lockfile unless it is committed, reviewed and generated from a clean environment. CI uploads its own resolved package list and environment metadata for each successful run.

## General and specialist workflow matrix

| Workflow | Trigger / branch | Environment and checks | Evidence outputs / retention | Current bounded status |
|---|---|---|---|---|
| General CI: `.github/workflows/ci.yml` | Push and PR to `main` and `release/creditguard-integrated` | Python 3.11; installs `requirements-dev.txt`; `pip check`; records `pip freeze --all`, Python, pip and platform; Ruff; complete applicable pytest suite; UCI acquisition; EDA; split/sidecar/DQ-01 export; EDA notebook execution | EDA tables/figures, dataset and split manifests, sidecars/DQ evidence; resolved environment file; required files use `if-no-files-found: error`; 30-day retention | PR #16 merged to release at `63e7809`; PR CI 46151521047 (Link: https://github.com/sharanyasharma8/CreditGuard/actions/runs/46151521047) and post-merge release CI 46154681904 (Link: https://github.com/sharanyasharma8/CreditGuard/actions/runs/46154681904) passed; model/calibration/validation/serving modules remain placeholders |
| Lightweight model tests: `model-training.yml` | Manual dispatch, plus relevant model-code PR/push paths to `main` on the model branch | Python 3.11; development manifest; `pip check`; targeted Ruff, compileall and training/MLflow unit tests | Workflow job result; no full real-data model artifact | Specialist checks remain separate from general CI |
| Real-data model training: `real-data-model-training.yml` | `workflow_dispatch` only | Python 3.11; local integration of model/data branches in runner; Ruff; full pytest; UCI acquisition; model training; provenance/hash/sidecar assertions | Candidate files, manifests, validation predictions, CV/provenance, logs and resolved package list; artifact retention defined in workflow | Heavy run is opt-in and concurrency-serialized with `cancel-in-progress: false`; not run redundantly on every PR |
| Standalone artifact verification: `verify-real-data-model-artifacts.yml` | Push to model branch when workflow file changes | Checks pinned run ID/source SHA; isolated clean-process pipeline load and prediction parity | Verification JSON uploaded as workflow artifact | Corrected controlled run 46134589735 is the designated training evidence; paired verification 46135028121 passed |
| Independent sidecar validation: `independent-sidecar-assessment.yml` | Specialist workflow dispatch | Downloads fixed training/data artifacts; clean loading; sidecar checks and diagnostics | Validation reports and diagnostic outputs; required outputs fail closed | Current PR #11 head `980e42b14894cf2c2fa2092451f86cb4bbeea84d` has no current-head CI result. Workflow source still pins duplicate run 46135031900/artifact 15260665457; the corrected real-data consumer verification is incomplete |
| Calibration security/CI | Specialist PR checks and manual real-data workflow | Static/tests plus signed handoff, trusted Ed25519 key, protected trust-store hash and explicit preflight | Preflight and calibration artifacts where authorized | Current PR #4 head `c08c739bed82e15a416a77e425e7c4c68adb5232` failed Ruff import ordering in 46156379208 (Link: https://github.com/sharanyasharma8/CreditGuard/actions/runs/46156379208). Real-data preflight remains unsigned and blocked; no calibration run |
| Serving API validation: `serving-api.yml` | PR to `main` or partial release when serving/API/runtime files change; manual dispatch | Serving lint/API tests; trained-artifact load/parity; Docker build, Compose health/readiness/prediction and latency smoke | API test results, model parity, Docker runtime and image metrics | Current PR #10 head `ebcacb998f437b54d093a2f120958e077f91be2a`: general CI 46155570850 (Link: https://github.com/sharanyasharma8/CreditGuard/actions/runs/46155570850) and serving validation 46155570691 (Link: https://github.com/sharanyasharma8/CreditGuard/actions/runs/46155570691) passed. API/unit: 71 passed, 3 skipped; corrected model artifact 15260620104 was hash-verified and 3 API/offline parity tests passed; Docker synthetic Compose runtime smoke passed. Compatibility tests use an ephemeral identity-calibration fixture only, not a real approval. |
| Calibration-serving format compatibility | Specialist workflow | Synthetic portable calibration JSON and API parity | Compatibility test results | Synthetic-only evidence; not real approval or corrected model artifact validation |
| Monitoring: `monitor.yml` | Weekly scheduled run, manual dispatch, and relevant PR paths to `main` on specialist branch | Focused pinned dependency set; Ruff; focused tests; six deterministic simulated scenarios | Alerts, summaries and HTML reports, visibly labelled simulated; 14-day retention | Six scenarios passed 46147289807 (Link: https://github.com/sharanyasharma8/CreditGuard/actions/runs/46147289807); this is simulated, not live monitoring |
| Documentation checks | General CI on PR #17/#23 and main pushes | Python 3.11, Ruff, pytest and applicable data/EDA checks on the docs merge context | Standard CI outputs plus required evidence artifacts | PR #17 merge CI 46154822420 (Link: https://github.com/sharanyasharma8/CreditGuard/actions/runs/46154822420) and final PR #23 post-merge main CI 46155860027 (Link: https://github.com/sharanyasharma8/CreditGuard/actions/runs/46155860027) passed; final run reports Ruff clean and 12 tests passed |

## Reproducible command sequence for the partial release

After switching to `release/creditguard-integrated` and installing the development manifest, the commands that correspond to general CI are:

```bash
python -m pip check &&
ruff check . &&
pytest -q &&
python scripts/download_data.py &&
python scripts/run_eda.py &&
python scripts/export_validation_sidecars.py &&
jupyter nbconvert --to notebook --execute notebooks/01_eda.ipynb --output /tmp/01_eda.executed.ipynb --ExecutePreprocessor.timeout=300
```

This verifies the partial release components. It does not run model training, independent validation, calibration, FastAPI serving or a serving-to-monitoring end-to-end flow from that same checkout, because their entry points remain separate or placeholder implementations.

## CI fail-closed and provenance rules

- Required artifact uploads use `if-no-files-found: error` where they are release evidence; a successful workflow must not silently omit expected output.
- General CI stores resolved dependencies and environment metadata, while specialist workflows retain their own focused evidence.
- Heavy model training is manually dispatched and serialized. General CI does not trigger real-data training.
- A successful test on a prior SHA is historical evidence only. Record the exact commit tested.
- Synthetic fixtures prove only the contract path they exercise. They do not establish real-artifact compatibility, signed calibration, live traffic or final-test approval.
- Do not use the excluded duplicate training run 46135031900 as a replacement for corrected run 46134589735.

## Release boundary

The 90% gate is not met; the current 50/100 score is recorded in RELEASE_READINESS_SCORECARD.md (Link: https://github.com/sharanyasharma8/CreditGuard/blob/main/docs/RELEASE_READINESS_SCORECARD.md). The final item-by-item release state is in RELEASE_CHECKLIST.md (Link: https://github.com/sharanyasharma8/CreditGuard/blob/main/docs/RELEASE_CHECKLIST.md). No final-test result, champion selection, real calibration, production serving or live monitoring is claimed.
