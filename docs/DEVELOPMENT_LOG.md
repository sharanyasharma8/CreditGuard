# CreditGuard Development Log

Record factual progress only. A task is complete only when files exist and the described checks have actually run.

| Date | Phase | Task | Files | Commands/tests | Actual result | Outstanding issues | Next step |
|---|---|---|---|---|---|---|---|
| 2026-11-27 | Phase 0 | Initial repository scaffold and shared documentation | Initial scaffold; see commit | GitHub Actions runs 46030873279 and 46030869409 | Scaffold lint and tests passed; 10 tests passed in the first verified run | YAML/TOML and broader integration checks remain part of later phases | Phase 1 data acquisition |
| 2026-11-27 | Phase 1 / Account 1 | Official UCI acquisition and end-to-end EDA | `scripts/download_data.py`, `scripts/run_eda.py`, `src/common/data_audit.py`, `notebooks/01_eda.ipynb`, Account 1 tests, dependency/CI docs | GitHub Actions run 46032285854; `ruff check .`; `pytest -q`; official downloader; `python scripts/run_eda.py`; notebook execution with nbconvert | CI passed; 12 tests passed; official XLS downloaded and checksum recorded; 30,000 x 25 workbook; 10 CSV tables and 16 figures generated; notebook executed successfully | Raw workbook remains untracked by design; duplicate handling and undocumented code treatment require development decisions | Hand off measured data findings to Account 2 |
| 2026-11-27 | Phase 1 / Account 4 | Implement reusable validation-only calibration, cost-threshold and champion-selection utilities | `src/development/calibrate.py`; `tests/unit/test_calibration.py`; `tests/unit/test_threshold_selection.py`; `notebooks/03_calibration_and_selection.ipynb`; this log; `docs/DECISIONS.md` | GitHub Actions run 46035694372: `ruff check .` passed; `pytest -q` attempted | Ruff passed. Pytest stopped during collection with `ModuleNotFoundError: joblib`; no Account 4 test cases executed in that CI run. The workflow installs the scaffold-only package list, not the project's model/serving dependencies. | Account 3 pipelines, validation predictions, CV metrics, manifests and split hashes are absent. `config/validation_criteria.yaml` remains draft. CI needs an owner-approved workflow install of `requirements-dev.txt` (which includes serving dependencies and scipy) before these tests can execute; `.github/workflows/ci.yml` is outside Account 4's assigned files. | Obtain owner approval for the CI dependency-install change; integrate after Account 3 artefacts arrive and the owner registers criteria. |

## Entry template
Date:
Phase:
Task:
Files created/modified:
Tests/commands executed:
Actual result:
Outstanding issues:
Next step:
