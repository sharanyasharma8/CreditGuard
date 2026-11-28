# CreditGuard Development Log

Record factual progress only. A task is complete only when files exist and the described checks have actually run.

| Date | Phase | Task | Files | Commands/tests | Actual result | Outstanding issues | Next step |
|---|---|---|---|---|---|---|---|
| 2026-11-27 | Foundation | Initial repository structure and shared documentation | Initial scaffold; see commit history | GitHub Actions runs 46030873279 and 46030869409 | Lint and scaffold tests passed; 10 tests passed in the first verified run | Broader integration checks remain for later phases | Complete data acquisition and EDA |
| 2026-11-27 | Data acquisition and EDA | Official UCI acquisition and end-to-end exploratory analysis | `scripts/download_data.py`, `scripts/run_eda.py`, `src/common/data_audit.py`, `notebooks/01_eda.ipynb`, acquisition/audit tests, dependency and CI configuration | GitHub Actions run 46038312163 | Official acquisition, EDA generation and notebook execution passed. The CI artifact contains the measured audit tables and figures. | Raw workbook remains untracked by design; measured results are documented in `docs/DATA_HANDOFF.md`. | Maintain source-data and audit lineage |
| 2026-11-27 | Data engineering | Add Pandera schemas, deterministic preparation, duplicate-aware stratified splits, model-specific feature pipelines and registered champion criteria | `src/common/data_schemas.py`, `src/development/data.py`, `src/development/features.py`, pipeline/feature tests, `config/validation_criteria.yaml`, `docs/DECISIONS.md`, `docs/DATA_PIPELINE_HANDOFF.md` | GitHub Actions run 46038312163: `ruff check .`; `pytest -q`; official UCI acquisition; `python scripts/run_eda.py`; `PYTHONPATH=src python -c "from development.data import load_and_split_data; splits = load_and_split_data(); print(splits.summary.to_string(index=False))"`; EDA notebook execution | Ruff: all checks passed. Pytest: 34 passed. Official workbook: 30,000 rows prepared. Stratified splits: train 18,000 (3,982 defaults), validation 6,000 (1,327 defaults), test 6,000 (1,327 defaults). Split hashes and source hash persisted; duplicate groups remain within splits. The artifact `creditguard-data-eda` uploaded successfully with EDA and split evidence. | Candidate model training, tuning, calibration, independent validation, API and deployment remain for later phases. No model performance results are claimed. | Use the documented `DataSplits` and feature-pipeline interfaces for candidate model development |
| 2026-11-28 | Data engineering correction | Define duplicate groups from final processed model features, keep conflicting-label groups intact, isolate validation-label evidence, and add seven-seed diagnostics | `src/development/data.py`, `tests/unit/test_data_pipeline.py`, `docs/DATA_PIPELINE_HANDOFF.md`, `docs/DECISIONS.md`, CI evidence outputs | GitHub Actions run [46058146320](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46058146320): `ruff check .`; `pytest -q`; official UCI acquisition; EDA generation; `PYTHONPATH=src python -c "from development.data import load_and_split_data; splits = load_and_split_data(); print(splits.summary.to_string(index=False))"`; EDA notebook execution; artifact upload | Ruff: all checks passed. Pytest: 41 passed. Official UCI workbook acquired and processed. Feature-key audit: 103 repeated groups (227 rows; 124 excess rows), including 49 conflicting-label groups (113 rows; 64 excess rows). Seed 42: exact 18,000/6,000/6,000 split; defaults 3,982/1,327/1,327; default rates 22.1222%/22.1167%/22.1167%. Repeated groups allocated 57/23/23, with 135/46/46 rows. No group crossed splits. Seven-seed diagnostics returned the same class and group counts. Canonical validation labels: 6,000 keyed rows, SHA256 `94ee8fb84cf206e60328a52b206863ad4146d4736b4ea05adeff0ef2a5dd5552`; no test-label file was persisted. Artifact `creditguard-data-eda` uploaded successfully. | Group allocation is deterministic and greedy rather than globally optimal; indivisible groups constrain exact group/row allocation proportions. No out-of-time split is possible because the source has no observation date. Test labels remain reserved for separately controlled final evaluation. | Owner review of PR #7; downstream workstreams consume `DataSplits`, supplied group IDs and `validation_labels.csv` without recomputing metadata |

## Entry template

Date:
Phase:
Task:
Files created/modified:
Tests/commands executed:
Actual result:
Outstanding issues:
Next step:


## Model development and portability — 28 November 2026

The candidate-training implementation and portable inference export are present in the integrated development branch. The controlled real-data training workflow **46134589735** (artifact **15260620104**, archive SHA256 `8c55a6120edb20ba06135f20638a72c38d00097556d7d33601daa3e2d4074449`) completed for Logistic Regression, Random Forest and XGBoost. The source model revision was `db0e12a2dc0d18d7a3befe2028992bbcc001ecd5`; the local model/data integration revision recorded in the candidate manifests was `c79791388979f8f40d2722ea1ceb697cca012278`.

The paired clean-environment verifier **46135028121** (artifact **15260038480**) loaded all three fitted pipelines in fresh scoring processes with development-package imports blocked and reproduced 6,000 validation predictions per candidate. The serialized XGBoost inference artifact is a standard two-step scikit-learn pipeline containing the already-fitted preprocessor and model; the training-only custom wrapper is not serialized. These checks establish standalone artifact portability and prediction parity in the recorded environment.

No new training run was started during this integration. No test outcomes were used for fitting, search, calibration, candidate selection or performance reporting. Full MLflow tracking-store replay remains unverified because the frozen tracking database references runner-local artifact paths that are not included in the model archive. See [MODEL_ARTIFACT_PORTABILITY.md](MODEL_ARTIFACT_PORTABILITY.md) and [the training artifact review](../reports/training_artifact_review.md).


## Calibration security and implementation — 28 November 2026

Implemented a validation-only calibration workflow protected by a verifier-issued capability. Public APIs reject caller-supplied raw DataFrames and direct calibrator persistence. The protected runner checks a source-pinned trust store, GitHub OIDC identity, Ed25519 handoff signature, declared producer artifact hashes, model/manifest digests, feature order and source provenance before score or label payloads are read. Platt/isotonic portable JSON formats and threshold-cost reporting are covered by synthetic tests.

Repository CI run [46157911305](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46157911305), on calibration branch head `157037692fc0bb6ce31bc941e0902cb12d351271`, passed Ruff and the full applicable suite (**226 passed**), plus official UCI acquisition, EDA, sidecar export and notebook execution. The producer/consumer path canonicalizes verified model and manifest paths before strict metadata comparison; portable round-trip tests cover both Platt and isotonic methods.

The trusted supervisor key store remains empty and the corrected training handoff remains unsigned. The production runner has not executed, no real calibrator or threshold has been created, no champion is selected, and `serving_approved` remains false. Owner-controlled trust-root provisioning, protected environment configuration and signature are not replaced by synthetic tests.


## Independent validation — corrected artifact assessment, 28 November 2026

The independent validation branch now consumes the integrated data-preparation contract and corrected controlled model artifact. On validation branch head `fb4028519975c08b58d9aca0e511192e944859d4`:

- Repository CI [46158767260](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46158767260) completed successfully, including dependency installation, `pip check`, Ruff, the full applicable suite, UCI acquisition, EDA, sidecar/DQ-01 export and notebook execution.
- Synthetic independent-validation checks [46158767234](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46158767234) completed successfully.
- Corrected real-data sidecar assessment [46158767253](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46158767253) completed successfully and uploaded artifact **15268542637**, SHA256 `e7bd0651aa87f7e563dcac98d7f3da6beed127d6491e2d8771c9a7f55014715c`.
- Group-aware validation uncertainty [46158767352](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46158767352) completed successfully and uploaded artifact **15268867040**, SHA256 `7d5d909a49d8f50cd2038d1ae725ee704ad6b082f3f96673ed67561067f02f0e`.

The corrected sidecar assessment verified the controlled training run **46134589735 / artifact 15260620104** (archive SHA256 `8c55a6120edb20ba06135f20638a72c38d00097556d7d33601daa3e2d4074449`) and current data sidecars **run 46147611839 / artifact 15264840781** (archive SHA256 `16d5becb2cd61f3465dab719b6f45b59d2d775a78df8a990660045aa615b33ca`). It loaded all three candidates in clean processes, reproduced 6,000 validation predictions per candidate, verified the eight train/validation sidecar hashes and emitted subgroup-probability and grouped-permutation diagnostics.

The run records `calibration_performed=false`, `champion_selected=false`, `test_rows_written=false`, and `test_labels_features_predictions_or_metrics_read=false`. The 6,000 test rows appear only as split-membership evidence; no test outcomes or feature values were used. No model was refit, no tuning or challenger fitting was performed, and no calibration/threshold/final-test/serving approval is claimed. Missingness stress remains blocked on the serving missing-value policy. See [the current artifact validation refresh](../reports/current_artifact_validation_refresh.md) for hashes, data contracts and limitations.
