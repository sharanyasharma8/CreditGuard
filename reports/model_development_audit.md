# Read-only Model-Development Technical Audit

## Scope and evidence boundary

**Reviewed source:** pull request #5, branch `phase1/model-development`, head commit
`efa24b55362e3b1e6e9cb1e04cfa3baafc10fe53` (the branch head inspected for this audit).

**Comparison material:** `main` project configuration and documentation; current PR #4 calibration head `568c15120ca1ec1bf28defc791cbddaebac86422`; and current PR #7 data-engineering head `03a81507efeb03c2085c9adcbf411de204e997c9`. The full 25-page Production Build Specification named in `docs/AI_CONTEXT.md` was not present in the repository files inspected. Exact compliance with requirements contained only in that external specification therefore cannot be certified here. Findings below distinguish direct source-code evidence from dependencies and evidence gaps.

This audit was read-only. No file on `phase1/model-development` was changed, no model search/training was launched, and no real model artifacts, validation predictions or final test-set rows/labels were opened. The model-development PR and data-engineering PR remain unmerged. Statements about output files describe code paths and synthetic tests, not generated real-model evidence.

## Executive summary

The candidate-training implementation has a sound high-level leakage-control design: it uses group-aware stratified CV, keeps the scikit-learn preprocessors inside the searched pipeline, and gives XGBoost a separate group-isolated early-stopping holdout within the current training fold. The final XGBoost fit then refits preprocessing and the estimator on all training rows using the selected tree count. Hyperparameter search is configured to use negative log loss as the primary metric and ROC-AUC as a secondary metric.

Two integration blockers are confirmed. First, the XGBoost artifact is a joblib serialization of a custom class defined in `development.train`; a process loading that artifact needs that development module/class import path. Second, the current PR #4 calibration runner expects different field names from the prediction export, comparison table and test-access manifest flag produced by PR #5, so it cannot consume the current training outputs without a coordinated schema change.

There are also reproducibility and evidence gaps. In particular, group assignments and fold membership are not explicitly hashed into the model manifest, validation data content and prediction-file content are not hashed there, and the current validation export checks rows against the in-memory validation inputs rather than independently reloading persisted labels and features. These are important provenance gaps, not evidence that the row-alignment code is wrong.

## Findings

### MDA-01 — XGBoost serialized artifact depends on a development-only class

**Severity: High**

**Status:** Confirmed from serialization and class definition.

**Affected files and locations**

- `src/development/train.py:184`: `GroupAwareXGBClassifier` is defined in the development training module.
- `src/development/train.py:687-720`: `train_models` orchestrates the three candidate models.
- `src/development/train.py:818-821`: the fitted estimator is saved with `joblib.dump(estimator, artifact_path)`.
- `src/development/train.py:301-320`: the final XGBoost estimator is a `GroupAwareXGBClassifier` instance, refitted in place.
- `tests/unit/test_training.py` test `test_three_candidates_write_fitted_models_and_aligned_validation_predictions`: reloads artifacts with `joblib.load` in a process that has already imported `development.train`.

**Evidence**

The XGBoost candidate is represented by a custom estimator class defined in `development.train`, and the object containing that class is what is persisted as the joblib artifact. Python joblib/pickle object reconstruction resolves the class by its defining module and qualified name. The current test's successful reload in a process that imported the training module does not establish that an independent serving process can load the artifact without the development package.

**Impact**

The artifact does not yet meet the project requirement that saved models load and predict without development-only custom classes. A serving image that omits `src/development/` may fail to unpickle the XGBoost candidate even when the underlying XGBoost model and fitted preprocessor are present.

**Recommended correction for the model owner**

Change the serialized inference contract so it contains only portable inference components, for example a native XGBoost booster plus a separately serialized fitted preprocessor that uses supported, stable library classes. Alternatively, agree a stable shared inference wrapper with architecture ownership before using it in the artifact. Add a clean-process test that loads each artifact in an environment where `development.train` cannot be imported and verifies prediction parity. The development owner must make the correction; this audit did not change it.

### MDA-02 — Train/validation duplicate-group boundary is not checked by the training input validator

**Severity: Medium**

**Status:** Confirmed limitation in the training function contract; mitigated only when its upstream split interface is trusted.

**Affected files and locations**

- `src/development/train.py:470-497`: `_validate_inputs` validates train/validation row indices and receives only `groups_train`.
- `src/development/train.py:984-1038`: `run_training_from_splits` reads `duplicate_group_ids_train`, but does not read the corresponding validation group IDs and does not compare them at this boundary.
- PR #7 data-preparation branch: `src/development/data.py` creates train/validation/test group assignments and `_validate_split_positions` checks group isolation across persisted split allocation.

**Evidence**

The training validator checks row-index non-overlap between training and validation. It does not have validation group IDs in its signature, so it cannot independently detect a duplicate feature group appearing in both splits. The current data-preparation implementation does have a global duplicate-group isolation check and exports group IDs in `split_indices.csv`, which mitigates this when the split artifact is produced and independently verified.

**Impact**

If callers construct a `DataSplits` object outside the corrected data-preparation loader, or pass group metadata that differs from the persisted split evidence, the training input validator alone cannot identify cross-split duplicate-group leakage. This is an interface-level defence-in-depth gap, not proof that PR #7's splitter leaks groups.

**Recommended correction for the model owner and data owner**

Before training, independently verify the persisted split manifest and split-index CSV, including their hashes, row membership, and duplicate-group IDs. Either pass validation group IDs into the training preflight or require and verify the immutable split evidence at this boundary. Coordinate the contract with PR #7; do not duplicate its preprocessing or splitting implementation inside validation.

### MDA-03 — Model provenance hashes do not cover all evidence needed for independent reproduction

**Severity: Medium**

**Status:** Confirmed from manifest fields and hash inputs.

**Affected files and locations**

- `src/development/train.py:508-513`: `_hash_training_input` hashes training feature names, X values/index, and y values/index.
- `src/development/train.py:532-540`: dependency versions are recorded for numpy, pandas, scikit-learn, xgboost, mlflow, joblib and pyarrow.
- `src/development/train.py:742-758`: common manifest fields include source dataset SHA, train and validation membership hashes, training input hash, feature order, seed, Python version, dependency versions, source commit, and test/validation-use flags.
- `src/development/train.py:826-845`: per-model manifest includes configuration, selected parameters, CV metrics, artifact filename and artifact SHA.
- `src/development/train.py:918-928`: validation predictions carry model name, row key, target label, position, probabilities and source/split hashes.

**Evidence**

The persisted model manifest records the source dataset hash and train/validation row-membership hashes, plus a hash of training features and labels. The inspected code does not add a hash of training duplicate-group IDs, a validation feature/label content hash, explicit saved CV fold membership hashes, or a hash of the completed validation-predictions file to the per-model manifest. The list of library versions is useful but is not a complete locked environment record; missing packages are represented as `null`.

**Impact**

A reviewer can verify the serialized model checksum and several upstream identifiers, but cannot use the model manifest alone to reproduce the exact group assignments/fold memberships or independently bind the saved validation predictions to the exact validation input content. The split-manifest and split-index evidence from PR #7 can supply part of this provenance if retained and verified alongside the model manifest.

**Recommended correction for the model owner**

Record a canonical hash of the per-row duplicate-group membership, stable fold membership evidence for every CV split, validation input content hash, and completed prediction-file checksum. Record a resolved dependency lock/environment export (or environment hash) and a required source revision. Keep source-data, membership, feature/label-content, artifact and prediction-file hashes semantically distinct.



### MDA-04 — Model-development branch currently relies on unmerged data/feature modules

**Severity: Low**

**Status:** Confirmed integration dependency; not classified as an algorithm defect.

**Affected files and locations**

- `src/development/train.py:1012-1020`: `run_training_from_splits` imports `build_preprocessor` from `development.features`.
- PR #5 branch snapshot: `src/development/features.py` and `src/development/data.py` are placeholders at the audited head.
- PR #7 branch: these files contain the feature and data split implementation, including model preprocessors, duplicate-group IDs and split evidence.

**Evidence**

The PR #5 source snapshot alone does not provide the data/feature functions required by its training entry point. PR #7 is the intended upstream dependency and contains the expected implementation, but it remains a separate open pull request.

**Impact**

Running the training entry point against PR #5 in isolation cannot complete until the data/feature contract is integrated. PR #5's own description acknowledges that it must be updated/reconciled after PR #7 merges. This is a sequencing/integration dependency rather than an issue to fix by copying data or feature code into PR #5.

**Recommended correction for the project supervisor**

Integrate/review PR #7 first, then rebase or reconcile PR #5 with the merged interface. Rerun the model-specific synthetic tests and repository-wide CI after integration.

### MDA-05 — MLflow assertions use a fake tracking client rather than an actual tracking-store smoke test

**Severity: Low**

**Status:** Confirmed limitation of current automated evidence.

**Affected files and locations**

- `tests/unit/test_training.py`: `FakeMlflow` and `test_three_candidates_write_fitted_models_and_aligned_validation_predictions`.
- `tests/unit/test_experiment_tracking.py`: `FakeMlflow` and metadata-separation tests.
- `src/development/train.py:765-884`: actual nested runs and logging calls.

**Evidence**

The unit tests verify that the training function calls the expected methods on a fake MLflow object and supplies parameters, tags, metrics and artifact paths. These tests do not create a real MLflow file-store experiment and query it back to confirm that the stored runs and artifacts can be retrieved.

**Impact**

The API usage is exercised at the fake-client boundary, but backend integration, artifact persistence and the actual recorded tracking metadata remain unverified by these tests. This is not evidence that MLflow logging is defective.

**Recommended correction for the model owner**

Add a small, deterministic tracking-store integration smoke test using a temporary local MLflow store and a tiny synthetic estimator. Verify that one run, selected parameters, metrics, provenance tags and expected artifacts can be queried back. This does not require the full model search.

### MDA-06 — Full specification compliance cannot be concluded from repository evidence

**Severity: Low**

**Status:** Unable to verify against the full authoritative specification.

**Affected files and locations**

- `docs/AI_CONTEXT.md`: identifies an owner-supplied 25-page Production Build Specification as the primary authoritative reference.
- `params.yaml` on PR #5: specifies LR C values, RF/XGBoost search budgets and bounded XGBoost ranges; the XGBoost comment explicitly says those ranges are project choices rather than values stated in the source specification.
- `src/development/train.py:399-465`: implements the visible search behavior and metric configuration.

**Evidence**

The repository contains the working model configuration and project documentation, but the full 25-page specification was not available among the inspected repository files. The code matches the visible repository configuration: LR grid search over five C values; RF and XGBoost randomized searches with 40 iterations each; negative log loss is primary and ROC-AUC secondary; `scale_pos_weight` is fixed at 1.0. The actual externally specified search budgets, ranges, and any model-specific class-weight rules cannot be verified without that document.

**Impact**

The visible repository settings can be checked for internal consistency, but a complete statement of compliance with the missing external specification would be unsupported.

**Recommended correction for the project supervisor**

Make the authoritative specification available in the project evidence set or provide a reviewed requirements-to-configuration mapping. Reconcile any differences through documented decisions before real-data training is authorized.

### MDA-07 — PR #4's signed calibration handoff is not produced by PR #5

**Severity: High**

**Status:** Confirmed cross-branch integration gap at the currently inspected PR #4 and PR #5 heads. The earlier row-key/target-label mismatch has been partly resolved in PR #4; the remaining mismatch is broader and now centres on the signed handoff, model-summary schema and missing provenance fields.

**Affected files and locations**

- PR #5 `src/development/train.py:762-778`: model manifest records `test_data_accessed: false`, dataset/train/validation split hashes and selected dependency metadata.
- PR #5 `src/development/train.py:846-864`: per-model manifest adds model identity, artifact SHA256, configuration, CV metrics, MLflow run ID and other metadata.
- PR #5 `src/development/train.py:900-928`: comparison rows use `model_name`, `cv_log_loss_mean`, `cv_roc_auc_mean`; prediction rows use `model_name`, `row_key`, `target_label`, `validation_position`, `raw_probability`, and dataset/train/validation hashes.
- PR #4 `src/development/calibration_contract.py:18-33`: calibration prediction contract also requires `validation_labels_sha256`, `split_manifest_sha256` and `model_manifest_sha256`.
- PR #4 `src/development/calibration_contract.py:218-338`: the loader requires a cryptographically verified supervisor training-handoff record, exact artifact set (`predictions`, `validation_labels`, `split_manifest`, `split_indices`, `cv_metrics`), signed candidate/model manifest records and `test_split_accessed: false`.
- PR #4 `src/development/calibration.py` import contract and `src/development/calibrate.py:1171-1200`: calibration validates persisted row-level labels and expects CV columns `model`, `status`, `cv_neg_log_loss_mean`, `cv_roc_auc_mean`.

**Evidence**

PR #4 now expects prediction row fields `row_key` and `target_label`, which are present in the PR #5 writer. Those two fields are no longer a mismatch. However, PR #5's prediction export does not include the three additional hashes required by PR #4's `PREDICTION_COLUMNS`. PR #4 also requires a separately persisted row-level validation-label artifact; the inspected PR #5 branch tree has no writer for that artifact or for the signed `artifacts/handoff/training_handoff.json` contract. The PR #5 manifest writes `test_data_accessed`, while PR #4's model-manifest verifier requires `test_split_accessed`. The comparison table field names remain incompatible: PR #5 writes `model_name` and `cv_log_loss_mean`, while PR #4 reads `model` and `cv_neg_log_loss_mean`.

PR #4's signed handoff also requires candidate records with model-artifact and model-manifest path/checksum entries, training identifiers, feature order and a trusted Ed25519 signature. These are not produced by the inspected PR #5 training entry point. PR #7 now persists row-key and duplicate-group evidence in its split files, but the split-index file itself does not provide the separate canonical validation-label artifact required by PR #4.

**Impact**

The current PR #5 artifacts cannot be consumed directly by the current PR #4 calibration runner. Calibration will stop at handoff verification or the comparison/prediction contract checks unless a signed handoff is assembled and all required fields, labels and hashes are produced consistently. A matching overall target distribution is not a substitute for row-key-aligned validation-label evidence. This is an integration blocker, not evidence of incorrect calibration calculations or real-data failure.

**Recommended correction for the project supervisor and both workstream owners**

Agree one canonical contract and document its producer. The training/data handoff should write row-key-aligned validation labels and their checksum; prediction rows should carry the three missing provenance hashes; CV comparison field names and the test-unaccessed attestation key should be standardized; and a supervisor-controlled signed handoff should bind candidate model/manifest hashes to the exact prediction, label and split artifacts. Add one synthetic end-to-end contract test that feeds PR #5-shaped outputs through PR #4's current `load_verified_training_handoff` and `validate_prediction_artifact` logic. Do not treat a hand-written or unsigned handoff as a production approval. The independent validator should then verify the same canonical contract after integration.

## Audit checklist summary

| Audit question | Assessment | Evidence status |
|---|---|---|
| Preprocessing fitted within training folds | LR/RF pipelines fit within each CV fold; XGBoost fits on the inner fit partition and transforms the inner stop partition | Supported by source structure; integration test evidence is synthetic |
| Duplicate groups isolated across CV folds | `StratifiedGroupKFold` is passed `groups_train`; folds are checked for group disjointness | Confirmed in code and synthetic CV tests |
| CV consistent with grouped split design | Group-stratified CV is used; row-level train/validation group boundary is not independently checked by training validator | Partially supported; see MDA-02 |
| Search metric and strategy | Negative log loss primary, ROC-AUC secondary; LR grid; RF/XGB randomized search | Confirmed against branch `params.yaml` |
| XGBoost early stopping avoids outer-fold leakage | Inner group-aware split is made on the data supplied to each estimator fit; preprocessing is fitted only on inner fit rows | Supported by implementation; a direct outer-fold/inner-fold index assertion would strengthen evidence |
| Prescribed configurations and budgets | Code follows visible branch config (LR 5 C values; RF/XGB 40 iterations; bounded XGB ranges) | Full external specification unavailable; see MDA-06 |
| Class weighting | XGBoost enforces `scale_pos_weight=1.0`; LR/RF use estimator defaults | Matches visible config; external class-weight requirements cannot be checked |
| Validation predictions include every expected row exactly once | Export validator compares exact ordered row keys, labels and positions per candidate, plus probability range | Confirmed in code; test is synthetic. Calibration PR currently expects different row/label field names; see MDA-07 |
| Row-level truth/predictions independently verifiable | Current checks compare export to in-memory `X_validation` and `y_validation`; no real export exists yet | Not yet verified independently against a persisted validation data artifact |
| Manifests, checksums, hashes and versions | Model SHA, dataset SHA, train/validation membership hashes, training input hash, source commit, Python and selected dependency versions | Present but incomplete; see MDA-03 |
| MLflow required logging | Calls log parameters, tags, CV metrics, run time, warnings/configuration and model/manifest/prediction artifacts | Calls and fake-client tests present; actual tracking-store smoke test absent |
| Artifacts load without development-only custom classes | LR/RF pipelines use library estimators; XGBoost joblib object contains `GroupAwareXGBClassifier` from `development.train` | XGBoost portability blocker; see MDA-01 |

## Required evidence before independent validation can be completed

1. Integrate and review PR #7; independently verify split manifest, row membership and duplicate-group ID evidence.
2. Resolve the XGBoost artifact portability issue and demonstrate clean-process loading without `development.train`.
3. Provide frozen model artifacts, model manifests, calibrator artifacts and the final champion/threshold freeze manifest.
4. Provide a validation-owned persisted feature, target, sensitive-attribute, row-key and duplicate-group interface, with hashes that bind the content to the split evidence.
5. Reconcile model manifest and prediction-file hashes/provenance; verify every model has exactly one validation score and label for each validation row.
6. Provide the full authoritative specification or a signed-off mapping to `params.yaml` and model training assumptions.
7. Register and approve the validation criteria before any final test access. The current criteria remain draft and their acceptance thresholds remain unresolved. The final test gate must stay closed until the project supervisor explicitly authorizes the one-time evaluation.

## Ownership boundary

These are read-only audit findings for the project supervisor and model-development owner. No training code, development configuration, model artifacts, serving code or development branch was modified as part of this audit.
