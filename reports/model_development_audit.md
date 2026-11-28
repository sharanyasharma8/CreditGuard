# Model-Development Code Audit

## Scope and evidence

**Audited source:** PR #5, branch `phase1/model-development`, head commit
`91f4431d1409211604242a39ea602fcf98a489c4`.

**Method:** Read-only source and synthetic-test review. No model search or training was run. No real model artifacts or validation predictions were opened. No final test rows, labels or probabilities were accessed. No file on the model-development branch was changed.

The findings below distinguish confirmed code-level limitations from behaviours supported by source and tests. Line references apply to the audited PR #5 head above.

## Overall assessment

The reviewed training structure uses group-aware stratified cross-validation and keeps preprocessing within each model fit. The XGBoost implementation uses a second group-isolated holdout inside each outer training fold for early stopping; it does not use the outer validation fold for that purpose. The validation export also checks each candidate against the expected ordered row keys, labels and positions.

The main confirmed defect is XGBoost artifact portability: its persisted joblib object contains a custom class defined in `development.train`. Further evidence gaps concern train/validation duplicate-group verification at the training boundary, manifest provenance and independent verification of row-level validation labels.

## Behaviours supported by code and tests

| Area | Evidence | Assessment |
|---|---|---|
| Group-aware CV | `src/development/train.py:91-138` uses `StratifiedGroupKFold`, verifies group disjointness and requires both classes in each train/validation fold. | Sound structure for the grouped split design. |
| Fold-local preprocessing | `src/development/train.py:370-385` places preprocessing inside the LR/RF sklearn pipeline. Grid/randomized search clones and fits that pipeline within each fold. XGBoost fits its preprocessor on its inner-fit rows at lines 263-299. | No preprocessing leakage is apparent in the reviewed code path. |
| XGBoost early stopping | `src/development/train.py:224-299` derives a group-aware inner split, fits preprocessing only on inner-fit rows, and transforms the stop rows. `fit_final` at lines 301-319 selects the tree count internally, then refits preprocessing and the estimator on all supplied training rows. | No use of the outer validation fold for early stopping is apparent. |
| Search/CV configuration | `src/development/train.py:388-465` supplies the group-aware CV splitter to each search, uses negative log loss as primary scoring and ROC-AUC as secondary scoring. | Consistent with the visible PR #5 `params.yaml`; this is not a certification against the unavailable full external specification. |
| Validation prediction alignment | `src/development/train.py:975-1008` checks all three candidates, exact ordered row keys, expected labels, consecutive positions and valid probabilities. `_validate_inputs` at lines 470-510 also requires unique validation row keys. | Strong in-memory alignment checks; persisted independent row-level truth remains an evidence gap (MDA-04). |
| Synthetic coverage | `tests/unit/test_training.py` covers group isolation, reduced fold count, conflicting-target duplicate groups, grouped search setup and XGBoost inner/outer fit behaviour. | Useful synthetic checks; they do not prove behaviour on real fitted production artifacts. |

## Findings

### MDA-01 — XGBoost joblib artifact requires a development-only custom class

**Severity: High — confirmed**

**Affected code**

- `src/development/train.py:184-321`: defines and fits `GroupAwareXGBClassifier`.
- `src/development/train.py:840-841`: persists the fitted estimator with `joblib.dump(estimator, artifact_path)`.
- `tests/unit/test_training.py:289-380`: the artifact reload test imports the training implementation and then calls `joblib.load`.

**Evidence and impact**

The XGBoost candidate is serialized as an instance of `GroupAwareXGBClassifier`, whose defining module is `development.train`. Joblib/pickle resolves that class by its defining module and qualified name during deserialization. The current test loads the artifact in a test process that has already imported the development module, so it does not establish that a serving process without `src/development/` can load it.

**Recommendation**

Persist a portable inference representation that does not require `development.train`—for example, a native XGBoost booster plus a separately persisted fitted preprocessor using supported library classes. Add a clean-process load-and-predict test with the development package unavailable. This correction belongs to the model-development owner; no training code was changed in this audit.

### MDA-02 — Training input validation cannot independently verify validation duplicate-group separation

**Severity: Medium — confirmed interface limitation, mitigated upstream**

**Affected code**

- `src/development/train.py:470-510`: `_validate_inputs` accepts `groups_train`, but no validation duplicate-group IDs.
- `src/development/train.py:1010-1038`: `run_training_from_splits` reads `duplicate_group_ids_train` and forwards it, but does not compare it to validation group IDs.
- PR #7's split implementation checks duplicate-group isolation in its persisted split allocation.

**Evidence and impact**

The training boundary checks that train and validation row indices do not overlap. It cannot independently detect a duplicate feature group appearing in both splits because validation group IDs are not part of its input contract. PR #7's upstream split generation includes a group-isolation check, which mitigates this when its persisted split evidence is trusted and verified. This is not evidence that the PR #7 splitter leaks groups.

**Recommendation**

At the training boundary, verify the persisted split manifest and split-index evidence, including duplicate-group IDs and their hashes; alternatively pass both train and validation group IDs to the input preflight. Keep the single source of split assignment in the data workstream rather than copying its implementation into the training code.

### MDA-03 — Model manifest does not bind all validation and CV evidence

**Severity: Medium — confirmed provenance gap**

**Affected code**

- `src/development/train.py:520-525`: `_hash_training_input` hashes feature names, training X values/index and training y values/index.
- `src/development/train.py:544-552`: records selected dependency versions, with unavailable packages represented as `null`.
- `src/development/train.py:762-778`: common manifest includes source dataset hash, train/validation membership hashes, training-input hash, feature order, seed, Python/dependency versions and source commit.
- `src/development/train.py:846-864`: per-model manifest includes configuration, selected parameters, CV metrics, model artifact filename and artifact SHA256.

**Evidence and impact**

The manifest provides useful provenance and the serialized model has a checksum. The inspected manifest does not bind duplicate-group membership, exact CV fold assignments, validation feature/label content or the completed validation-prediction file to the model record. A list of selected package versions is not a complete locked environment. Consequently, the manifest alone is insufficient to reconstruct and independently verify all row/fold-level evidence used in validation.

**Recommendation**

Add canonical hashes for duplicate-group membership, CV fold membership, validation input content and the completed prediction export; record a resolved dependency lock or environment hash. Keep source-dataset, split-membership, feature/label-content, model-artifact and prediction-file hashes as distinct fields with documented meanings.

### MDA-04 — Prediction labels are checked against the in-memory target, not a separate persisted canonical label artifact

**Severity: Medium — confirmed evidence limitation**

**Affected code**

- `src/development/train.py:975-1008`: `_validate_validation_export` compares each candidate's `target_label` against the in-memory `y_validation`, and row keys/positions against `row_keys_validation`.
- `src/development/train.py:1010-1038`: the training adapter obtains the validation row keys and split manifest but does not create a separate canonical validation-label artifact.

**Evidence and impact**

The alignment check is meaningful: for each model, the ordered row-key list and target-label list must match the expected in-memory inputs, and positions must be consecutive. This verifies the writer's internal alignment before persistence. It does not independently prove that a persisted prediction label belongs to the correct source row after the training process ends, because both the prediction export and its check use the same in-memory target source.

**Recommendation**

Coordinate with the data/calibration owners to persist a validation-only canonical label file containing `row_key`, `target_label` and stable `validation_position`, with its own SHA256 bound into the signed handoff. Independently compare the prediction file against that artifact. Do not include test labels or test predictions in this export.

## Audit conclusion

- **Group-aware CV:** supported by implementation and synthetic tests.
- **Fold-local preprocessing:** supported by the pipeline and XGBoost fit structure.
- **XGBoost early stopping:** inner holdout is group-isolated and separate from the outer validation fold.
- **Validation alignment:** exact in-memory row/label/position checks are present; independent persisted label evidence is not.
- **Historical finding — artifact portability:** the original audit found a development-class deserialization dependency. This was corrected by the standard-pipeline export documented below; the earlier finding is retained here as an audit trail, not a current blocker.
- **Manifest integrity:** model checksum and useful metadata exist, but fold/group/validation/prediction provenance is incomplete.

The full external Production Build Specification was not included in the repository evidence reviewed. Exact compliance with requirements contained only in that document remains unverified. No final-test data or real model outputs were accessed.

## Ownership boundary

These findings are for the project supervisor and model-development owner. All recommendations are advisory. The audit made no changes to model-development code, configuration, training artifacts or the model-development branch.

## Evidence refresh — 2026-11-28

The findings above describe the older PR #5 source snapshot `91f4431d1409211604242a39ea602fcf98a489c4`. They are retained as historical audit evidence rather than silently rewritten. A read-only refresh against PR #5 head `e78a626915d3801b414eaef6b213e644cf31a0ad` and the controlled frozen artifacts changes the disposition as follows.

### MDA-01 — portable XGBoost inference artifact

**Current disposition: resolved for the controlled artifact; old finding superseded.**

At the current PR #5 head, `src/development/train.py` has the same blob SHA as the source used for the controlled run. `_portable_inference_estimator` keeps `GroupAwareXGBClassifier` inside the training path, then packages its already-fitted preprocessor and XGBoost classifier into a standard sklearn `Pipeline` with steps `preprocessor` and `model`. The persistence path calls `joblib.dump(artifact_estimator, artifact_path)`, not `joblib.dump(estimator, artifact_path)`. The resulting serialized artifact no longer needs to import `development.train`.

Evidence:
- Controlled training workflow run **46134589735**, artifact **15260620104**, archive SHA256 `8c55a6120edb20ba06135f20638a72c38d00097556d7d33601daa3e2d4074449`; source revision `db0e12a2dc0d18d7a3befe2028992bbcc001ecd5`; local integration commit `c79791388979f8f40d2722ea1ceb697cca012278`.
- Paired clean-environment verifier run **46135028121**, artifact **15260038480**, archive SHA256 `0a85e55c22e656149c997f83fb572b0d88a5d3ec374316d1b7704cebe9c5d52e`; workflow conclusion: success. Its isolated-load check blocks development-package imports and reports prediction parity for the three frozen estimators on the 6,000 validation rows per candidate.
- The controlled model source and the latest inspected PR #5 head have the same `src/development/train.py` blob SHA. This source-level comparison does not substitute for a fresh CI run on the latest PR #5 head.

This resolves the specific custom-class serialization defect for the controlled artifact. Subsequent serving compatibility testing verified the same controlled archive under the pinned serving runtime: PR #10 workflow [46155570691](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46155570691) loaded artifact 15260620104 and passed all three real-artifact parity tests. Serving remains a separately integrated component until its implementation is merged into the release branch.

### MDA-02 — train/validation duplicate-group separation

**Current disposition: artifact-level control verified for this handoff; training-interface limitation remains.**

The current Data Engineering bundle supplies row-keyed train and validation duplicate-group sidecars as well as the split-index CSV and split manifest. The sidecar manifest binds the data, train-membership and validation-membership hashes. Independent validation recomputes the source and membership digests and checks group membership against the persisted split evidence. This verifies the supplied controlled handoff, but it does not change the historical observation that the training function's own argument list does not receive both train and validation group vectors.

### MDA-03 — model manifest provenance

**Current disposition: partially mitigated; residual gap remains.**

The controlled artifact has separate model-artifact hashes, split hashes, validation-prediction hash, canonical validation-label hash and run-level provenance. The paired verifier checks prediction rows against the canonical validation labels and persisted split evidence. The model manifests still do not themselves provide a complete, self-contained record of every CV fold assignment and all validation-input content hashes. Keep the residual manifest/fold-provenance finding open until the producer contract carries those exact artifacts or the signed integration envelope binds them.

### MDA-04 — canonical persisted validation labels

**Current disposition: resolved for the controlled artifact handoff.**

The current controlled training artifact contains `data/processed/validation_labels.csv` with canonical `row_key,target` fields. The independent verifier checks prediction row keys and embedded target labels against that separate validation-label file, and verifies ordered validation positions against split evidence. This addresses the earlier absence of persisted canonical row-level truth for the reviewed artifact. No test labels are included or used.

### Scope and remaining cautions

This refresh is a source/artifact audit only. It did not train or refit models, run hyperparameter search, calibrate probabilities, choose a threshold or champion, inspect final-test labels/outcomes, or calculate final-test metrics. The model-development implementation has since been merged into the integrated release branch and passed repository/model checks on its release-aware merge head. A controlled artifact run remains distinct from a champion decision or real serving approval. The full external production specification was still not available in the repository evidence inspected.
