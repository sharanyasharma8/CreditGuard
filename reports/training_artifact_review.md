# Real-Data Training Artifact Review

**Review date:** 2026-11-28  
**Repository:** `sharanyasharma8/CreditGuard`  
**Training PR:** [#5](https://github.com/sharanyasharma8/CreditGuard/pull/5)  
**Training branch snapshot:** `91f4431d1409211604242a39ea602fcf98a489c4`  
**Workflow run:** [46064545594 — Real-data model training](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46064545594)  
**Serving contract reviewed:** [PR #10](https://github.com/sharanyasharma8/CreditGuard/pull/10), head `efb87bdc3be810c6e6b9c7d5fccf54875ac35950`  
**Calibration contract reviewed:** [PR #4](https://github.com/sharanyasharma8/CreditGuard/pull/4), head `cdd0893bc721264027f463e8a71a159dff578de2`  
**Data interface reviewed:** [PR #7](https://github.com/sharanyasharma8/CreditGuard/pull/7), head `03a81507efeb03c2085c9adcbf411de204e997c9`

## Supervisory decision

**NO-GO — do not pass this run's artifacts to calibration yet.**

This is an evidence-readiness decision, not a judgement about candidate quality. At the latest GitHub snapshot checked for this review:

- Workflow run `46064545594` was still `in_progress`.
- The step **Train all configured candidates on the training split** was `in_progress`.
- **Capture environment and verify validation exports** and **Upload reproducible training outputs** were both `pending`.
- The run had **zero uploaded artifacts**.

Therefore, no actual model file, manifest, comparison table, validation-prediction Parquet file, MLflow record or run-provenance file from this execution was available for independent inspection. It is not possible to confirm that all three real-data candidate runs completed, that the files exist, or that their actual checksums and row-level exports are correct.

Do not interpret the NO-GO as a failed model result. Re-open this review after the same run has completed and its artifact `creditguard-real-data-model-training` is available. Do not launch a duplicate training run solely to satisfy this review.

## 1. Workflow state and available evidence

The current workflow definition has a six-hour job timeout and the following sequence:

| Step | Latest observed state |
|---|---|
| Checkout model-development branch | Passed |
| Integrate data-preparation branch locally | Passed |
| Set up Python and install development requirements | Passed |
| Lint and complete test suite | Passed |
| Acquire and verify official UCI workbook | Passed |
| Train all configured candidates | **In progress** |
| Capture environment and verify validation exports | Pending |
| Upload reproducible training outputs | Pending |

The artifact endpoint returned an empty list. The job-log download endpoint did not provide readable logs while the job was running. The last workflow metadata update reported by GitHub was `2026-11-27T20:34:26Z`; this review does not infer progress or completion beyond the returned status.

The workflow is configured to upload the three model files and manifests, `reports/tables/model_cv_comparison.csv`, `data/processed/validation_predictions.parquet`, the canonical validation labels and split evidence, MLflow database/artifacts, environment capture, and `reports/training_run_provenance.json`. These are configured output paths, not evidence that the files were produced.

## 2. Candidate coverage and validation export — static contract review only

The training implementation declares the candidate set as:

- `logistic_regression`
- `random_forest`
- `xgboost`

For each candidate, it writes:

- `models/<model_name>.joblib`
- `models/<model_name>.manifest.json`

It then writes:

- `reports/tables/model_cv_comparison.csv`
- `data/processed/validation_predictions.parquet`

The prediction writer emits one row per validation observation per candidate, with the fields `model_name`, `row_key`, `target_label`, `validation_position`, `raw_probability`, `dataset_sha256`, `training_split_sha256` and `validation_split_sha256`. The code checks for all three candidate names, aligned validation row keys and labels, consecutive positions, and finite probabilities in [0, 1].

The workflow's post-training verification additionally requires each candidate to cover every row in `validation_labels.csv`, with matching labels and valid probabilities. It checks each model file against the manifest's artifact checksum and verifies the test-data and validation-search flags.

**Not verified from real outputs:** all three models' completion status, file existence, file sizes, SHA256 values, manifest contents, validation row counts, candidate-specific probability distributions, actual comparison metrics, MLflow run records, and the training provenance hashes. These checks remain pending because the workflow has not reached export or upload.

## 3. Canonical validation-label and test-data boundary

### Validation labels

The data-preparation contract defines `validation_labels.csv` as exactly `row_key,target`, with one row per validation observation and sorted `row_key` values. The training prediction writer uses the aligned `row_keys_validation` and `y_validation` arrays and preserves a zero-based `validation_position`.

The training workflow's post-run check compares the prediction row-key and target-label lists against the canonical CSV lists. That comparison is order-sensitive. The calibration contract is more robust: it validates the canonical key set and joins labels to predictions by `row_key`, while checking that `validation_position` matches the frozen validation ordering. The completed run must pass its workflow check, and the actual Parquet must also pass the calibration contract's key/position/label checks before handoff.

No claim is made here that the predictions match the canonical CSV: the actual files were not available.

### Final test partition

Static code inspection supports a strict test boundary:

- `DataSplits` exposes `X_test` and non-label test metadata, but deliberately does not expose `y_test`.
- `run_training_from_splits` passes only `X_train`, `y_train`, training duplicate-group IDs, `X_validation`, `y_validation` and validation row keys into model training.
- Candidate search and fitting operate on training rows; the shared validation rows are used to produce raw validation probabilities, not to tune the model search.
- The candidate manifest currently records `test_data_accessed: false` and `validation_used_for_search: false`.
- The comparison output records cross-validation metrics. The training code does not calculate or write final test performance metrics.

This is a code-level boundary review. Since the run is incomplete, the actual manifests and provenance record have not yet been inspected. **No final test labels or metrics were examined in this review, and no final test evaluation is authorized.**

## 4. Calibration handoff compatibility

The prediction table's intended schema matches the calibration contract's required `PREDICTION_COLUMNS`. The comparison table is designed to include `model_name`, `status`, `cv_log_loss_mean` and `cv_roc_auc_mean`, which the calibration runner reads. The calibration runner independently checks row-key membership, canonical target agreement, validation position, probability bounds, per-row provenance hashes, and model-manifest hashes.

There is, however, a **blocking manifest-field mismatch**:

- PR #5 writes `test_data_accessed: false` in each model manifest.
- PR #4's `load_verified_training_handoff` requires the exact field `test_split_accessed: false` when validating every candidate manifest.

The calibration verifier compares the required field/value directly. The current PR #5 manifest does not set `test_split_accessed`, so a signed handoff built around these manifests will be rejected even if the training outputs otherwise verify. This must be reconciled between the training and calibration contracts before calibration handoff. This review does not change either implementation.

The calibration runner also requires a supervisor-signed `artifacts/handoff/training_handoff.json`, a trusted key in `config/trusted_supervisor_keys.json`, and the protected `CREDITGUARD_TRUST_STORE_SHA256` value. The reviewed trust-store file currently contains an empty `trusted_supervisor_keys` list. The training workflow uploads `training_run_provenance.json`, but does not itself create the signed supervisor handoff. Calibration therefore remains blocked until the trust-store and approval process is separately completed. This review does not add a trust key, sign a handoff, or authorize calibration.

## 5. Serving API compatibility

The PR #10 loader requires the model manifest to contain `model_name`, `model_version`, `artifact_filename`, `artifact_sha256`, `feature_names_and_order`, `excluded_columns`, `sensitive_attributes_excluded` and `test_data_accessed`. PR #5's manifest-generation code sets these fields. The default model and manifest paths also align:

- `models/<model_name>.joblib`
- `models/<model_name>.manifest.json`

The 21 feature names and their order in the data handoff match the API's `FEATURE_COLUMNS`. The API expects the saved fitted pipeline to expose `predict_proba` and binary classes `0` and `1`.

| Candidate | Static artifact-format assessment |
|---|---|
| Logistic Regression | **Structurally compatible.** The training code saves a fitted scikit-learn preprocessing/model `Pipeline`. Actual checksum, load and prediction parity remain unverified. |
| Random Forest | **Structurally compatible.** The training code saves a fitted scikit-learn preprocessing/model `Pipeline`. Actual checksum, load and prediction parity remain unverified. |
| XGBoost | **Not portable to the current serving image.** The saved object is the custom `development.train.GroupAwareXGBClassifier`, not a plain scikit-learn inference pipeline. The Docker image copies `src/serving` and excludes `src/development`; PR #10 explicitly notes that an artifact referencing this custom class cannot be unpickled there and will fail closed. |

This does not prevent an in-development calibration calculation from using already-exported validation probabilities, but it is a real serving-integration blocker for the XGBoost artifact. Do not work around it by importing development code into the serving image. A later model-artifact handoff should export a serving-portable fitted inference pipeline (preprocessor plus fitted XGBClassifier) or another explicitly agreed portable format, then test it through the real serving loader.

The current calibration implementation in PR #4 emits the portable JSON mapping expected by PR #10: schema `creditguard.calibration.v1`, method, clip and parameters. Its manifest includes the loader's required calibration fields. It deliberately writes `serving_approved: false`; PR #10 requires exactly `true`. That fail-closed flag must remain false until a separate release/governance approval. This review does not approve serving.

## 6. Required checks before changing the decision

After run `46064545594` completes and its artifact is available:

1. Confirm successful completion of training, export verification and artifact upload.
2. Verify all three `.joblib` files and manifests exist; independently recompute each model SHA256 and compare it with the manifest and training provenance.
3. Verify exactly 6,000 validation prediction rows per candidate, unique canonical row keys, one-to-one coverage of `validation_labels.csv`, correct target labels by `row_key`, consistent validation positions and finite probabilities within [0, 1].
4. Confirm the candidate comparison contains all three candidates and only the intended training-CV metrics; verify provenance and split hashes are consistent across manifests and prediction rows.
5. Confirm `test_data_accessed: false` and the absence of any test-label or test-performance output. Reconcile the `test_split_accessed` calibration-contract mismatch before creating any signed calibration handoff.
6. Resolve the empty trusted-supervisor-key gate through its separately reviewed process. Do not self-approve or bypass it.
7. Treat XGBoost's serving portability as a separate issue; a calibration-ready prediction file does not make the XGBoost joblib artifact serving-ready.

## Scope and engineering standard

This review is limited to supervisory inspection and this report. It does not change PR #5 model-development code, PR #10 serving code, PR #4 calibration code or the trust store. It does not select or approve a champion, set empirical acceptance thresholds, sign a calibration handoff, or authorize final test evaluation.

The review adds no dependencies or speculative modules. The outstanding contract changes should be resolved at the narrowest interface boundary and verified with meaningful tests. The implementation and handoff should remain understandable enough for the project owner to explain the purpose of each artifact, manifest field, test boundary and portability decision confidently.
