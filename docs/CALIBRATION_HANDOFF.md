# Calibration and champion-selection handoff

## Scope and state

This handoff defines the validation-only calibration contract, synthetic test coverage, portable serving format, threshold methodology and approval gates. It does not change data preparation or model-training code.

No model results are approved by this work. Do not process model files or prediction rows until the project supervisor has independently reviewed the training outputs and supplied a signed handoff accepted by the trusted-key store.

The repository trust store, `config/trusted_supervisor_keys.json`, intentionally contains an empty `trusted_supervisor_keys` list. Consequently, the real-data runner is blocked until the supervisor adds their public key through an independently reviewed repository change and signs the handoff. A handoff's self-declared status is not sufficient.

The selection criteria are `registered` and synchronized with the data-engineering branch. Their champion rule and simplicity order are preserved exactly. The three empirical acceptance thresholds remain null and unresolved; no champion has been declared.

## Input contract

The calibration runner accepts a supervisor-signed JSON file at:

```text
artifacts/handoff/training_handoff.json
```

The file must contain:

- `schema_version: 1` and `status: supervisor_verified`.
- `supervisor_login`, `supervisor_key_id`, `approved_at_utc`, and an approval reference to the reviewed GitHub pull request.
- `training_commit_sha`.
- `hashes.dataset_sha256`, `hashes.training_split_sha256`, and `hashes.validation_split_sha256`.
- An `artifacts` object with exactly `predictions`, `validation_labels`, `split_manifest`, `split_indices`, and `cv_metrics`. Each record has a project-relative `path` and SHA256 digest.
- A `candidates` mapping for every trained candidate. Each entry has `training_model_identifier`, `model_artifact` path/hash, and `model_manifest` path/hash.
- A base64 Ed25519 `signature`.

The signature is calculated over canonical UTF-8 JSON (sorted keys, compact separators, excluding the `signature` member). The public key is raw 32-byte Ed25519 data encoded as base64. Its key ID is the SHA256 digest of those raw public bytes. The trust store maps the key ID to the supervisor login and public key. The runner also requires the protected environment variable `CREDITGUARD_TRUST_STORE_SHA256` to match the exact trust-store file checksum, preventing an unreviewed branch edit from introducing a different trusted key list. Private signing keys must never be committed.

The trust-store entry shape is:

```json
{
  "supervisor_login": "approved-supervisor-login",
  "key_id": "64-character SHA256 digest",
  "public_key_base64": "base64-encoded-32-byte-Ed25519-public-key"
}
```

The trust store is the root of trust. Adding a key is an approval-controlled supervisor action, not a contributor convenience. The approval reference is retained as provenance and checked for GitHub pull-request URL shape. Signature verification is performed locally using the trusted key; the URL is not independently fetched or treated as proof of an approval by itself.

All artifact paths must resolve inside the project root. The runner verifies every declared checksum before reading its contents. Candidate model manifests must match the signed model name, model artifact digest, dataset digest, training/validation split digests, training run identifier, training commit and `test_split_accessed: false`. Model version and feature order must be present.

### Training prediction Parquet schema

The model-training branch writes these columns:

| Field | Meaning |
|---|---|
| `model_name` | Candidate model identifier |
| `row_key` | Source index value in the current training writer; see the compatibility mapping below |
| `target_label` | Binary label copied from the validation split |
| `validation_position` | Zero-based position in the frozen validation order |
| `raw_probability` | Uncalibrated probability in [0, 1] |
| `dataset_sha256` | Source dataset checksum |
| `training_split_sha256` | Frozen training membership checksum |
| `validation_split_sha256` | Frozen validation membership checksum |

**Canonical row-key compatibility:** the current training writer populates its `row_key` column from `X_validation.index`, which is the source row index. The data pipeline's actual stable key is the separate `row_keys_validation` value. To avoid changing training or data-preparation scope in this PR, calibration uses the signed `split_indices.csv` mapping from `source_row_index` to canonical `row_key`, after verifying it against both the split manifest's ordered source indices and ordered row keys. The reader accepts either a fully canonical set of row keys or a complete source-index set; mixed, incomplete or unknown identifiers are rejected. All internal calibration rows use canonical row keys.

The canonical `validation_labels.csv` contract is exactly `row_key,target`. It is checked row by row. Candidate `target_label` is joined to that file by canonical row key and must match the corresponding target; the file's sort order is irrelevant. `validation_position` is derived from the frozen validation order in the split manifest and checked against every candidate prediction. Label class counts alone are never used as evidence.

The candidate comparison table uses `model_name,status,cv_log_loss_mean,cv_roc_auc_mean`; calibration reads these field names directly. The handoff checksum covers each artifact, including the labels CSV and split manifest. Their hashes are not fabricated as extra prediction-row columns.

Each candidate must have every validation row exactly once. Duplicate, missing or unexpected row keys, mismatched positions or labels, non-binary labels, non-finite/out-of-range probabilities, mixed dataset/split hashes and unrecognized candidates are rejected. Predictions can be shuffled because identity is resolved by key and position, not file row order.

Duplicate-group IDs are taken from the persisted split index and joined to canonical validation row keys. The split manifest, row index and signed handoff must agree on source and membership hashes. All partition membership hashes and duplicate-group isolation are checked. Test membership keys are used only as split evidence; test labels and test outcomes are not loaded, used or evaluated.

## Calibration and evaluation

Platt scaling is fitted to logits of clipped raw probabilities. Isotonic regression is fitted to clipped raw probabilities with monotone increasing output.

Calibration comparisons report raw, Platt and isotonic log loss, Brier score, ROC-AUC, calibration intercept/slope and expected calibration error (ECE). Reliability-bin tables and plots are produced.

Platt and isotonic comparisons use `StratifiedGroupKFold` with duplicate-group IDs. An identical validation feature group cannot occur in both a fold's calibration-fit rows and its held-out rows. Every validation row receives exactly one out-of-fold calibrated prediction.

Raw probabilities are measured on the frozen validation rows. Platt/isotonic diagnostics are computed on group-held-out out-of-fold predictions. Only after that comparison is a final calibrator fitted on the complete designated validation split. The final fit is recorded separately from the out-of-fold metrics.

A method is selected only when Platt and isotonic have one unique common winner on both log loss and Brier score. A tie or disagreement is recorded as review-required; it does not trigger an invented tie-break.

**Methodology item for supervisor review:** Raw probabilities are included as the held-out benchmark and are reported beside both calibrated methods, but raw/no-calibration is not currently eligible in the Platt/isotonic method selector. The project criteria do not state whether an identity/no-calibration outcome should be selectable, nor do they define a separate requirement that the selected calibrator outperform raw on both metrics. The supervisor should confirm this policy before interpreting real-data selected-method reports. No additional empirical threshold or tie-break is introduced by this implementation.

## Threshold selection

The registered assumptions are fixed:

- False-negative cost: 5.
- False-positive cost: 1.
- Thresholds: 0.10, 0.20, …, 0.90.

The workflow rejects a configuration that changes those costs. For raw, Platt and isotonic out-of-fold probabilities it reports, at every threshold, TN, FP, FN, TP, precision, recall, specificity, F1, accuracy, total expected cost and average expected cost.

The selected point minimises average weighted cost. Exact cost ties are resolved by the threshold nearest 0.50, then the higher threshold. Reports include the 0.50 operating point and the selected point, along with the cost assumptions and rationale. A chosen threshold is a validation development operating point, not an approval or lending policy.

## Portable calibration artifacts

The final calibrator is exported as:

```text
models/calibrated/{model_name}_calibrator.json
models/calibrated/{model_name}_calibration_manifest.json
```

The JSON artifact now matches the serving loader's established contract exactly:

```json
{
  "schema_version": "creditguard.calibration.v1",
  "method": "platt",
  "clip": 0.000001,
  "parameters": {
    "intercept": -0.2,
    "slope": 1.1
  }
}
```

For isotonic calibration, `parameters` contains equally sized, finite, in-range `x_thresholds` and `y_thresholds`; X must be strictly increasing and Y non-decreasing. Identity mappings are accepted by the serving consumer as `method: "none"` with empty parameters, but this calibration workflow exports the selected Platt or isotonic mapping only.

The sidecar manifest contains the model name/version and original model hash, calibration method and artifact hash, selected threshold, provenance hashes, metrics, threshold objective, feature order and version information. `serving_approved` is written as `false`; this PR does not grant serving approval.

Serving consumes the JSON through `serving.calibration.apply_portable_calibrator`, which follows the same schema and parameter checks as the serving model loader. It uses NumPy only and does not import development-only calibrator classes or load a Python pickle. Synthetic round-trip tests compare exported Platt and isotonic predictions to the fitted development calibrators.

## Reproducible runner

After a supervisor-signed handoff and trusted supervisor key are present:

```bash
python scripts/run_calibration.py
```

Optional paths can be supplied with `--project-root`, `--handoff` and `--trusted-keys`. If the signed handoff, trusted key, any artifact, checksum, row label or schema field is missing or inconsistent, the runner stops. It does not synthesize missing rows or modify incoming artifacts.

Expected report files under `reports/tables/`:

- `calibration_comparison.csv`
- `calibration_reliability_bins.csv`
- `calibration_oof_predictions.csv`
- `selected_calibration_methods.csv`
- `threshold_cost_comparison.csv`
- `threshold_decision_comparison.csv`
- `development_candidate_selection.csv`

Figures under `reports/figures/` include reliability plots, calibration mapping plots and threshold-cost comparisons.

## Champion selection and approval gates

The registered development rule is preserved verbatim in `config/validation_criteria.yaml`: among candidates within 0.005 validation ROC-AUC of the best, choose the simplest model in the registered order (logistic regression, random forest, XGBoost) whose validation calibration slope is between 0.9 and 1.1. Candidate tuning uses training-only cross-validation with negative log loss as the primary metric.

The workflow can produce a preferred development candidate only from real, verified validation and training-CV metrics; synthetic fixtures do not create project rankings. A preferred development candidate is not a final champion. Independent validation and explicit supervisor approval remain separate gates. All three empirical test-acceptance thresholds remain null and unresolved; they are not passing values and are not filled in by this implementation.

## Current limitations and handoff state

- `config/trusted_supervisor_keys.json` is empty by design. Real calibration is blocked until the supervisor establishes the trust root and signs the exact artifact handoff.
- The current training prediction writer labels source indices as `row_key`; calibration reconciles that documented field through the verified split-index mapping and validates every row against canonical `validation_labels.csv`. Training and data-preparation code remain unchanged in this PR.
- Synthetic tests verify behavior only. They are not model results and are never used to populate project reports.
- No real calibration metrics, selected methods, real thresholds, calibrator files or champion result are available until the verified handoff is supplied and processed.
- Test-set outcomes remain outside the calibration and threshold-selection workflow.
