# Calibration and champion-selection handoff

## Scope and state

This handoff defines the validation-only calibration contract, synthetic test coverage, portable serving format, threshold methodology and approval gates. It does not change data preparation or model-training code.

No model results are approved by this work. Do not process model files or prediction rows until the project supervisor has independently reviewed the training outputs and supplied a signed handoff accepted by the trusted-key store.

The repository trust store, `config/trusted_supervisor_keys.json`, intentionally contains an empty `trusted_supervisor_keys` list. Consequently, the real-data runner is blocked until the supervisor adds their public key through an independently reviewed repository change and signs the handoff. A handoff's self-declared status is not sufficient.

The validation criteria remain `draft`. No criteria have been registered, no acceptance threshold has been invented, and no champion has been declared.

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

### Prediction Parquet schema

Every validation prediction row must include all of the following fields:

| Field | Meaning |
|---|---|
| `model_name` | Candidate model identifier |
| `row_key` | Stable source-row key |
| `target_label` | Binary target label |
| `raw_probability` | Uncalibrated probability in [0, 1] |
| `validation_position` | Zero-based position in the frozen validation order |
| `dataset_sha256` | Source dataset checksum |
| `training_split_sha256` | Frozen training membership checksum |
| `validation_split_sha256` | Frozen validation membership checksum |
| `validation_labels_sha256` | Canonical row-level validation-label file checksum |
| `split_manifest_sha256` | Split manifest checksum |
| `model_manifest_sha256` | Candidate model manifest checksum |

No alias such as `probability_raw`, `row_index` or `y_true` is silently accepted by the calibration boundary. Each candidate must have every canonical validation row exactly once. Duplicate, missing or unexpected row keys, duplicate/mismatched positions, non-binary labels, non-finite/out-of-range probabilities, mixed hashes, unrecognized candidates or inconsistent model-manifest hashes are rejected.

The artifact may be shuffled. Integrity checks map records by `row_key`, then verify that the recorded validation position and target label match the canonical evidence for that key. File order is not used as a substitute for row identity.

### Canonical validation-label evidence

The signed `validation_labels` artifact is a CSV with:

```text
row_key,target_label,validation_position
```

It must cover the saved validation membership exactly once, include both target classes, and use contiguous zero-based validation positions. The runner verifies every candidate's `target_label` against this row-level evidence, not merely against aggregate target counts.

Duplicate-group IDs are taken from the persisted split index and joined to the canonical validation row keys. The split manifest, row index and signed handoff must agree on source and membership hashes. All three partition membership hashes and duplicate-group isolation are checked. Test membership keys are used only as split evidence; test labels and test outcomes are not loaded, used or evaluated.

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

The JSON artifact uses `creditguard.portable-calibrator`, schema version 1. It includes:

- Method and parameters: Platt intercept/slope, or isotonic X/Y thresholds.
- Probability input schema and clipping value.
- Prediction schema.
- Threshold, objective, cost assumptions and search values.
- Model name/version, model artifact and model-manifest checksums, training identifier and feature order.
- Dataset, train, validation, validation-label, split-manifest and prediction checksums.
- Out-of-fold metrics, duplicate-group/fold counts and final fit scope.
- Python/dependency versions, random seed, training commit and export timestamp.

The sidecar manifest records the JSON artifact SHA256 plus the model, model-manifest, dataset, split, label and prediction identifiers/hashes.

Serving code consumes this JSON through `serving.calibration.apply_portable_calibrator`. It uses only NumPy and the JSON mapping; it does not import development-only calibrator classes or load a Python pickle. Round-trip tests compare portable Platt and isotonic outputs with their fitted development calibrators.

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

The proposed development rule remains the one recorded in project criteria: among models within 0.005 validation ROC-AUC of the best, prefer the simplest candidate whose calibration slope is between 0.9 and 1.1. The current `config/validation_criteria.yaml` is `draft`; the workflow writes a blocked selection report and does not rank or approve a candidate.

Even after criteria are registered by the project supervisor, a preferred development candidate is not a final champion. Independent validation and explicit supervisor approval remain separate gates. Null test-acceptance thresholds are unresolved; they are not passing values and are not filled in by this implementation.

## Current limitations and handoff state

- `config/trusted_supervisor_keys.json` is empty by design. Real calibration is blocked until the supervisor establishes the trust root and signs the exact artifact handoff.
- The existing project training interface may emit an older prediction schema. This calibration branch does not edit training or data-preparation code and does not silently translate that schema. The supervisor-coordinated handoff must provide the canonical row-key/label/hash contract above.
- Synthetic tests verify behavior only. They are not model results and are never used to populate project reports.
- No real calibration metrics, selected methods, real thresholds, calibrator files or champion result are available until the verified handoff is supplied and processed.
- Test-set outcomes remain outside the calibration and threshold-selection workflow.
