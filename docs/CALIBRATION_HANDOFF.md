# Calibration and champion-selection handoff

## Scope and state

This handoff defines the validation-only calibration contract, synthetic test coverage, portable serving format, threshold methodology and approval gates. It does not change data preparation or model-training code.

Model or calibration approval is not implied by a successful training run. A metadata/checksum preflight may be performed before supervisor approval, but model objects and prediction values must not be used for calibration until the project supervisor has independently reviewed the training outputs and supplied a signed handoff accepted by the trusted-key store.

The repository trust store, `config/trusted_supervisor_keys.json`, intentionally contains an empty `trusted_supervisor_keys` list. Consequently, the real-data runner is blocked until the supervisor adds their public key through an independently reviewed repository change and signs the handoff. A handoff's self-declared status is not sufficient.

The selection criteria are `registered` and synchronized with the data-engineering branch. Their champion rule and simplicity order are preserved exactly. The three empirical acceptance thresholds remain null and unresolved; no champion has been declared.

## Protected execution and public API boundary

Production calibration is invoked only by `scripts/run_calibration.py` inside
`.github/workflows/calibration-production.yml` on protected `main`. The workflow
requests `id-token: write` and targets GitHub Environment `calibration-production`.
The owner must configure that Environment in GitHub settings with required
reviewers and deployment-branch restrictions allowing only protected `main`.
This code change does not create or verify those external settings; they remain
an owner-controlled prerequisite.

The runner uses fixed project-relative handoff and trust-store paths and a
source-controlled SHA256 pin. The CLI does not accept `--trusted-keys`,
`--handoff` or `--project-root`; no local environment variable can set the
production pin. Before prediction or label payloads are read, it verifies the
OIDC token, pinned trust store, Ed25519 handoff signature, five artifact
checksums, model/manifest checksums and candidate provenance/safety fields.

Public `run_calibration_workflow()` rejects caller-supplied DataFrames, and
public `persist_calibrator()` rejects direct persistence. Raw-data calibrator
fitting, cross-fit evaluation, reliability metrics, method comparison,
threshold-cost calculations and candidate ranking also require the same
verifier-issued capability. Its registry is closure-held rather than a
caller-mutable module global, and capability minting re-verifies the GitHub OIDC
JWT instead of trusting caller-provided claims or an approval flag. The
capability is bound to the signed handoff and trust-store digests, all five
producer artifact digests, and each candidate model/manifest digest. The
calculation worker verifies the complete artifact/model digest maps; persistence
checks the model and manifest digests for the candidate being exported.
Synthetic tests use temporary artifacts and keys, with an isolated OIDC
verifier stub in the producer/consumer test and separate RSA-signed OIDC tests.
No test uses production training data or production credentials.

The checked-in trust store remains empty and the real handoff remains unsigned.
No real calibration or serving approval is authorized.

## Input contract

The calibration runner accepts a supervisor-signed JSON file at:

```text
artifacts/handoff/training_handoff.json
```

The file must contain:

- `schema_version: 1` and `status: supervisor_verified`.
- `supervisor_login`, `supervisor_key_id`, `approved_at_utc`, and an approval reference to the reviewed GitHub pull request.
- `training_commit_sha` (the local integration commit referenced by candidate model manifests as `source_git_commit`).
- `training_source_revision` (the original model-development branch revision, retained separately as source provenance).
- `integration_provenance` (a signed object carrying the model/data branch names and SHAs, local integration commit, and controlled training/verifier workflow run IDs, artifact IDs and archive SHA256 digests).
- `hashes.dataset_sha256`, `hashes.training_split_sha256`, and `hashes.validation_split_sha256`.
- An `artifacts` object with exactly `predictions`, `validation_labels`, `split_manifest`, `split_indices`, and `cv_metrics`. Each record has a project-relative `path` and SHA256 digest.
- A `candidates` mapping for every trained candidate. Each entry has `training_model_identifier`, `model_artifact` path/hash, and `model_manifest` path/hash.
- A base64 Ed25519 `signature`.

The signature is calculated over canonical UTF-8 JSON (sorted keys, compact separators, excluding the `signature` member). The public key is raw 32-byte Ed25519 data encoded as base64. Its key ID is the SHA256 digest of those raw public bytes. The trust store maps the key ID to the supervisor login and public key. The production trust-store SHA256 is pinned in reviewed source at `src/development/calibration_security.py`; it is not accepted from a CLI option or local environment variable. An owner-approved key change must update the trust-store file and source pin together through independent review. Private signing keys must never be committed.

The trust-store entry shape is:

```json
{
  "supervisor_login": "approved-supervisor-login",
  "key_id": "64-character SHA256 digest",
  "public_key_base64": "base64-encoded-32-byte-Ed25519-public-key"
}
```

The trust store is the root of trust. Adding a key is an owner-controlled action requiring an independently reviewed repository change and a corresponding source-pin update. The production runner verifies a GitHub-issued OIDC JWT (signature, issuer, audience, lifetime, repository and workflow claims). Its `sub` check uses this repository's immutable GitHub subject format with owner ID `148067297` and repository ID `1474575693, as required for repositories created after July 15, 2026 for this repository, protected `main`, the exact manual-dispatch workflow, and the `calibration-production` GitHub Environment. The approval reference is retained as provenance and checked for GitHub pull-request URL shape; it is not independently fetched or treated as proof of approval by itself.

All artifact paths must resolve inside the project root. The runner verifies every declared checksum before reading its contents. Candidate model manifests must match the signed model name, model artifact digest, dataset digest, training/validation split digests, training run identifier, `training_commit_sha` via the manifest's `source_git_commit`, and `test_data_accessed: false` plus `validation_used_for_search: false`. Model version and exact canonical feature order must be present. `training_source_revision` is a distinct top-level signed provenance field; it must not be substituted for the local integration commit in the manifests. The signed `integration_provenance` object must include `model_branch`, `model_branch_sha`, `data_branch`, `data_branch_sha`, `local_integration_commit`, `training_workflow_run_id`, `training_artifact_id`, `training_archive_sha256`, `verification_workflow_run_id`, `verification_artifact_id`, and `verification_archive_sha256`. The verifier requires the model-branch SHA to equal `training_source_revision` and the local integration SHA to equal `training_commit_sha`.

### Training prediction Parquet schema

The model-training branch writes these columns:

| Field | Meaning |
|---|---|
| `model_name` | Candidate model identifier |
| `row_key` | Stable canonical row key from `row_keys_validation` |
| `target_label` | Binary label copied from the validation split |
| `validation_position` | Zero-based position in the frozen validation order |
| `raw_probability` | Uncalibrated probability in [0, 1] |
| `dataset_sha256` | Source dataset checksum |
| `training_split_sha256` | Frozen training membership checksum |
| `validation_split_sha256` | Frozen validation membership checksum |

The current training writer copies `row_keys_validation` directly into `row_key` and validates that order against the shared validation split. The calibration boundary independently requires the prediction row-key set to match the canonical validation membership and rejects source indices, mixed identifiers or unknown keys. It checks the source-index/row-key pairing in `split_indices.csv` against the split manifest as independent membership evidence.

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

The sidecar manifest contains the model name/version and original model hash, calibration method and artifact hash, selected threshold, provenance hashes, metrics, threshold objective, feature order and version information. It preserves the local integration revision as `source_git_commit` and the original model-branch revision separately as `training_source_revision`; the older `version_info.training_source_commit` field continues to mirror the local integration revision for compatibility. `serving_approved` is written as `false`; this PR does not grant serving approval.

Serving consumes the JSON through `serving.calibration.apply_portable_calibrator`, which follows the same schema and parameter checks as the serving model loader. It uses NumPy only and does not import development-only calibrator classes or load a Python pickle. Synthetic round-trip tests compare exported Platt and isotonic predictions to the fitted development calibrators.

## Reproducible runner

After a supervisor-signed handoff and trusted supervisor key are present:

```bash
python scripts/run_calibration.py
```

The production runner uses fixed project-relative handoff and trust-store paths; it does not accept path overrides for those trust-boundary inputs. If the signed handoff, trusted key, any artifact, checksum, row label or schema field is missing or inconsistent, the runner stops. It does not synthesize missing rows or modify incoming artifacts.

Expected report files under `reports/tables/`:

- `calibration_comparison.csv`
- `calibration_reliability_bins.csv`
- `calibration_oof_predictions.csv`
- `selected_calibration_methods.csv`
- `threshold_cost_comparison.csv`
- `threshold_decision_comparison.csv`
- `development_candidate_selection.csv`

Figures under `reports/figures/` include reliability plots, calibration mapping plots and threshold-cost comparisons.

> **Historical record only:** the run 46069817208 preflight below is retained for audit history. It is not the corrected artifact source and none of its hashes, model identifiers or artifact IDs may be copied into a new handoff.

## Historical preflight record: run 46069817208 (not current source)

The local-integration/UCI training workflow completed successfully on 2026-11-27. Its uploaded artifact bundle is recorded in `reports/training_handoff_preflight_run_46069817208.json`. The bundle digest was verified against GitHub's artifact digest before inspection. The recorded training and data branch heads were `913de830bd61a97b65bc306c532fe51441e0ec80` and `c84f779246088d40124eba9603e298635a4e6e1e`; the local-only integration commit was `b0d55431132db1c44df850b09fd6191943c5d370`.

Preflight findings:

- All three candidate joblib artifact checksums match their model manifests and training provenance. Each model manifest records `test_data_accessed: false`, which is the canonical field enforced by the calibration verifier.
- The comparison CSV contains all three trained candidates and the calibration reader's expected `model_name`, `status`, `cv_log_loss_mean` and `cv_roc_auc_mean` fields.
- The validation prediction Parquet has the expected eight columns: `model_name`, `row_key`, `target_label`, `validation_position`, `raw_probability`, `dataset_sha256`, `training_split_sha256` and `validation_split_sha256`. Its 18,000 rows represent 6,000 validation rows for each of three candidates.
- The successful training workflow's export-verification step compared each candidate's canonical `row_key` sequence and `target_label` sequence row by row with `validation_labels.csv`, and checked consecutive zero-based validation positions and probabilities in [0, 1].
- The canonical validation-label CSV has exactly `row_key,target`, 6,000 rows, and a SHA256 matching the value persisted in the split manifest.
- All 30,000 split-index rows, the three split memberships, their source-index and row-key membership hashes, and duplicate-group isolation were independently checked against the split manifest. Test split membership was treated only as membership evidence; test labels/outcomes and test metrics were not read.
- Dataset/source-data, training-split and validation-split digests agree across the training provenance, split manifest and all three candidate model manifests.

The preflight file records the **exact five artifact categories** required by the signed handoff (`predictions`, `validation_labels`, `split_manifest`, `split_indices`, and `cv_metrics`) with project-relative paths and checked SHA256 values, plus each candidate model and manifest path/hash. It is explicitly unsigned and has `status: preflight_unsigned`; it is not accepted by the calibration runner and does not replace `artifacts/handoff/training_handoff.json`. The supervisor must review the run, populate the trusted-key store through the approved process, create the signed `supervisor_verified` handoff, and provision the protected trust-store checksum before calibration can run.

The actual training-only CV metrics are retained in the bundle and preflight record as provenance. They do not, by themselves, establish the registered development shortlist: that rule also requires validation ROC-AUC proximity and a validation calibration slope in [0.9, 1.1]. The latter must be measured by the signed, validation-only calibration workflow. No calibration result, selected method, operating threshold or champion is declared by this preflight.

## Corrected real-artifact preflight — trust gate still blocked

The controlled training run [46134589735](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46134589735) completed successfully and uploaded artifact [15260620104](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46134589735/artifacts/15260620104), SHA256 `8c55a6120edb20ba06135f20638a72c38d00097556d7d33601daa3e2d4074449`. The paired clean-environment verifier [46135028121](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46135028121) completed successfully and uploaded artifact [15260038480](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46135028121/artifacts/15260038480), SHA256 `0a85e55c22e656149c997f83fb572b0d88a5d3ec374316d1b7704cebe9c5d52e`. Duplicate full-training run 46135031900 remains excluded.

The read-only, unsigned inventory is recorded in [reports/training_handoff_preflight_run_46134589735.json](../reports/training_handoff_preflight_run_46134589735.json). Both archive digests were recomputed locally and matched GitHub's artifact metadata. The five producer files, three model files, three candidate manifest files, provenance, data manifest and MLflow database have recorded SHA256 values. Independent checks passed for the 30,000-row train/validation/test membership ledger, source-index and row-key hashes and mapping, duplicate-group isolation, the 6,000 canonical validation-label rows, three trained CV records and all candidate manifest bindings. The clean verifier reports that all three models loaded in clean processes and that all 6,000 validation predictions per model were reproduced. The producer export verifier reports canonical row-key/label validation. The preflight runtime did not independently decode the Parquet file because PyArrow was unavailable there; the paired verifier used PyArrow 26.0.1 and reports successful prediction parity. This distinction is retained in the JSON report.

### Producer/consumer schema and revision reconciliation

The existing five artifact categories and producer schema remain unchanged: predictions use the canonical eight fields; labels are exactly `row_key,target` and the reader derives `target_label` and `validation_position`; CV comparison includes `model_name,status,cv_folds,cv_log_loss_mean,cv_roc_auc_mean`. No alias or schema rewrite is required.

The source revisions have different meanings and are retained separately. All three model manifests record `source_git_commit=c79791388979f8f40d2722ea1ceb697cca012278`, the local integration commit. The producer provenance and clean verifier record `db0e12a2dc0d18d7a3befe2028992bbcc001ecd5` as the original `phase1/model-development` source revision. The data-engineering source revision is `28c066294de346c32a53f8ac425fa7f2159f3d7d`. The supervisor confirmed this three-way mapping and the unchanged five-artifact contract in PR #5 comment 7238756487. The signed envelope therefore requires `training_commit_sha` for the local integration commit, `training_source_revision` for the model-branch revision, and `integration_provenance.data_branch_sha` for the data-engineering revision. The same object records training run 46134589735 / artifact 15260620104 / archive SHA256 `8c55a6120edb20ba06135f20638a72c38d00097556d7d33601daa3e2d4074449` and verifier run 46135028121 / artifact 15260038480 / archive SHA256 `0a85e55c22e656149c997f83fb572b0d88a5d3ec374316d1b7704cebe9c5d52e`. Neither source value is rewritten.

### External trust dependency

The committed trust store remains intentionally empty (zero trusted supervisor keys). Its current empty-store SHA256 is `48b5404cd1cc5f8898283812a2cb236fc8f6a1e249a6f4f74a625e16e2e4aa29`, matching the current source pin. This is an audit finding, not an approved production key. When the owner approves a supervisor public key, a separately reviewed repository change must update the trust-store bytes and source pin together. The GitHub `calibration-production` Environment must then be configured with required reviewers and branch restrictions; the private signing key remains exclusively with the supervisor. Production code does not read a `CREDITGUARD_TRUST_STORE_SHA256` environment variable.

The corrected preflight remains `preflight_blocked` and unsigned. No signed handoff, calibration result, selected method, real-data threshold, candidate ranking, champion, or serving approval is created. The historical run 46069817208 report remains historical only; duplicate run 46135031900 is not a source.

### Provenance verification boundary

The Ed25519 signature binds the supervisor's declared integration provenance,
workflow run IDs, artifact IDs, archive SHA256 digests and approval-reference
URL to the handoff. The verifier checks required fields, formats and configured
commit relationships before reading prediction/label payloads. It does **not**
query GitHub's Actions API to resolve each workflow/artifact ID or independently
recompute each uploaded archive digest at calibration time; those values remain
signed supervisor assertions, not independently re-fetched GitHub facts. The
approval-reference URL is shape-checked, not queried for review state. Release
claims must retain this limitation unless a separate GitHub provenance verifier
is implemented and exercised.

## Champion selection and approval gates

The registered development rule is preserved verbatim in `config/validation_criteria.yaml`: among candidates within 0.005 validation ROC-AUC of the best, choose the simplest model in the registered order (logistic regression, random forest, XGBoost) whose validation calibration slope is between 0.9 and 1.1. Candidate tuning uses training-only cross-validation with negative log loss as the primary metric.

The workflow can produce a preferred development candidate only from real, verified validation and training-CV metrics; synthetic fixtures do not create project rankings. A preferred development candidate is not a final champion. Independent validation and explicit supervisor approval remain separate gates. All three empirical test-acceptance thresholds remain null and unresolved; they are not passing values and are not filled in by this implementation.

## Current limitations and handoff state

- `config/trusted_supervisor_keys.json` is empty by design. Real calibration is blocked until the owner independently reviews an approved public key and matching source-pin update, configures required reviewers and branch restrictions on the `calibration-production` GitHub Environment, and the supervisor signs the exact artifact handoff.
- The training writer places the canonical `row_keys_validation` values directly in `row_key`. The verified split-index mapping is independent membership evidence; it is not used to translate prediction keys. Candidate model manifests use the canonical safety field `test_data_accessed: false`, matching the training implementation.
- Synthetic tests verify behavior only. They are not model results and are never used to populate project reports.
- No real calibration metrics, selected methods, real thresholds, calibrator files or champion result are available until the verified handoff is supplied and processed.
- Test-set outcomes remain outside the calibration and threshold-selection workflow.
