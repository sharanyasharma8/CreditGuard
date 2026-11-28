# Owner checklist — corrected training handoff and calibration authorization

**Current status:** Awaiting final project-supervisor confirmation of the corrected training run and its paired clean-environment verification. This checklist is preparatory; it does not authorize calibration.

## 1. Confirm the exact corrected training evidence

The supervisor's coordination note designates this controlled pair:

- Training workflow: https://github.com/sharanyasharma8/CreditGuard/actions/runs/46134589735
- Clean-environment verifier: https://github.com/sharanyasharma8/CreditGuard/actions/runs/46135028121
- Corrected model-development source revision: db0e12a2dc0d18d7a3befe2028992bbcc001ecd5
- Duplicate full-training run to ignore: https://github.com/sharanyasharma8/CreditGuard/actions/runs/46135031900

Before handoff generation, the project supervisor must confirm in writing that the designated training run completed successfully and that its paired verifier completed successfully against that exact run and source revision. Record the exact workflow artifact ID and GitHub artifact SHA256 digest. A workflow merely being queued, in progress, or having an artifact uploaded is not sufficient.

Do not use run 46069817208 or any hashes copied from its historical preflight as a substitute for the corrected artifact. Do not use artifacts from the duplicate run.

## 2. Regenerate and independently review the unsigned preflight

After supervisor confirmation and artifact availability, use only the downloaded artifact from the confirmed run. Recompute, do not copy, every hash.

The unsigned preflight must identify the exact training workflow run, source revision, artifact ID, archive SHA256, model/data branch revisions and local integration commit. Its project-relative handoff categories must be exactly:

1. predictions — the full validation prediction Parquet.
2. validation_labels — canonical row_key,target CSV.
3. split_manifest — complete split provenance.
4. split_indices — source-row / canonical-key / split / duplicate-group mapping.
5. cv_metrics — all three candidates' training-only CV comparison.

For each file, verify its path stays inside the project root, it exists, and its freshly computed SHA256 matches the recorded preflight. For each candidate, verify the model artifact and model-manifest file hashes independently.

The reviewer must check:

- Exactly three candidates: Logistic Regression, Random Forest and XGBoost.
- Prediction rows cover every canonical validation row_key exactly once per candidate; every target_label matches the corresponding canonical validation-label row; positions are consecutive and probabilities are finite and within [0, 1].
- Split manifest and split-index rows agree on train/validation/test membership, source-index-to-row-key mapping, membership hashes, row-key hashes, row counts, and duplicate-group isolation. Test membership is structural evidence only; do not read test labels, outcomes or metrics.
- CV comparison contains one trained row per candidate and finite, valid CV log-loss, ROC-AUC and fold-count fields. These are training-only evidence, not a candidate ranking or champion decision.
- Dataset/source-data, training-split and validation-split hashes agree across the provenance record, split manifest, predictions and all three candidate manifests.
- Every candidate manifest has test_data_accessed: false and validation_used_for_search: false, with the expected source integration commit, model run identifier, dataset/train/validation digests, model version and canonical 21-feature order.
- The preflight is labelled preflight_unsigned, contains no signature, and does not claim supervisor verification.

Keep the prior run 46069817208 preflight as historical evidence only. Do not edit its hashes to make it appear current.

## 3. Establish the supervisor public-key trust root

The current config/trusted_supervisor_keys.json intentionally has an empty trusted_supervisor_keys list. The owner must keep the trust check in place.

1. The project supervisor creates an Ed25519 key pair in an approved local or hardware-backed key store. The private signing key remains with the supervisor. **Do not ask the supervisor to send it, do not put it in CI, and never commit it.**
2. The supervisor provides only the raw 32-byte public key, base64-encoded, plus their approved GitHub login. Compute the key ID as the lowercase SHA256 hex digest of the raw 32 public-key bytes (not the base64 text).
3. The owner reviews and merges a separate protected change to config/trusted_supervisor_keys.json adding exactly that approved supervisor login, key ID and public_key_base64. The change must have the required independent approval; no contributor may add their own key or self-approve the trust-root change.
4. After the reviewed trust-store file is committed, compute the digest of its exact bytes, including whitespace and trailing newline:

   sha256sum config/trusted_supervisor_keys.json

5. Store that value as CREDITGUARD_TRUST_STORE_SHA256 in the protected GitHub Environment used for calibration. Configure the Environment with required reviewers and branch restrictions, and ensure the calibration job is explicitly attached to that Environment. The digest is an integrity pin, not a private credential. Any reviewed trust-store change or key rotation requires recomputing and updating the protected digest.

For a local preflight invocation, the same exact value may be exported into the process environment. Never weaken or skip the hash comparison in verify_supervisor_signature.

## 4. Supervisor-signed handoff

Only after reviewing the new unsigned preflight should the supervisor create artifacts/handoff/training_handoff.json with:

- schema_version: 1, status: supervisor_verified, approved supervisor login and key ID.
- A timezone-aware UTC approved_at_utc and an approval reference to the reviewed GitHub PR/review.
- The exact local integration commit used by the candidate manifests.
- Recomputed dataset, training-split and validation-split hashes.
- Exactly the five artifact path/SHA256 records above.
- Exactly the three candidate model identifiers plus model-artifact and model-manifest path/SHA256 records.
- An Ed25519 signature over canonical UTF-8 JSON: sorted keys, compact separators, ensure_ascii=False, with the signature member excluded. The signature is base64-encoded.

The project supervisor signs locally with their private key. Do not commit or transmit the private key. The handoff's self-declared status is not evidence without the trusted public key and protected trust-store digest.

## 5. Explicit authorization and policy approval

A valid signature verifies provenance and supervisor identity; it is not, by itself, permission for a contributor to begin calibration. The project owner must separately record explicit authorization to run calibration after confirming:

- The corrected preflight is accepted.
- The public key is independently trusted and the protected digest matches the exact trust-store file.
- The exact signed handoff verifies and every checksum passes.
- The raw/no-calibration methodology decision in docs/CALIBRATION_METHOD_POLICY_DECISION.md has an approved interpretation.
- FN cost remains 5 and FP cost remains 1.
- Empirical acceptance fields in config/validation_criteria.yaml remain null until owner-approved evidence-based values are registered.

Until then, do not run Platt or isotonic calibration, do not choose a champion, do not set empirical thresholds, do not evaluate test data, and do not approve serving.
