# Owner checklist — corrected training handoff and calibration authorization

**Current status:** Corrected training run 46134589735 and paired clean verifier 46135028121 both completed successfully. The supervisor confirmed the producer contract and three-way revision mapping in PR #5 comment 7238756487. The unsigned read-only preflight is recorded at reports/training_handoff_preflight_run_46134589735.json. Calibration remains blocked by the intentionally empty supervisor trust store, unsigned handoff, and owner-controlled configuration of the protected `calibration-production` GitHub Environment.

## 1. Confirm the exact corrected training evidence

The supervisor's coordination note designates this controlled pair:

- Training workflow: https://github.com/sharanyasharma8/CreditGuard/actions/runs/46134589735
- Clean-environment verifier: https://github.com/sharanyasharma8/CreditGuard/actions/runs/46135028121
- Corrected model-development source revision: db0e12a2dc0d18d7a3befe2028992bbcc001ecd5
- Training artifact: [15260620104](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46134589735/artifacts/15260620104), SHA256 8c55a6120edb20ba06135f20638a72c38d00097556d7d33601daa3e2d4074449
- Clean verifier artifact: [15260038480](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46135028121/artifacts/15260038480), SHA256 0a85e55c22e656149c997f83fb572b0d88a5d3ec374316d1b7704cebe9c5d52e
- Duplicate full-training run to ignore: https://github.com/sharanyasharma8/CreditGuard/actions/runs/46135031900

The designated workflows and artifact digests are now independently confirmed and inventoried in reports/training_handoff_preflight_run_46134589735.json. The owner/supervisor must still explicitly accept the two-revision mapping in Section 4 before signing. A successful workflow is necessary evidence, not supervisor approval.

Do not use run 46069817208 or any hashes copied from its historical preflight as a substitute for the corrected artifact. Do not use artifacts from the duplicate run.

## 2. Regenerate and independently review the unsigned preflight

After supervisor confirmation and artifact availability, use only the downloaded artifact from the confirmed run. Recompute, do not copy, every hash.

The current unsigned preflight records the exact training workflow run, source revision, artifact ID, archive SHA256, model/data branch revisions and local integration commit. Any refreshed preflight must preserve those fields. Its project-relative handoff categories must be exactly:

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
- Every candidate manifest has test_data_accessed: false and validation_used_for_search: false, with source_git_commit equal to the local integration commit c79791388979f8f40d2722ea1ceb697cca012278, model run identifier, dataset/train/validation digests, model version and canonical 21-feature order. The original training source revision db0e12a2dc0d18d7a3befe2028992bbcc001ecd5 is kept separately in signed top-level training_source_revision.
- The preflight is labelled preflight_unsigned, contains no signature, and does not claim supervisor verification.

Keep the prior run 46069817208 preflight as historical evidence only. Do not edit its hashes to make it appear current.

## 3. Establish the supervisor public-key trust root

The current `config/trusted_supervisor_keys.json` intentionally has an empty `trusted_supervisor_keys` list. The production verifier uses a source-controlled SHA256 pin in `src/development/calibration_security.py`; it does not read a locally supplied environment variable or CLI pin. The current empty-store SHA256 is `48b5404cd1cc5f8898283812a2cb236fc8f6a1e249a6f4f74a625e16e2e4aa29`. This only pins the empty file; it is not an approved production trust root. The owner must establish the approved key and source pin through independent review. The repository owner must separately configure the `calibration-production` GitHub Environment with required reviewers and protected-`main` deployment restrictions.

1. The project supervisor creates an Ed25519 key pair in an approved local or hardware-backed key store. The private signing key remains with the supervisor. **Do not ask the supervisor to send it, do not put it in CI, and never commit it.**
2. The supervisor provides only the raw 32-byte public key, base64-encoded, plus their approved GitHub login. Compute the key ID as the lowercase SHA256 hex digest of the raw 32 public-key bytes (not the base64 text).
3. The owner reviews and merges a separate protected change to config/trusted_supervisor_keys.json adding exactly that approved supervisor login, key ID and public_key_base64. The change must have the required independent approval; no contributor may add their own key or self-approve the trust-root change.
4. After the reviewed trust-store file is committed, compute the digest of its exact bytes, including whitespace and trailing newline:

   sha256sum config/trusted_supervisor_keys.json

5. Update `TRUST_STORE_SHA256_PIN` in `src/development/calibration_security.py` to the SHA256 of the exact reviewed trust-store bytes, in the same independently reviewed change that provisions or rotates the key. The pin is source-controlled and cannot be overridden by local process environment or CLI arguments. Keep the GitHub `calibration-production` Environment attached to the production workflow, require independent reviewers, and restrict deployments to protected `main`. The environment approval is the execution gate; the source pin is the trust-store integrity gate.

Do not run the production runner locally. `scripts/run_calibration.py` requires a GitHub-issued OIDC token with claims for the immutable repository subject (owner ID `148067297`, repository ID `1474575693`), the exact repository, protected `main`, manual-dispatch workflow and `calibration-production` Environment. Local invocation and any workflow lacking those claims fail closed. Never weaken or skip the source-pinned trust-store comparison.

## 4. Supervisor-signed handoff

Only after reviewing the new unsigned preflight should the supervisor create artifacts/handoff/training_handoff.json with:

- schema_version: 1, status: supervisor_verified, approved supervisor login and key ID.
- A timezone-aware UTC approved_at_utc and an approval reference to the reviewed GitHub PR/review.
- training_commit_sha: the exact local integration commit c79791388979f8f40d2722ea1ceb697cca012278 used by the candidate manifests as source_git_commit.
- training_source_revision: the original model-development branch revision db0e12a2dc0d18d7a3befe2028992bbcc001ecd5, recorded separately in training provenance and the clean verifier report.
- integration_provenance: a signed object containing model_branch=phase1/model-development, model_branch_sha=db0e12a2dc0d18d7a3befe2028992bbcc001ecd5, data_branch=phase1/data-engineering, data_branch_sha=28c066294de346c32a53f8ac425fa7f2159f3d7d, local_integration_commit=c79791388979f8f40d2722ea1ceb697cca012278, training_workflow_run_id=46134589735, training_artifact_id=15260620104, training_archive_sha256=8c55a6120edb20ba06135f20638a72c38d00097556d7d33601daa3e2d4074449, verification_workflow_run_id=46135028121, verification_artifact_id=15260038480, and verification_archive_sha256=0a85e55c22e656149c997f83fb572b0d88a5d3ec374316d1b7704cebe9c5d52e. The consumer verifies the two commit cross-links; all fields are covered by the supervisor signature.
- Recomputed dataset, training-split and validation-split hashes.
- Exactly the five artifact path/SHA256 records above.
- Exactly the three candidate model identifiers plus model-artifact and model-manifest path/SHA256 records.
- An Ed25519 signature over canonical UTF-8 JSON: sorted keys, compact separators, ensure_ascii=False, with the signature member excluded. The signature is base64-encoded. The complete integration_provenance object is signed along with the existing envelope fields.

The project supervisor signs locally with their private key. Do not commit or transmit the private key. The handoff's self-declared status is not evidence without the trusted public key and protected trust-store digest. The supervisor confirmed the revision mapping and producer contract in PR #5 comment 7238756487. Preserve all three revision roles and the workflow/artifact identities; do not collapse or substitute them.

## 5. Explicit authorization and policy approval

A valid signature verifies provenance and supervisor identity; it is not, by itself, permission for a contributor to begin calibration. The project owner must separately record explicit authorization to run calibration after confirming:

- The corrected preflight is accepted.
- The public key is independently approved and committed, and the source-controlled trust-store pin matches the exact file bytes.
- The exact signed handoff verifies and every checksum passes.
- The raw/no-calibration methodology decision in docs/CALIBRATION_METHOD_POLICY_DECISION.md has an approved interpretation.
- FN cost remains 5 and FP cost remains 1.
- Empirical acceptance fields in config/validation_criteria.yaml remain null until owner-approved evidence-based values are registered.

Until then, do not run Platt or isotonic calibration, do not choose a champion, do not set empirical thresholds, do not evaluate test data, and do not approve serving.
