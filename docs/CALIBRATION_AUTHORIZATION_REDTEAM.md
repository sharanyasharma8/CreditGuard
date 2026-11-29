# Calibration authorization red-team review

## Scope and tested baseline

- Repository: `sharanyasharma8/CreditGuard`
- Base branch: `release/creditguard-integrated`
- Baseline commit: `2f4046ae4a5311d0ffed22b84870469a9c8db11b`
- Test data and keys: synthetic fixtures under pytest temporary directories only
- Real OIDC, network access, production secrets, real calibration, retraining and final-test outcomes: not used

This is a focused implementation review with regression tests. It is not a security certification.

## Reproduced weaknesses and fixes

### HIGH — Trust-store hash/read time-of-check-to-time-of-use race

**Attack scenario:** A writer with access to the calibration workspace replaces `trusted_supervisor_keys.json` after the verifier hashes it but before the verifier reads/parses it. The old sequence could compare the pinned hash of the trusted store, then parse attacker-controlled keys and accept a handoff signed by the attacker's key.

**Previous result:** Reproduced from the code path. The previous implementation hashed and reopened the path.

**Fix:** Read the trust store once, compute the digest over those bytes, and parse that same byte buffer. The verified trust-store digest is carried into the authorization record rather than recomputed by reopening the path.

**Regression evidence:** `tests/unit/test_calibration_contract.py::test_trust_store_replacement_after_hash_cannot_inject_signer`.

**Practical impact:** The trust root can no longer be substituted between its integrity check and use through this file-replacement race. The attack precondition is a concurrent writer in the protected runner workspace; the test uses no production key.

### HIGH — Producer artifact hash/read race

**Attack scenario:** An attacker replaces a signed prediction, label, split or CV artifact after its authorization-time checksum succeeds but before the worker opens the path for parsing. Previously the worker re-hashed the path and later passed that path to pandas, leaving a replacement window.

**Previous result:** Reproduced from the separate hash and parse operations.

**Fix:** The worker reads each producer artifact into a byte snapshot, checks that snapshot against the signed SHA256 value, and passes the same bytes to JSON/CSV/Parquet parsers through in-memory buffers.

**Regression evidence:** `tests/unit/test_calibration_redteam.py::test_artifact_bytes_are_hashed_and_consumed_as_one_snapshot` and `::test_modified_artifact_is_rejected_before_parsing`.

**Practical impact:** A path replacement after the check cannot change the bytes consumed by the worker. A modification before the read is rejected.

### MEDIUM — Candidate manifest hash/read race

**Attack scenario:** A writer changes a candidate manifest after its checksum is verified but before its JSON is parsed. The prior code could therefore populate the authorization snapshot from manifest bytes that did not match the signed manifest digest.

**Previous result:** Reproduced by substituting the candidate `model_version` between the old checksum operation and JSON read.

**Fix:** Resolve, read, hash and parse the same manifest byte snapshot. The verifier retains the verified handoff and manifest metadata in its process-local authorization record.

**Regression evidence:** `tests/unit/test_calibration_contract.py::test_candidate_manifest_replacement_after_hash_is_not_parsed`.

**Practical impact:** Candidate metadata cannot be substituted in the hash/read gap. Model binaries are also checksum-verified before use; calibration does not deserialize those binaries.

## Added adversarial coverage

New focused suite: `tests/unit/test_calibration_redteam.py`.

- Wrong OIDC issuer, audience, expiry and ref type, using synthetic RSA-signed JWTs and a stub JWKS client.
- HTTP, wrong-host, user-info and non-standard-port OIDC endpoint substitution; the test fails if any endpoint reaches `urlopen`.
- Attempted environment-variable override of the source-controlled trust-store digest.
- Forged capabilities created with `object.__new__`, including an attempt to invoke the privileged worker.
- Caller-substituted candidate metadata against a verifier-issued synthetic capability.
- Artifact path replacement after a verified byte snapshot and rejection of pre-read tampering.

Additional tests in `tests/unit/test_calibration_contract.py` exercise the trust-root race, candidate-manifest race, malformed trust-store JSON/structure and an incorrect trust-store pin.

Existing negative tests remain in place and continue to cover invalid JWT signatures, malformed tokens, repository/repository ID/ref/protected-ref/event/environment/workflow/subject claims, local execution without OIDC, missing OIDC configuration, direct capability construction, public raw-DataFrame calibration, direct persistence, modified signed handoffs, modified artifact/model/manifest checksums, empty/unknown supervisor stores and candidate-manifest provenance mismatches. The red-team additions complement rather than replace those tests.

## Protected workflow review

The release-branch workflow is manual-dispatch only, requests `contents: read` and `id-token: write`, restricts the job to the expected repository and `refs/heads/main`, assigns the `calibration-production` environment, checks out `github.sha`, and calls the single protected runner. The runtime verifier independently validates issuer, audience, token lifetime, immutable repository subject/ID, protected main ref, event, environment, exact workflow ref and GitHub-hosted runner.

Repository code cannot prove that GitHub Environment required reviewers/deployment-branch rules or main branch protection are configured. Those remain owner-controlled deployment dependencies and must be verified in GitHub settings before any production dispatch. The workflow and OIDC checks must not be weakened to compensate for missing external settings.

## Remaining owner-controlled dependencies

1. Confirm branch protection for `main`, including appropriate required reviews and restrictions.
2. Configure `calibration-production` with independent required reviewers and deployment restrictions limited to protected `main`.
3. Keep the supervisor trust store empty until the independently approved key and its matching source pin are introduced through a reviewed owner-controlled change.
4. Supply a separately reviewed supervisor-signed handoff for the approved training artifact. This PR does not create one.

The signed provenance still records upstream run/artifact identifiers and archive digests as supervisor assertions; this implementation does not independently re-query GitHub Actions to re-establish those remote records at calibration time.

## Verification

Results will be recorded against the exact PR head after the repository workflows complete. All tests use synthetic data. No real calibration, champion decision, final-test evaluation, serving approval, key provisioning, or change to `main` is performed by this workstream.
