# CreditGuard — Serving and Monitoring Control Review

**Review date:** 29 November 2026  
**Scope:** integrated serving API, operational monitoring interface, and the serving verification follow-up  
**Review status:** integrated into `release/creditguard-integrated` through PR #46 at merge commit `bf3151084f1deef092306597e8ac5a3f067f75b8`; exact-head checks passed.

## Disposition

The serving foundation is suitable for a controlled educational demonstration using synthetic inputs and disposable test artifact bundles. No real model/calibrator pair is presently approved for serving; the system is **not approved for real lending use or production customer scoring**. The principal remaining blockers are owner-controlled model/calibration approval, a cryptographically anchored deployment trust decision, production data governance, and a real monitoring/alerting integration.

## Serving controls verified

- The API accepts the canonical 21 prepared features, rejects unknown/missing fields, validates integer-coded ranges and finite numeric amounts, and keeps `ID`, `SEX` and `MARRIAGE` out of the prediction input.
- The model loader verifies model and calibration artifact hashes, manifest-to-artifact bindings, model identity/version, feature order, supported pipeline type/estimator, class labels, serialization runtime versions, and the calibration manifest's `serving_approved` marker before marking the service ready.
- Startup and reload failures leave readiness unavailable; scoring returns a fail-closed service error when no verified bundle is loaded.
- API-key comparison uses constant-time digest comparison. Rate limiting, request-size limits, inference timeout handling, structured errors, request IDs and bounded-cardinality Prometheus labels are implemented.
- Prediction logging is asynchronous and metadata-only. It does not persist the 21 input features or request bodies. The customer-reference field is HMACed before logging.

## Serving approval and provenance boundary

The calibration manifest is self-consistency checked by the runtime: the loader reads its approval boolean and the expected hashes from that same local manifest. The runtime does not independently verify a detached signature or compare the calibration-manifest digest with an externally protected, owner-approved digest. Therefore `serving_approved: true` is **not, by itself, a cryptographic trust anchor**. The fitted model artifact is deserialized with `joblib` (the calibration mapping is parsed from JSON); therefore, the deployment gate must authenticate the exact approved model and manifest files before loading and must treat an untrusted model bundle as executable input. Likewise, `RISK_BAND_CONFIGURATION=approved` is an operator-supplied status value, not independent evidence of policy approval. Before any real serving deployment, a separate protected deployment gate must verify a signed approval or pin the exact approved calibration-manifest digest from a trusted configuration source; model and calibration directories must remain access-controlled and immutable to the serving identity.

The actual calibration exporter deliberately writes `serving_approved: false`. No trusted reviewer key, real signed handoff, approved model/calibrator pair, approved decision threshold, or champion has been established. Synthetic API and Docker fixtures may set the marker to true only to test the positive readiness path; they do not approve a real artifact. Do not change an actual exported manifest to true merely to make readiness pass.

The serving verification hand-off has been reconciled to the canonical corrected training artifact: run `46134589735`, artifact `15260620104`, archive SHA-256 `8c55a6120edb20ba06135f20638a72c38d00097556d7d33601daa3e2d4074449`. The earlier duplicate run `46135031900` / artifact `15260665457` is not the canonical source. The compatibility check extracts only fitted model files and manifests, then tests API/offline score parity using new synthetic requests; it does not open test outcomes or validation/test prediction rows.

The HMAC reference digest is process-stable only when `CUSTOMER_REF_HASH_SALT` is supplied as a protected secret. Without it, the logger generates a random process-local key, so digests will not correlate across restarts. This fallback does not expose the raw reference, but any deployment that requires consistent pseudonymous linkage must supply a managed secret. Retention, deletion and backup controls remain deployment-owner responsibilities.

## Monitoring findings corrected in this review

1. **No synthetic decision threshold for fairness metrics.** The previous subgroup TPR helper fell back to probability `>= 0.5` when a batch omitted the actual serving decision. That could silently misstate subgroup error rates when the configured model threshold differs. The helper now requires the recorded `decision` column and omits subgroup TPR metrics when it is absent.
2. **Validate operational metrics before alerting.** The previous optional JSON operational metrics path accepted booleans, NaN/infinity and impossible ranges. NaN could pass through comparisons and be classified green. The monitor now requires a JSON object with one or both declared metrics, finite numeric values, `error_rate` in [0, 1], and non-negative `p95_latency_ms`; unknown keys and invalid values fail before report generation.
3. Regression tests cover the missing-decision behavior, explicit decision-based TPR gap, invalid operational metrics and a valid operational-metric alert path.
4. **Reference-anchored statistical diagnostics and support evidence.** Existing reference-binned PSI remains the implemented and configured distribution alert metric. The runner now adds KS effect-size statistics for continuous features and base-2 Jensen–Shannon divergence for the ordinal inputs `EDUCATION` and `PAY_1`–`PAY_6`. Both use finite-support safeguards; ordinal comparisons use reference categories plus an explicit unseen-category bucket. Machine-readable `statistical_diagnostics.json` records values, reference/current support, excluded non-finite counts, applicability, status, configuration and limitations. KS p-values are descriptive only. KS/JS do not create alert colours or alter the existing PSI trigger configuration.
5. **Inconclusive metrics are not fabricated alerts.** A feature with no finite current values now receives a null PSI and an `inconclusive` status; the separate input-quality alert remains responsible for identifying the data-quality issue. Duplicate column names are rejected, duplicate scoring timestamps remain accepted as provenance metadata, and timestamps are not used for temporal-drift inference.
6. **Statistical alerts remain advisory.** The CLI now returns success after generating a report even when existing alert statuses are red; execution/input/configuration failures remain non-zero. This prevents statistical status from becoming an implicit CI/deployment decision gate. No model approval/rejection, decision-policy change or retraining action is implemented.

## Monitoring boundary

The monitor accepts separately governed reference/current CSV or Parquet batches containing all 21 prepared features, actual model probabilities, a single model version and timezone-aware scoring timestamps. It rejects identifiers and raw API SQLite logs. Optional outcome metrics are gated on explicit outcome availability timestamps. The feature-and-score export is **not** generated by the serving API; it must be prepared by an authorised data owner in a controlled environment. Prometheus API metrics are not automatically scraped into the monitoring runner.

The seven scenarios are deterministic synthetic demonstrations, including a categorical-composition shift. Thresholds and sample-support settings remain provisional. The historical dataset does not provide a suitable observation timestamp, so the simulations do not establish real temporal drift. There is no live customer feed, automated alert routing, operational response, governed outcome join, retention job or production monitoring connection. A red alert is advisory and does not automatically stop a deployment or change model parameters.

## Exact verification evidence

The serving follow-up PR #44 is a test/documentation-only change over the integrated API. After the canonical artifact reference was corrected, the final verified PR head was `d986a6e4719887ee300db448f34ea99de0deea3c`; PR #44 was merged at `caf72120e35995d146afddfd302af52208496fac`. Its exact-head workflow runs include:

- [Serving API validation — 46263846782](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46263846782)
- [CreditGuard CI — 46263846806](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46263846806)
- [Calibration-to-serving compatibility — 46263842377](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46263842377)

The API lint/test suite, canonical corrected-artifact parity check, synthetic Docker Compose smoke and whole-repository CI passed at that exact head. The 160-request load result is a bounded synthetic workflow measurement, not a production SLO or capacity guarantee. The artifact compatibility and Docker tests are not approvals of a real calibrator or deployment.

The monitoring corrections were merged through PR #46 at `bf3151084f1deef092306597e8ac5a3f067f75b8`. The final PR head `c0699e077ef54ac43e6c37531daeacaf7ca0d879` passed [CreditGuard CI — 46264499847](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46264499847) and [Serving API validation — 46264499822](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46264499822). No owner-controlled keys, trust-store files, approval flags, production secrets, model artifacts or final-test data were changed.

## Release recommendation

- Keep real scoring disabled until a reviewer-approved, cryptographically anchored model/calibration handoff and risk-band policy exist.
- Keep live monitoring claims blocked until a governed feature/score/outcome feed, external metrics export, access control, retention, alert routing and incident ownership are implemented and tested.
- Keep monitoring thresholds explicitly provisional and retain the simulated marker on all scenario demonstrations.
