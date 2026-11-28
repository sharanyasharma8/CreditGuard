# CreditGuard — Real-Data Training and Integration Supervisory Review

**Review date:** 28 November 2026  
**Repository:** `sharanyasharma8/CreditGuard`  
**Training PR:** [#5](https://github.com/sharanyasharma8/CreditGuard/pull/5)  
**Data-preparation PR:** [#7](https://github.com/sharanyasharma8/CreditGuard/pull/7)  
**Calibration PR:** [#4](https://github.com/sharanyasharma8/CreditGuard/pull/4)  
**Independent-validation PR:** [#11](https://github.com/sharanyasharma8/CreditGuard/pull/11)  
**Serving API PR:** [#10](https://github.com/sharanyasharma8/CreditGuard/pull/10)  
**Monitoring PR:** [#12](https://github.com/sharanyasharma8/CreditGuard/pull/12)

## Supervisory disposition

**HOLD — the corrected model export is being retrained and its clean-environment verification is still running. Do not approve calibration, choose a champion, run the final test evaluation, or approve serving.**

The first successful real-data training evidence is valid for its recorded source revision. A later export defect was then fixed in the model-development branch. The replacement training and clean-environment verification are the required evidence for the corrected portable artifacts; until those workflows complete, the corrected artifacts are not verified.

This is an evidence-readiness decision, not a negative model-quality decision.

## 1. Verified real-data training evidence

### Frozen training run 46069817208

- Workflow: [Real-data model training — run 46069817208](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46069817208)
- Status: **completed successfully**
- Model-development source revision: `913de830bd61a97b65bc306c532fe51441e0ec80`
- Uploaded artifact: `creditguard-real-data-model-training`
- Artifact ID: `15234114129`
- Artifact SHA256: `395380f430ec865c05d88d0f3a9c164dbfe6f255ba71f308883378dce72be8b0`
- Data-preparation source revision used by the local integration: `c84f779246088d40124eba9603e298635a4e6e1e`
- Local integration commit recorded in the artifact/preflight: `b0d55431132db1c44df850b09fd6191943c5d370`
- Dataset: UCI Default of Credit Card Clients, historical Taiwan data; 30,000 rows.
- Split: 18,000 training / 6,000 validation / 6,000 test rows.
- Random seed: 42; five `StratifiedGroupKFold` folds for each candidate.

The workflow completed candidate training, validation-export checks and artifact upload. Calibration PR #4 independently downloaded the artifact, checked the archive digest, and ran an unsigned handoff preflight. Its report records matching candidate artifact/manifest hashes, 18,000 raw validation prediction rows (6,000 per candidate), canonical row-key/label alignment, split evidence and duplicate-group isolation. The preflight remains explicitly `preflight_unsigned`; it is not a signed handoff.

### Training cross-validation results

These are **training-only cross-validation** results. They are not held-out validation metrics and do not select a champion.

| Candidate | Mean CV log loss | SD | Mean CV ROC-AUC | SD | Mean train-fold CV log loss | Mean train-fold CV ROC-AUC | Search/refit time |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.465180 | 0.004705 | 0.724758 | 0.010270 | 0.462993 | 0.727102 | 3.65 s |
| Random Forest | 0.426555 | 0.009622 | 0.784523 | 0.011865 | 0.326972 | 0.926741 | 1,896.73 s |
| XGBoost | 0.425370 | 0.008529 | 0.786497 | 0.011345 | 0.410411 | 0.807564 | 378.26 s |

Recorded search configurations:

- Logistic Regression: `model__C=0.1`.
- Random Forest: `max_depth=20`, `max_features=sqrt`, `min_samples_leaf=10`, `n_estimators=400`.
- XGBoost: `colsample_bytree=0.7`, `learning_rate=0.05`, `max_depth=4`, `min_child_weight=5`, `n_estimators=600`, `reg_lambda=10`, `subsample=0.7`.

The Random Forest train-fold versus held-out-fold gap is substantial (mean ROC-AUC 0.9267 versus 0.7845; mean log loss 0.3270 versus 0.4266). Independent validation later corroborated a material generalisation-risk signal, but this is not by itself an automatic failure finding. Do not react by changing hyperparameters without a documented, authorised development task. The XGBoost search's configured `n_estimators=600` is the search setting; the fitted wrapper records its internal `final_n_estimators_` separately.

### Test-data boundary

The source run's manifests record `test_data_accessed: false` and `validation_used_for_search: false`. The training API does not accept test labels. No test metrics, calibration, champion decision or final test evaluation are reported or authorised in this review.

## 2. Independent clean-environment verification — distinguish old and corrected artifacts

### Earlier verification is not verification of run 46069817208

[Run 46069812197](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46069812197) completed successfully, but the verifier definition at the time explicitly checked out source commit `ed0ccc5f1ef4762ba953140686232869cfce986a` and downloaded training run `46064526878`. It therefore verifies the earlier artifact from run 46064526878, not the later artifact from run 46069817208 at `913de830bd61a97b65bc306c532fe51441e0ec80`. The successful status must not be attributed to the later run.

### Corrected XGBoost export and current verification

A real serialization issue was found in the XGBoost export: the exporter attempted to assign to read-only scikit-learn `Pipeline.n_features_in_` / `feature_names_in_` properties. The narrow fix is recorded in commit [`db0e12a`](https://github.com/sharanyasharma8/CreditGuard/commit/db0e12a2dc0d18d7a3befe2028992bbcc001ecd5). The fitted preprocessing/model pipeline now provides its feature metadata naturally.

Checks on that fix passed:

- [Model training checks #46134589737](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46134589737): success.
- [CreditGuard CI #46134589736](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46134589736): success.

The corrected real-data training workflow [#46134589735](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46134589735) was **in progress at review time**, on exact model source revision `db0e12a2dc0d18d7a3befe2028992bbcc001ecd5`. The clean-environment verifier [#46135028121](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46135028121) was also **in progress** and explicitly targets that training run and source revision. It checks a clean Python runtime, model/manifest/provenance hashes, and prediction parity in isolated processes that block imports from the development package.

A second real-data training run, [#46135031900](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46135031900), was also triggered on head `9fbed7d25619ce6848b02a4dbf5a3d5a59fa1d78`. The only difference between `db0e12a` and `9fbed7d` is the verifier workflow file; the model implementation itself is unchanged. The verifier deliberately targets the first controlled run, #46134589735. Do not start another training run just to change report text or workflow metadata.

**Current requirement:** record the corrected run's final outcome and artifact ID/digest, then verify that exact artifact with the clean-environment job. A pending/in-progress workflow is not evidence of success. If the workflow fails, diagnose the failing step and rerun only what is necessary.

## 3. Independent raw-validation review

The independent validation review of the frozen run-46069817208 artifact completed successfully in [workflow #46135145024](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46135145024). Its output is committed on PR #11 as `reports/real_data_validation_review.md` with machine-readable tables.

The review used only the 6,000-row validation partition and raw, uncalibrated candidate probabilities. It verified canonical row-key/label alignment, provenance, prediction bounds, split membership and duplicate-group isolation. No candidate estimator was deserialised or refitted. No test labels, features, predictions or performance were accessed.

Raw validation results:

| Candidate | ROC-AUC | Gini | KS | PR-AUC | Brier |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7162 | 0.4323 | 0.3863 | 0.4976 | 0.1457 |
| Random Forest | 0.7836 | 0.5672 | 0.4394 | 0.5504 | 0.1345 |
| XGBoost | 0.7884 | 0.5768 | 0.4445 | 0.5567 | 0.1332 |

The report identifies the Random Forest generalisation gap as a risk signal and gives 1,000-resample row-bootstrap intervals. Those intervals do not account for repeated-group dependence. No fairness subgroup analysis, challenge-model comparison or feature-based explainability was run because row-aligned validation feature and sensitive-attribute sidecars were not present in the frozen training artifact. These are input limitations, not evidence that the relevant risks are absent.

The validation work did **not** calibrate probabilities, assess calibration, sweep/select thresholds, select a model, or declare a champion. Its prior-prevalence sensitivity table is hypothetical, not evidence of observed population drift.

## 4. Calibration handoff blockers

Calibration PR #4 has already reconciled the manifest safety-field mismatch: the calibration verifier now requires the training manifest's canonical `test_data_accessed: false` field. Its tests reject `true`. It also contains a project-relative, checksum-backed unsigned preflight for run 46069817208.

The following controls remain mandatory:

1. `config/trusted_supervisor_keys.json` currently contains an empty `trusted_supervisor_keys` list. A trusted Ed25519 **public** key must be established by the project owner through a separately reviewed secure process.
2. The protected `CREDITGUARD_TRUST_STORE_SHA256` repository secret must equal the approved trust-store file digest.
3. The signed `artifacts/handoff/training_handoff.json` must bind the exact verified training artifact, source/model manifests, validation labels, predictions, split manifest/index and CV comparison by path and SHA256.
4. The private Ed25519 signing key must never be committed, pasted into a pull request, or included in the artifact. Do not fabricate a signature or bypass the empty trust store.
5. The current preflight points to run 46069817208. After the corrected portable-artifact run is verified, Account 4 must regenerate the preflight against that exact run and artifact rather than reuse stale hashes.
6. The registered threshold costs remain FN=5 and FP=1. Empirical acceptance thresholds in `config/validation_criteria.yaml` remain null; they must not be invented or populated by a contributor without owner approval.

No real calibration run has been authorised here.

## 5. Serving and monitoring readiness

PR #10 provides the serving API contract and fails readiness closed until required real model/calibration artifacts satisfy their manifests. PR #15 supplies a synthetic compatibility test using a portable standard pipeline and calibration JSON; it does not approve a real calibration artifact.

The calibration manifest intentionally records `serving_approved: false`. Keep it false. A real model may not be declared serving-ready merely because the model file loads: the selected model, signed calibration handoff, model/calibrator binding, checksums, feature order, parity and release approval must all pass.

PR #12's governed feature-and-score batch contract and simulated monitoring scenarios are separate from API request logging. The API SQLite prediction log remains metadata-only; no raw customer feature values or identifiers are to be added. Simulated monitor output is not production monitoring, and monitoring thresholds remain provisional.

## 6. Outstanding technical and governance requirements

| Area | Outstanding evidence / action | Owner |
|---|---|---|
| Corrected model export | Complete run #46134589735 and clean verification #46135028121; record exact resulting artifact identity | Model Development |
| Validation inputs | Export only validation model features and separately retained sensitive attributes, keyed by row_key and bound by hashes; no test rows | Data Engineering |
| Data-quality DQ-01 | Assess the 17 size-3/4 duplicate groups' feature/target composition and document disposition; do not change allocator unless a correctness issue is demonstrated | Data Engineering |
| Independent validation | Extend fairness/challenge/explainability and dependence-aware uncertainty analysis when approved validation sidecars are available | Independent Validation |
| Calibration | Regenerate checksum preflight for corrected artifact; keep real calibration blocked until trusted signature and owner approval | Calibration |
| API integration | Test real portable model loading and parity; retain fail-closed behavior and serving_approved=false | Serving API |
| Monitoring | Keep governed batch input separate from API logs; retain provisional thresholds and explicitly simulated scenarios | Serving/Monitoring |
| Release governance | Approve the intended evaluation plan, acceptance criteria, calibration, champion and serving decisions explicitly | Project owner |

## 7. Recommended integration order

1. Complete the corrected model training run and clean-environment verification. Freeze the artifact identity and provenance; do not tune models or run new searches.
2. Complete the validation-only feature and sensitive-attribute sidecar export. Keep sensitive fields separate from the model matrix and do not export test rows/labels for these analyses.
3. Extend the independent validation report with the available fairness, challenge and explainability analyses, and document limitations/uncertainty. Keep calibration and threshold selection out of this package.
4. Regenerate the unsigned calibration preflight from the corrected verified artifact. The owner then establishes the trusted public key and protected trust-store digest and signs the handoff through the secure process. Only after that may the separately approved calibration task proceed.
5. Test the actual portable model through the serving loader and compatibility contract. The calibrator must remain unapproved until governance signs off; API readiness must fail closed.
6. Conduct a project-owner review of DQ-01, acceptance criteria and the evidence package. Only the owner can separately authorise final test evaluation, champion selection and serving approval.
7. Merge PRs in the agreed dependency order only after their interfaces and latest checks are re-reviewed. No PR is merged by this report.

## Engineering standard

Understandability comes before sophistication. Prefer the simplest correct and defensible implementation. Every module must have one clear responsibility, and every important method or engineering decision must have an understandable purpose and documented rationale. Review existing code before proposing additions or dependencies. Avoid speculative features and complexity added merely for appearance. Tests must demonstrate meaningful behaviour and edge cases. Do not sacrifice correctness or mandatory requirements for simplicity.

Before finishing, ask: Can the project owner explain this confidently? Is there a simpler equivalent? Are responsibilities clear? Is the work interview-defensible?

## CI scope

This pull request changes only this Markdown assessment. Its report-integrity check validates the document structure and patch whitespace; model training, artifact provenance and clean-environment verification remain attached to implementation PR #5. The report-integrity check deliberately preserves valid Markdown hard line breaks while checking UTF-8 structure and review-scope markers.
