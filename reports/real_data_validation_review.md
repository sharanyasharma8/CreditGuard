# Historical independent validation review — frozen real-data run 46069817208

**Historical status:** This report is preserved for audit traceability. It describes the superseded training artifact 15234114129 and data artifact 15258679325; its metrics have not been re-labelled as results from the current controlled handoff. The current artifact integrity and validation-only diagnostics are documented in [current_artifact_validation_refresh.md](current_artifact_validation_refresh.md).

**Status:** completed with explicit input limitations  
**Validation branch:** phase2/validation-foundation  
**Source run:** [46069817208](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46069817208)  
**Source artifact:** creditguard-real-data-model-training; ID 15234114129; SHA256 395380f430ec865c05d88d0f3a9c164dbfe6f255ba71f308883378dce72be8b0

## Scope and boundary

This review scores only the frozen 6,000-row validation partition. Raw, uncalibrated probabilities are joined to canonical validation_labels.csv by row_key. Candidate estimators are not deserialized or refit. Split membership metadata is used only to verify provenance, row disjointness and duplicate-group isolation; no test labels, features, predictions or performance are opened or calculated.

No Platt/isotonic calibration, calibration assessment, threshold sweep, threshold selection, model selection or champion declaration is performed. Calibration and decision-threshold work remains with the calibration owner.

## Provenance and integrity

- Run status: completed; training provenance states test_data_accessed=false.
- Source: UCI Machine Learning Repository, dataset 350; raw-file SHA256 30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933; processed-source SHA256 e0950b3b66ead082139f09b01deddf92900bcd0486562bfe01f06cf9a88162f2.
- Split: 30,000 rows; seed 42; 18,000 train / 6,000 validation / 6,000 test. Manifest and split-index metadata pass row and duplicate-group disjointness checks.
- Validation labels: 6,000 rows; SHA256 94ee8fb84cf206e60328a52b206863ad4146d4736b4ea05adeff0ef2a5dd5552; 1,327 defaults and 4,673 non-defaults; row_key unique and ordered exactly as validation membership.
- Candidate predictions: SHA256 793af16d422e81891cfd3ac7ec9c85a12f26bb9a2b6cfd36f170fb7857a0c1d8; exactly 6,000 rows per candidate. Prediction keys/positions and embedded labels match canonical labels by row_key; every probability is finite and in [0,1].
- All three model artifact and manifest checksums match frozen training provenance. Each manifest binds source/train/validation hashes and attests no test access and no validation-driven search.

## Raw validation performance

ROC-AUC measures ranking discrimination; Gini = 2 × ROC-AUC − 1; KS is maximum separation of positive/negative score distributions; PR-AUC is stepwise average precision; Brier is mean squared probability error. Only threshold-free metrics are reported; these scores do not assert calibration.

| Candidate | Rows | Default rate | ROC-AUC | Gini | KS | PR-AUC | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| logistic_regression | 6,000 | 22.12% | 0.7162 | 0.4323 | 0.3863 | 0.4976 | 0.1457 |
| random_forest | 6,000 | 22.12% | 0.7836 | 0.5672 | 0.4394 | 0.5504 | 0.1345 |
| xgboost | 6,000 | 22.12% | 0.7884 | 0.5768 | 0.4445 | 0.5567 | 0.1332 |

### 95% uncertainty intervals

Existing 1,000-resample, seed-42 percentile row bootstrap; it does not account for duplicate-group dependence.

| Candidate | Metric | Estimate | 95% interval |
|---|---|---:|---:|
| logistic_regression | roc_auc | 0.7162 | [0.6983, 0.7332] |
| logistic_regression | pr_auc | 0.4976 | [0.4702, 0.5282] |
| logistic_regression | ks | 0.3863 | [0.3601, 0.4176] |
| logistic_regression | brier_score | 0.1457 | [0.1400, 0.1517] |
| random_forest | roc_auc | 0.7836 | [0.7689, 0.7983] |
| random_forest | pr_auc | 0.5504 | [0.5213, 0.5797] |
| random_forest | ks | 0.4394 | [0.4167, 0.4727] |
| random_forest | brier_score | 0.1345 | [0.1286, 0.1402] |
| xgboost | roc_auc | 0.7884 | [0.7731, 0.8032] |
| xgboost | pr_auc | 0.5567 | [0.5285, 0.5851] |
| xgboost | ks | 0.4445 | [0.4211, 0.4788] |
| xgboost | brier_score | 0.1332 | [0.1272, 0.1393] |

Risk-decile capture/lift values are in tables/real_data_validation_gains_lift.csv.

## Random Forest train-versus-held-out-CV gap

Across five folds, mean training-fold ROC-AUC is 0.9267 versus held-out CV ROC-AUC 0.7845, a gap of 0.1422. Mean training-fold log loss is 0.3270 versus held-out CV log loss 0.4266, a deterioration of 0.0996.

| Fold | Train AUC | Held-out CV AUC | AUC gap | Train log loss | Held-out CV log loss |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.9263 | 0.8033 | 0.1230 | 0.3292 | 0.4115 |
| 2 | 0.9266 | 0.7867 | 0.1400 | 0.3266 | 0.4266 |
| 3 | 0.9278 | 0.7835 | 0.1443 | 0.3265 | 0.4315 |
| 4 | 0.9259 | 0.7832 | 0.1427 | 0.3281 | 0.4226 |
| 5 | 0.9271 | 0.7660 | 0.1612 | 0.3245 | 0.4406 |

Independent validation ROC-AUC is 0.7836; its 95% row-bootstrap interval is [0.7689, 0.7983]. Difference from held-out CV mean is -0.0009.

**Assessment:** the consistently positive per-fold gap is a material generalization-risk signal. Independent validation provides a second estimate but does not identify the cause. This is not, by itself, an automatic model failure determination.

**Stability and hypotheses:** training-fold AUC is tightly clustered (0.9259–0.9278; range 0.0018), while held-out CV AUC varies more (0.7660–0.8033; range 0.0373). Every fold has a positive AUC gap (0.1230–0.1612) and positive log-loss deterioration (0.0823–0.1161). The independently observed validation AUC (0.7836) is only 0.0009 below the held-out CV mean (0.7845). The gap is therefore consistent across folds, while the frozen validation score agrees with the held-out-CV estimate; this is evidence of a persistent train/held-out difference, not an independent-validation collapse.

Two explanations remain hypotheses, not findings about cause: (1) Random Forest capacity/interactions may fit training observations better than unseen observations; the train/CV gap is consistent with this but does not isolate the mechanism. (2) The split review found all 17 size-3/size-4 duplicate-feature groups (55 rows) in training, while validation/test contained only size-2 repeated groups. This representativeness difference could influence generalisation, but its metric impact has not been measured. No feature matrix was available to test either explanation. Random Forest is not automatically rejected, and this review does not request model tuning.

## Follow-on independent validation

### Duplicate-group bootstrap uncertainty

The completed raw validation review above was not repeated. A separate run ([group-bootstrap workflow 46137342503](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46137342503)) used the frozen raw probabilities, canonical validation labels and `duplicate_group_id` from the persisted validation split-index rows. It drew **1,000 valid cluster-bootstrap samples** at 95% confidence with seed 42, using 5,977 unique validation groups across 6,000 rows. Of these, 23 groups contain two rows (46 rows total; 6 of those groups have conflicting labels); the remaining 5,954 groups are singletons. Each draw sampled 5,977 groups with replacement and kept every row belonging to each selected group. Draw size varied from 5,984 to 6,016 rows (mean 5,999.914).

The table compares the existing row-bootstrap interval with the new group-bootstrap interval. The point estimate is identical because both intervals use the same frozen validation observations; the interval widths differ because their resampling units differ.

| Candidate | Metric | Row-bootstrap 95% CI | Group-bootstrap 95% CI | Group / row width |
|---|---|---:|---:|---:|
| logistic_regression | roc_auc | [0.6983, 0.7332] | [0.6979, 0.7342] | 1.040 |
| logistic_regression | pr_auc | [0.4702, 0.5282] | [0.4686, 0.5296] | 1.052 |
| logistic_regression | ks | [0.3601, 0.4176] | [0.3594, 0.4166] | 0.993 |
| logistic_regression | brier_score | [0.1400, 0.1517] | [0.1403, 0.1515] | 0.960 |
| random_forest | roc_auc | [0.7689, 0.7983] | [0.7681, 0.7982] | 1.024 |
| random_forest | pr_auc | [0.5213, 0.5797] | [0.5216, 0.5802] | 1.003 |
| random_forest | ks | [0.4167, 0.4727] | [0.4180, 0.4710] | 0.948 |
| random_forest | brier_score | [0.1286, 0.1402] | [0.1292, 0.1401] | 0.944 |
| xgboost | roc_auc | [0.7731, 0.8032] | [0.7732, 0.8027] | 0.982 |
| xgboost | pr_auc | [0.5285, 0.5851] | [0.5284, 0.5858] | 1.014 |
| xgboost | ks | [0.4211, 0.4788] | [0.4241, 0.4769] | 0.914 |
| xgboost | brier_score | [0.1272, 0.1393] | [0.1279, 0.1389] | 0.913 |

**Interpretation:** group-bootstrap interval widths range from 0.913 to 1.052 times the row-bootstrap widths; they are not uniformly wider. This modest difference is consistent with the fact that only 46 of 6,000 validation rows are in repeated groups. The grouped intervals are the appropriate sensitivity check for the duplicate-feature grouping that is actually persisted, but they do not account for every possible dependence mechanism or population sampling design. Do not describe them as proof that dependence is absent.

Machine-readable outputs: `tables/real_data_validation_group_bootstrap.csv`, `tables/real_data_validation_group_vs_row_bootstrap.csv`, and `real_data_validation_group_bootstrap.json`. The run used training artifact 15234114129 and Data Engineering artifact 15258679325, with hashes recorded in the JSON. The runner explicitly records that test outcomes, training features/labels, sensitive attributes and model objects were not read; no calibration or threshold analysis was performed.

### Data Engineering sidecar availability

The latest inspected Data Engineering export is run 46134112503, artifact 15258679325 (SHA256 `60fa35a2e770b723b5ce6e59ed09fd5c667be9cb27a076c99594afc73802145a`). It contains the split manifest, split-index rows, canonical `validation_labels.csv`, split summary, duplicate-group audit and seed diagnostics. The validation labels and duplicate-group IDs were sufficient for the group bootstrap above.

It does **not** contain persisted train/validation feature matrices, row-level training labels, or separately aligned SEX/MARRIAGE sidecars. AGE is part of the model feature matrix and therefore is not available as a separate persisted subgroup input either. The source DataSplits interface exposes features and sensitive fields in memory, but that is not a portable sidecar export for independent validation. No row-aligned subgroup or feature challenge calculations have been made.

A fail-closed validator is now provided in `src/validation/sidecars.py`. The agreed input shape it enforces is: features keyed by `row_key` with the exact 21 model columns in their canonical order; labels `row_key,target`; sensitive attributes `row_key,SEX,MARRIAGE` (AGE is taken from the feature sidecar); and duplicate groups `row_key,duplicate_group_id`. It aligns shuffled files back to split-manifest order, rejects missing/extra/duplicate/non-canonical keys, rejects feature-order changes and verifies dataset, training-split and validation-split SHA256 provenance. Synthetic tests cover alignment and failure cases. This is a validation contract, not a claim that Data Engineering has already delivered those files.

### Fairness, independent challenge and explainability status

- **Threshold-free subgroup probability diagnostics — prepared, not run:** `subgroup_probability_metrics` reports sample counts, default counts/rates, mean predicted probability, ROC-AUC and Brier score separately for SEX, MARRIAGE and the established AGE bands. It flags groups below the explicit minimum-count setting. The actual attributes and AGE feature values are not yet in persisted sidecars, so no real subgroup metrics are available.
- **Thresholded fairness gaps — not run:** selection rate, TPR/FPR and demographic/equalized-odds gaps require a frozen decision threshold from the calibration owner as well as the absent sensitive sidecars. No threshold was chosen or swept here.
- **Independent Logistic Regression challenger — not run:** it requires training features and labels plus validation features. None are persisted in the Data Engineering artifact. No candidate estimator was loaded and no training was performed.
- **Feature-based explainability/challenge — not run:** grouped permutation, partial dependence, repayment-direction probes and ablation need row-aligned feature matrices. The available model checksums are not a substitute for these inputs; model objects were not deserialized.


## First-pass fairness, sensitivity and explainability record

- **Fairness — not run in the first pass:** no separately retained, row_key-aligned validation SEX/MARRIAGE export or AGE feature sidecar existed in the frozen training artifact.
- **Challenge — not run in the first pass:** independent logistic challenge needs train/validation feature matrices and training labels, which are absent.
- **Sensitivity — partial:** prior-probability-shift helper run for hypothetical prevalences 15%, 22% and 30%; threshold-free outputs are saved in tables/real_data_validation_prior_shift_sensitivity.csv. It is a hypothetical odds adjustment, not observed population change or calibration. Seed stability, numeric noise, missingness, covariate slices and hyperparameter sensitivity need absent feature inputs and/or serving missingness rules. Threshold sweep is deferred.
- **Explainability — not run:** independent logistic coefficients, grouped permutation, partial dependence, repayment-direction probes, ablation and SHAP require aligned feature rows, not present.
- **Calibration and thresholds — deferred:** no Platt/isotonic fitting, calibration slope/intercept, reliability assessment or threshold analysis.

## Sample-size and interpretation limitations

The validation set has 6,000 rows and 1,327 defaults (22.12%). It contains 23 repeated feature groups (46 rows), including 6 groups with conflicting labels. The row bootstrap treats records independently; the separate group bootstrap keeps the persisted duplicate-feature groups intact. Their intervals are similar for this split and are not uniformly wider under group resampling. This does not establish that other sources of dependence are absent; it only shows the effect of this specific duplicate-group sampling unit.

The source training run records local-only integration: the data/model branches were not merged. Results apply to the identified frozen artifact; they are not evidence of an integrated main-branch pipeline.

## Machine-readable outputs

- real_data_validation_review.json
- real_data_validation_group_bootstrap.json
- real_data_validation_extended_status.csv
- tables/real_data_validation_performance.csv
- tables/real_data_validation_confidence_intervals.csv
- tables/real_data_validation_gains_lift.csv
- tables/real_data_validation_prior_shift_sensitivity.csv
- tables/real_data_validation_rf_cv_gap.csv
- tables/real_data_validation_group_bootstrap.csv
- tables/real_data_validation_group_vs_row_bootstrap.csv

**Disposition:** performance and integrity review of the available raw validation predictions is complete. Fairness, challenge and feature-dependent diagnostics remain unsupported by supplied inputs. No candidate is selected or approved.
