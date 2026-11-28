# Independent validation review — frozen real-data run 46069817208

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

## Fairness, challenge, sensitivity and explainability

- **Fairness — not run:** no separately retained, row_key-aligned validation SEX/AGE export exists in the frozen artifact. Sensitive-field exclusion from model features does not supply subgroup evidence.
- **Challenge — not run:** independent logistic challenge and candidate replication need train/validation feature matrices and training labels, which are absent.
- **Sensitivity — partial:** prior-probability-shift helper run for hypothetical prevalences 15%, 22% and 30%; threshold-free outputs are saved in tables/real_data_validation_prior_shift_sensitivity.csv. It is a hypothetical odds adjustment, not observed population change or calibration. Seed stability, numeric noise, missingness, covariate slices and hyperparameter sensitivity need absent feature inputs and/or serving missingness rules. Threshold sweep is deferred.
- **Explainability — not run:** independent logistic coefficients, grouped permutation, partial dependence, repayment-direction probes, ablation and SHAP require aligned feature rows, not present.
- **Calibration and thresholds — deferred:** no Platt/isotonic fitting, calibration slope/intercept, reliability assessment or threshold analysis.

## Sample-size and interpretation limitations

The validation set has 6,000 rows and 1,327 defaults (22.12%). It contains 23 repeated feature groups (46 rows), including 6 groups with conflicting labels. Row bootstrap treats records independently; nominal intervals may be optimistic when repeated rows are dependent.

The source training run records local-only integration: the data/model branches were not merged. Results apply to the identified frozen artifact; they are not evidence of an integrated main-branch pipeline.

## Machine-readable outputs

- real_data_validation_review.json
- tables/real_data_validation_performance.csv
- tables/real_data_validation_confidence_intervals.csv
- tables/real_data_validation_gains_lift.csv
- tables/real_data_validation_prior_shift_sensitivity.csv
- tables/real_data_validation_rf_cv_gap.csv

**Disposition:** performance and integrity review of the available raw validation predictions is complete. Fairness, challenge and feature-dependent diagnostics remain unsupported by supplied inputs. No candidate is selected or approved.
