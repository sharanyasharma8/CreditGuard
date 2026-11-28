# Account 5 — Development Candidate and Full Fairness Assessment

**Disposition:** development candidate evidence completed. This report does not name a production champion, certify fairness or recommend an operating threshold.

## Controlled provenance and scope

- Specialist source head: `7fdba345410b7011d2acebef27be03d11cdc4081`; workflow run `46190416539` (attempt `1`); output artifact `15280484607`, SHA256 `4f90f6413f987c64a0d074cdd7324fa7d1407a79d49be04674cda0f1a9a9b30c`.
- Training run/artifact: 46134589735 / 15260620104; archive SHA256 8c55a6120edb20ba06135f20638a72c38d00097556d7d33601daa3e2d4074449.
- Data Engineering run/artifact: 46147611839 / 15264840781; archive SHA256 16d5becb2cd61f3465dab719b6f45b59d2d775a78df8a990660045aa615b33ca.
- Dataset/training split/validation split SHA256: e0950b3b66ead082139f09b01deddf92900bcd0486562bfe01f06cf9a88162f2 / cd6ce7af97867230e4e6754a2f422ceaa44785642c867deb66911056fb61d5b8 / c45be8fe273c8d300d2d454a888b8a53cd285302b464ef3eb7bc7b1be2116b1b.
- Runtime: {"joblib": "1.6.0", "numpy": "2.4.6", "pandas": "3.1.1", "python": "3.11.18", "scikit_learn": "1.9.1", "statsmodels": "0.14.6", "xgboost": "3.2.0"}.
- 18,000 training rows; 6,000 validation rows; validation defaults/non-defaults 1,327/4,673.
- Only train and validation sidecars were loaded. No final-test labels, outcomes, predictions or metrics were read.

## Part A — registered candidate decision

The registered rule is unchanged: training-only CV negative log loss primary; candidates within 0.005 of the best validation ROC-AUC; converged raw validation calibration slope in [0.9, 1.1]; then Logistic Regression → Random Forest → XGBoost.

| Candidate | CV negative log loss (higher is better) | CV ROC-AUC | Validation ROC-AUC | Raw intercept | Raw slope | Converged | AUC tolerance | Slope gate |
|---|---:|---:|---:|---:|---:|---|---|---|
| logistic_regression | -0.465180 | 0.724758 | 0.716171 | -0.0356 | 0.9697 | True | False | True |
| random_forest | -0.426555 | 0.784523 | 0.783576 | -0.0024 | 1.0094 | True | True | True |
| xgboost | -0.425370 | 0.786497 | 0.788417 | 0.0105 | 1.0157 | True | True | True |

**Development candidate:** random_forest. This is not a production champion.

## Part B — full subgroup-risk assessment

- Required groupings: SEX and all four AGE_BAND groups. MARRIAGE is retained as an additional diagnostic grouping.
- Fixed 17-threshold diagnostic grid: 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90.
- Duplicate-group bootstrap: 1,000 resamples, seed 42, 5,977 clusters including 23 repeated clusters.
- Threshold metrics include selection rate, TPR, FPR and precision with n, positive/negative counts and percentile cluster-bootstrap intervals.
- Threshold-free risk profiles include ROC-AUC, mean predicted default probability and observed default rate with duplicate-group-bootstrap intervals.
- DP difference is the range of subgroup selection rates. EO difference is the maximum of the subgroup TPR range and FPR range. Both have threshold-specific cluster-bootstrap intervals.

### Threshold-dependent subgroup metrics

Each row summarizes the minimum-to-maximum estimate over the complete 17-cutoff diagnostic grid. The underlying CSV/JSON retains each individual threshold estimate and its duplicate-group-bootstrap 95% interval; this summary does not select a threshold.

| Model variant | Grouping | Group | Metric | n | Defaults | Non-defaults | Estimate min–max | Thresholds | Unstable |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| logistic_regression__age_excluded | AGE_BAND | 30_39 | false_positive_rate | 2249 | 437 | 1812 | 0.0006–0.7621 | 17 | 0 |
| logistic_regression__age_excluded | AGE_BAND | 30_39 | precision | 2249 | 437 | 1812 | 0.0000–0.7778 | 17 | 2 |
| logistic_regression__age_excluded | AGE_BAND | 30_39 | selection_rate | 2249 | 437 | 1812 | 0.0004–0.7817 | 17 | 0 |
| logistic_regression__age_excluded | AGE_BAND | 30_39 | true_positive_rate | 2249 | 437 | 1812 | 0.0000–0.8627 | 17 | 0 |
| logistic_regression__age_excluded | AGE_BAND | 40_49 | false_positive_rate | 1261 | 290 | 971 | 0.0010–0.7693 | 17 | 0 |
| logistic_regression__age_excluded | AGE_BAND | 40_49 | precision | 1261 | 290 | 971 | 0.2604–0.8462 | 17 | 0 |
| logistic_regression__age_excluded | AGE_BAND | 40_49 | selection_rate | 1261 | 290 | 971 | 0.0040–0.8010 | 17 | 0 |
| logistic_regression__age_excluded | AGE_BAND | 40_49 | true_positive_rate | 1261 | 290 | 971 | 0.0138–0.9069 | 17 | 0 |
| logistic_regression__age_excluded | AGE_BAND | 50_plus | false_positive_rate | 573 | 155 | 418 | 0.0024–0.7751 | 17 | 0 |
| logistic_regression__age_excluded | AGE_BAND | 50_plus | precision | 573 | 155 | 418 | 0.3017–0.7843 | 17 | 1 |
| logistic_regression__age_excluded | AGE_BAND | 50_plus | selection_rate | 573 | 155 | 418 | 0.0035–0.8098 | 17 | 0 |
| logistic_regression__age_excluded | AGE_BAND | 50_plus | true_positive_rate | 573 | 155 | 418 | 0.0065–0.9032 | 17 | 0 |
| logistic_regression__age_excluded | AGE_BAND | under_30 | false_positive_rate | 1917 | 445 | 1472 | 0.0014–0.8804 | 17 | 0 |
| logistic_regression__age_excluded | AGE_BAND | under_30 | precision | 1917 | 445 | 1472 | 0.0000–0.7373 | 17 | 1 |
| logistic_regression__age_excluded | AGE_BAND | under_30 | selection_rate | 1917 | 445 | 1472 | 0.0010–0.8951 | 17 | 0 |
| logistic_regression__age_excluded | AGE_BAND | under_30 | true_positive_rate | 1917 | 445 | 1472 | 0.0000–0.9438 | 17 | 0 |
| logistic_regression__age_excluded | MARRIAGE | 1 | false_positive_rate | 2776 | 654 | 2122 | 0.0000–0.7738 | 17 | 0 |
| logistic_regression__age_excluded | MARRIAGE | 1 | precision | 2776 | 654 | 2122 | 0.2614–1.0000 | 17 | 1 |
| logistic_regression__age_excluded | MARRIAGE | 1 | selection_rate | 2776 | 654 | 2122 | 0.0007–0.8008 | 17 | 0 |
| logistic_regression__age_excluded | MARRIAGE | 1 | true_positive_rate | 2776 | 654 | 2122 | 0.0031–0.8884 | 17 | 0 |
| logistic_regression__age_excluded | MARRIAGE | 2 | false_positive_rate | 3133 | 653 | 2480 | 0.0020–0.8230 | 17 | 0 |
| logistic_regression__age_excluded | MARRIAGE | 2 | precision | 3133 | 653 | 2480 | 0.2272–0.7312 | 17 | 0 |
| logistic_regression__age_excluded | MARRIAGE | 2 | selection_rate | 3133 | 653 | 2480 | 0.0026–0.8430 | 17 | 0 |
| logistic_regression__age_excluded | MARRIAGE | 2 | true_positive_rate | 3133 | 653 | 2480 | 0.0046–0.9188 | 17 | 0 |
| logistic_regression__age_excluded | MARRIAGE | 3 | false_positive_rate | 91 | 20 | 71 | 0.0000–0.9155 | 17 | 17 |
| logistic_regression__age_excluded | MARRIAGE | 3 | precision | 91 | 20 | 71 | 0.0000–0.6250 | 17 | 17 |
| logistic_regression__age_excluded | MARRIAGE | 3 | selection_rate | 91 | 20 | 71 | 0.0000–0.9231 | 17 | 17 |
| logistic_regression__age_excluded | MARRIAGE | 3 | true_positive_rate | 91 | 20 | 71 | 0.0000–0.9500 | 17 | 17 |
| logistic_regression__age_excluded | SEX | 1 | false_positive_rate | 2402 | 590 | 1812 | 0.0022–0.8124 | 17 | 0 |
| logistic_regression__age_excluded | SEX | 1 | precision | 2402 | 590 | 1812 | 0.2727–0.7619 | 17 | 0 |
| logistic_regression__age_excluded | SEX | 1 | selection_rate | 2402 | 590 | 1812 | 0.0025–0.8426 | 17 | 0 |
| logistic_regression__age_excluded | SEX | 1 | true_positive_rate | 2402 | 590 | 1812 | 0.0034–0.9356 | 17 | 0 |
| logistic_regression__age_excluded | SEX | 2 | false_positive_rate | 3598 | 737 | 2861 | 0.0003–0.7955 | 17 | 0 |
| logistic_regression__age_excluded | SEX | 2 | precision | 3598 | 737 | 2861 | 0.2216–0.7500 | 17 | 0 |
| logistic_regression__age_excluded | SEX | 2 | selection_rate | 3598 | 737 | 2861 | 0.0011–0.8127 | 17 | 0 |
| logistic_regression__age_excluded | SEX | 2 | true_positive_rate | 3598 | 737 | 2861 | 0.0041–0.8792 | 17 | 0 |
| logistic_regression__age_included | AGE_BAND | 30_39 | false_positive_rate | 2249 | 437 | 1812 | 0.0006–0.7506 | 17 | 0 |
| logistic_regression__age_included | AGE_BAND | 30_39 | precision | 2249 | 437 | 1812 | 0.0000–0.7778 | 17 | 2 |
| logistic_regression__age_included | AGE_BAND | 30_39 | selection_rate | 2249 | 437 | 1812 | 0.0004–0.7710 | 17 | 0 |
| logistic_regression__age_included | AGE_BAND | 30_39 | true_positive_rate | 2249 | 437 | 1812 | 0.0000–0.8558 | 17 | 0 |
| logistic_regression__age_included | AGE_BAND | 40_49 | false_positive_rate | 1261 | 290 | 971 | 0.0010–0.7868 | 17 | 0 |
| logistic_regression__age_included | AGE_BAND | 40_49 | precision | 1261 | 290 | 971 | 0.2583–0.8235 | 17 | 0 |
| logistic_regression__age_included | AGE_BAND | 40_49 | selection_rate | 1261 | 290 | 971 | 0.0040–0.8168 | 17 | 0 |
| logistic_regression__age_included | AGE_BAND | 40_49 | true_positive_rate | 1261 | 290 | 971 | 0.0138–0.9172 | 17 | 0 |
| logistic_regression__age_included | AGE_BAND | 50_plus | false_positive_rate | 573 | 155 | 418 | 0.0072–0.8182 | 17 | 0 |
| logistic_regression__age_included | AGE_BAND | 50_plus | precision | 573 | 155 | 418 | 0.2500–0.7843 | 17 | 0 |
| logistic_regression__age_included | AGE_BAND | 50_plus | selection_rate | 573 | 155 | 418 | 0.0070–0.8464 | 17 | 0 |
| logistic_regression__age_included | AGE_BAND | 50_plus | true_positive_rate | 573 | 155 | 418 | 0.0065–0.9226 | 17 | 0 |
| logistic_regression__age_included | AGE_BAND | under_30 | false_positive_rate | 1917 | 445 | 1472 | 0.0014–0.8546 | 17 | 0 |
| logistic_regression__age_included | AGE_BAND | under_30 | precision | 1917 | 445 | 1472 | 0.0000–0.7417 | 17 | 1 |
| logistic_regression__age_included | AGE_BAND | under_30 | selection_rate | 1917 | 445 | 1472 | 0.0010–0.8748 | 17 | 0 |
| logistic_regression__age_included | AGE_BAND | under_30 | true_positive_rate | 1917 | 445 | 1472 | 0.0000–0.9416 | 17 | 0 |
| logistic_regression__age_included | MARRIAGE | 1 | false_positive_rate | 2776 | 654 | 2122 | 0.0009–0.7818 | 17 | 0 |
| logistic_regression__age_included | MARRIAGE | 1 | precision | 2776 | 654 | 2122 | 0.2607–0.7647 | 17 | 0 |
| logistic_regression__age_included | MARRIAGE | 1 | selection_rate | 2776 | 654 | 2122 | 0.0014–0.8084 | 17 | 0 |
| logistic_regression__age_included | MARRIAGE | 1 | true_positive_rate | 2776 | 654 | 2122 | 0.0031–0.8945 | 17 | 0 |
| logistic_regression__age_included | MARRIAGE | 2 | false_positive_rate | 3133 | 653 | 2480 | 0.0020–0.8060 | 17 | 0 |
| logistic_regression__age_included | MARRIAGE | 2 | precision | 3133 | 653 | 2480 | 0.2303–0.7391 | 17 | 0 |
| logistic_regression__age_included | MARRIAGE | 2 | selection_rate | 3133 | 653 | 2480 | 0.0026–0.8289 | 17 | 0 |
| logistic_regression__age_included | MARRIAGE | 2 | true_positive_rate | 3133 | 653 | 2480 | 0.0046–0.9158 | 17 | 0 |
| logistic_regression__age_included | MARRIAGE | 3 | false_positive_rate | 91 | 20 | 71 | 0.0000–0.9296 | 17 | 17 |
| logistic_regression__age_included | MARRIAGE | 3 | precision | 91 | 20 | 71 | 0.0000–0.5714 | 17 | 17 |
| logistic_regression__age_included | MARRIAGE | 3 | selection_rate | 91 | 20 | 71 | 0.0000–0.9341 | 17 | 17 |
| logistic_regression__age_included | MARRIAGE | 3 | true_positive_rate | 91 | 20 | 71 | 0.0000–0.9500 | 17 | 17 |
| logistic_regression__age_included | SEX | 1 | false_positive_rate | 2402 | 590 | 1812 | 0.0022–0.8118 | 17 | 0 |
| logistic_regression__age_included | SEX | 1 | precision | 2402 | 590 | 1812 | 0.2736–0.7538 | 17 | 0 |
| logistic_regression__age_included | SEX | 1 | selection_rate | 2402 | 590 | 1812 | 0.0025–0.8430 | 17 | 0 |
| logistic_regression__age_included | SEX | 1 | true_positive_rate | 2402 | 590 | 1812 | 0.0034–0.9390 | 17 | 0 |
| logistic_regression__age_included | SEX | 2 | false_positive_rate | 3598 | 737 | 2861 | 0.0010–0.7875 | 17 | 0 |
| logistic_regression__age_included | SEX | 2 | precision | 3598 | 737 | 2861 | 0.2234–0.7333 | 17 | 0 |
| logistic_regression__age_included | SEX | 2 | selection_rate | 3598 | 737 | 2861 | 0.0017–0.8063 | 17 | 0 |
| logistic_regression__age_included | SEX | 2 | true_positive_rate | 3598 | 737 | 2861 | 0.0041–0.8792 | 17 | 0 |
| random_forest__age_excluded | AGE_BAND | 30_39 | false_positive_rate | 2249 | 437 | 1812 | 0.0000–0.6187 | 17 | 0 |
| random_forest__age_excluded | AGE_BAND | 30_39 | precision | 2249 | 437 | 1812 | 0.2556–1.0000 | 17 | 0 |
| random_forest__age_excluded | AGE_BAND | 30_39 | selection_rate | 2249 | 437 | 1812 | 0.0044–0.6696 | 17 | 0 |
| random_forest__age_excluded | AGE_BAND | 30_39 | true_positive_rate | 2249 | 437 | 1812 | 0.0229–0.8810 | 17 | 0 |
| random_forest__age_excluded | AGE_BAND | 40_49 | false_positive_rate | 1261 | 290 | 971 | 0.0000–0.6354 | 17 | 0 |
| random_forest__age_excluded | AGE_BAND | 40_49 | precision | 1261 | 290 | 971 | 0.3067–1.0000 | 17 | 0 |
| random_forest__age_excluded | AGE_BAND | 40_49 | selection_rate | 1261 | 290 | 971 | 0.0032–0.7058 | 17 | 0 |
| random_forest__age_excluded | AGE_BAND | 40_49 | true_positive_rate | 1261 | 290 | 971 | 0.0138–0.9414 | 17 | 0 |
| random_forest__age_excluded | AGE_BAND | 50_plus | false_positive_rate | 573 | 155 | 418 | 0.0000–0.7177 | 17 | 0 |
| random_forest__age_excluded | AGE_BAND | 50_plus | precision | 573 | 155 | 418 | 0.3213–1.0000 | 17 | 1 |
| random_forest__age_excluded | AGE_BAND | 50_plus | selection_rate | 573 | 155 | 418 | 0.0035–0.7714 | 17 | 0 |
| random_forest__age_excluded | AGE_BAND | 50_plus | true_positive_rate | 573 | 155 | 418 | 0.0129–0.9161 | 17 | 0 |
| random_forest__age_excluded | AGE_BAND | under_30 | false_positive_rate | 1917 | 445 | 1472 | 0.0014–0.6923 | 17 | 0 |
| random_forest__age_excluded | AGE_BAND | under_30 | precision | 1917 | 445 | 1472 | 0.2884–0.8333 | 17 | 0 |
| random_forest__age_excluded | AGE_BAND | under_30 | selection_rate | 1917 | 445 | 1472 | 0.0031–0.7470 | 17 | 0 |
| random_forest__age_excluded | AGE_BAND | under_30 | true_positive_rate | 1917 | 445 | 1472 | 0.0090–0.9281 | 17 | 0 |
| random_forest__age_excluded | MARRIAGE | 1 | false_positive_rate | 2776 | 654 | 2122 | 0.0005–0.6423 | 17 | 0 |
| random_forest__age_excluded | MARRIAGE | 1 | precision | 2776 | 654 | 2122 | 0.3028–0.9333 | 17 | 0 |
| random_forest__age_excluded | MARRIAGE | 1 | selection_rate | 2776 | 654 | 2122 | 0.0054–0.7043 | 17 | 0 |
| random_forest__age_excluded | MARRIAGE | 1 | true_positive_rate | 2776 | 654 | 2122 | 0.0214–0.9052 | 17 | 0 |
| random_forest__age_excluded | MARRIAGE | 2 | false_positive_rate | 3133 | 653 | 2480 | 0.0004–0.6605 | 17 | 0 |
| random_forest__age_excluded | MARRIAGE | 2 | precision | 3133 | 653 | 2480 | 0.2687–0.8571 | 17 | 0 |
| random_forest__age_excluded | MARRIAGE | 2 | selection_rate | 3133 | 653 | 2480 | 0.0022–0.7150 | 17 | 0 |
| random_forest__age_excluded | MARRIAGE | 2 | true_positive_rate | 3133 | 653 | 2480 | 0.0092–0.9219 | 17 | 0 |
| random_forest__age_excluded | MARRIAGE | 3 | false_positive_rate | 91 | 20 | 71 | 0.0000–0.7887 | 17 | 17 |
| random_forest__age_excluded | MARRIAGE | 3 | precision | 91 | 20 | 71 | 0.0000–0.6250 | 17 | 17 |
| random_forest__age_excluded | MARRIAGE | 3 | selection_rate | 91 | 20 | 71 | 0.0000–0.8242 | 17 | 17 |
| random_forest__age_excluded | MARRIAGE | 3 | true_positive_rate | 91 | 20 | 71 | 0.0000–0.9500 | 17 | 17 |
| random_forest__age_excluded | SEX | 1 | false_positive_rate | 2402 | 590 | 1812 | 0.0006–0.6744 | 17 | 0 |
| random_forest__age_excluded | SEX | 1 | precision | 2402 | 590 | 1812 | 0.3131–0.9231 | 17 | 0 |
| random_forest__age_excluded | SEX | 1 | selection_rate | 2402 | 590 | 1812 | 0.0054–0.7406 | 17 | 0 |
| random_forest__age_excluded | SEX | 1 | true_positive_rate | 2402 | 590 | 1812 | 0.0203–0.9441 | 17 | 0 |
| random_forest__age_excluded | SEX | 2 | false_positive_rate | 3598 | 737 | 2861 | 0.0003–0.6414 | 17 | 0 |
| random_forest__age_excluded | SEX | 2 | precision | 3598 | 737 | 2861 | 0.2633–0.8889 | 17 | 0 |
| random_forest__age_excluded | SEX | 2 | selection_rate | 3598 | 737 | 2861 | 0.0025–0.6923 | 17 | 0 |
| random_forest__age_excluded | SEX | 2 | true_positive_rate | 3598 | 737 | 2861 | 0.0109–0.8901 | 17 | 0 |
| random_forest__age_included | AGE_BAND | 30_39 | false_positive_rate | 2249 | 437 | 1812 | 0.0006–0.6043 | 17 | 0 |
| random_forest__age_included | AGE_BAND | 30_39 | precision | 2249 | 437 | 1812 | 0.2586–0.9000 | 17 | 0 |
| random_forest__age_included | AGE_BAND | 30_39 | selection_rate | 2249 | 437 | 1812 | 0.0044–0.6567 | 17 | 0 |
| random_forest__age_included | AGE_BAND | 30_39 | true_positive_rate | 2249 | 437 | 1812 | 0.0206–0.8741 | 17 | 0 |
| random_forest__age_included | AGE_BAND | 40_49 | false_positive_rate | 1261 | 290 | 971 | 0.0000–0.6591 | 17 | 0 |
| random_forest__age_included | AGE_BAND | 40_49 | precision | 1261 | 290 | 971 | 0.2990–1.0000 | 17 | 0 |
| random_forest__age_included | AGE_BAND | 40_49 | selection_rate | 1261 | 290 | 971 | 0.0032–0.7240 | 17 | 0 |
| random_forest__age_included | AGE_BAND | 40_49 | true_positive_rate | 1261 | 290 | 971 | 0.0138–0.9414 | 17 | 0 |
| random_forest__age_included | AGE_BAND | 50_plus | false_positive_rate | 573 | 155 | 418 | 0.0000–0.7990 | 17 | 0 |
| random_forest__age_included | AGE_BAND | 50_plus | precision | 573 | 155 | 418 | 0.3042–1.0000 | 17 | 1 |
| random_forest__age_included | AGE_BAND | 50_plus | selection_rate | 573 | 155 | 418 | 0.0035–0.8377 | 17 | 0 |
| random_forest__age_included | AGE_BAND | 50_plus | true_positive_rate | 573 | 155 | 418 | 0.0129–0.9419 | 17 | 0 |
| random_forest__age_included | AGE_BAND | under_30 | false_positive_rate | 1917 | 445 | 1472 | 0.0007–0.6875 | 17 | 0 |
| random_forest__age_included | AGE_BAND | under_30 | precision | 1917 | 445 | 1472 | 0.2878–0.8108 | 17 | 1 |
| random_forest__age_included | AGE_BAND | under_30 | selection_rate | 1917 | 445 | 1472 | 0.0016–0.7413 | 17 | 0 |
| random_forest__age_included | AGE_BAND | under_30 | true_positive_rate | 1917 | 445 | 1472 | 0.0045–0.9191 | 17 | 0 |
| random_forest__age_included | MARRIAGE | 1 | false_positive_rate | 2776 | 654 | 2122 | 0.0009–0.6536 | 17 | 0 |
| random_forest__age_included | MARRIAGE | 1 | precision | 2776 | 654 | 2122 | 0.2998–0.8571 | 17 | 0 |
| random_forest__age_included | MARRIAGE | 1 | selection_rate | 2776 | 654 | 2122 | 0.0050–0.7136 | 17 | 0 |
| random_forest__age_included | MARRIAGE | 1 | true_positive_rate | 2776 | 654 | 2122 | 0.0183–0.9083 | 17 | 0 |
| random_forest__age_included | MARRIAGE | 2 | false_positive_rate | 3133 | 653 | 2480 | 0.0000–0.6593 | 17 | 0 |
| random_forest__age_included | MARRIAGE | 2 | precision | 3133 | 653 | 2480 | 0.2678–1.0000 | 17 | 0 |
| random_forest__age_included | MARRIAGE | 2 | selection_rate | 3133 | 653 | 2480 | 0.0016–0.7127 | 17 | 0 |
| random_forest__age_included | MARRIAGE | 2 | true_positive_rate | 3133 | 653 | 2480 | 0.0077–0.9158 | 17 | 0 |
| random_forest__age_included | MARRIAGE | 3 | false_positive_rate | 91 | 20 | 71 | 0.0000–0.8310 | 17 | 17 |
| random_forest__age_included | MARRIAGE | 3 | precision | 91 | 20 | 71 | 0.0000–0.6667 | 17 | 17 |
| random_forest__age_included | MARRIAGE | 3 | selection_rate | 91 | 20 | 71 | 0.0000–0.8462 | 17 | 17 |
| random_forest__age_included | MARRIAGE | 3 | true_positive_rate | 91 | 20 | 71 | 0.0000–0.9000 | 17 | 17 |
| random_forest__age_included | SEX | 1 | false_positive_rate | 2402 | 590 | 1812 | 0.0000–0.6810 | 17 | 0 |
| random_forest__age_included | SEX | 1 | precision | 2402 | 590 | 1812 | 0.3110–1.0000 | 17 | 0 |
| random_forest__age_included | SEX | 1 | selection_rate | 2402 | 590 | 1812 | 0.0042–0.7456 | 17 | 0 |
| random_forest__age_included | SEX | 1 | true_positive_rate | 2402 | 590 | 1812 | 0.0169–0.9441 | 17 | 0 |
| random_forest__age_included | SEX | 2 | false_positive_rate | 3598 | 737 | 2861 | 0.0007–0.6456 | 17 | 0 |
| random_forest__age_included | SEX | 2 | precision | 3598 | 737 | 2861 | 0.2612–0.7778 | 17 | 0 |
| random_forest__age_included | SEX | 2 | selection_rate | 3598 | 737 | 2861 | 0.0025–0.6948 | 17 | 0 |
| random_forest__age_included | SEX | 2 | true_positive_rate | 3598 | 737 | 2861 | 0.0095–0.8860 | 17 | 0 |
| xgboost__age_excluded | AGE_BAND | 30_39 | false_positive_rate | 2249 | 437 | 1812 | 0.0000–0.5916 | 17 | 0 |
| xgboost__age_excluded | AGE_BAND | 30_39 | precision | 2249 | 437 | 1812 | 0.2642–0.8000 | 17 | 1 |
| xgboost__age_excluded | AGE_BAND | 30_39 | selection_rate | 2249 | 437 | 1812 | 0.0000–0.6478 | 17 | 0 |
| xgboost__age_excluded | AGE_BAND | 30_39 | true_positive_rate | 2249 | 437 | 1812 | 0.0000–0.8810 | 17 | 0 |
| xgboost__age_excluded | AGE_BAND | 40_49 | false_positive_rate | 1261 | 290 | 971 | 0.0000–0.6066 | 17 | 0 |
| xgboost__age_excluded | AGE_BAND | 40_49 | precision | 1261 | 290 | 971 | 0.3175–1.0000 | 17 | 1 |
| xgboost__age_excluded | AGE_BAND | 40_49 | selection_rate | 1261 | 290 | 971 | 0.0000–0.6844 | 17 | 0 |
| xgboost__age_excluded | AGE_BAND | 40_49 | true_positive_rate | 1261 | 290 | 971 | 0.0000–0.9448 | 17 | 0 |
| xgboost__age_excluded | AGE_BAND | 50_plus | false_positive_rate | 573 | 155 | 418 | 0.0000–0.7297 | 17 | 0 |
| xgboost__age_excluded | AGE_BAND | 50_plus | precision | 573 | 155 | 418 | 0.3177–0.8788 | 17 | 1 |
| xgboost__age_excluded | AGE_BAND | 50_plus | selection_rate | 573 | 155 | 418 | 0.0000–0.7801 | 17 | 0 |
| xgboost__age_excluded | AGE_BAND | 50_plus | true_positive_rate | 573 | 155 | 418 | 0.0000–0.9161 | 17 | 0 |
| xgboost__age_excluded | AGE_BAND | under_30 | false_positive_rate | 1917 | 445 | 1472 | 0.0000–0.7126 | 17 | 0 |
| xgboost__age_excluded | AGE_BAND | under_30 | precision | 1917 | 445 | 1472 | 0.2830–0.8889 | 17 | 2 |
| xgboost__age_excluded | AGE_BAND | under_30 | selection_rate | 1917 | 445 | 1472 | 0.0000–0.7632 | 17 | 0 |
| xgboost__age_excluded | AGE_BAND | under_30 | true_positive_rate | 1917 | 445 | 1472 | 0.0000–0.9303 | 17 | 0 |
| xgboost__age_excluded | MARRIAGE | 1 | false_positive_rate | 2776 | 654 | 2122 | 0.0000–0.6192 | 17 | 0 |
| xgboost__age_excluded | MARRIAGE | 1 | precision | 2776 | 654 | 2122 | 0.3135–0.7679 | 17 | 1 |
| xgboost__age_excluded | MARRIAGE | 1 | selection_rate | 2776 | 654 | 2122 | 0.0000–0.6895 | 17 | 0 |
| xgboost__age_excluded | MARRIAGE | 1 | true_positive_rate | 2776 | 654 | 2122 | 0.0000–0.9174 | 17 | 0 |
| xgboost__age_excluded | MARRIAGE | 2 | false_positive_rate | 3133 | 653 | 2480 | 0.0000–0.6645 | 17 | 0 |
| xgboost__age_excluded | MARRIAGE | 2 | precision | 3133 | 653 | 2480 | 0.2656–1.0000 | 17 | 1 |
| xgboost__age_excluded | MARRIAGE | 2 | selection_rate | 3133 | 653 | 2480 | 0.0000–0.7162 | 17 | 0 |
| xgboost__age_excluded | MARRIAGE | 2 | true_positive_rate | 3133 | 653 | 2480 | 0.0000–0.9127 | 17 | 0 |
| xgboost__age_excluded | MARRIAGE | 3 | false_positive_rate | 91 | 20 | 71 | 0.0000–0.7465 | 17 | 17 |
| xgboost__age_excluded | MARRIAGE | 3 | precision | 91 | 20 | 71 | 0.0000–0.6364 | 17 | 17 |
| xgboost__age_excluded | MARRIAGE | 3 | selection_rate | 91 | 20 | 71 | 0.0000–0.7912 | 17 | 17 |
| xgboost__age_excluded | MARRIAGE | 3 | true_positive_rate | 91 | 20 | 71 | 0.0000–0.9500 | 17 | 17 |
| xgboost__age_excluded | SEX | 1 | false_positive_rate | 2402 | 590 | 1812 | 0.0000–0.6628 | 17 | 0 |
| xgboost__age_excluded | SEX | 1 | precision | 2402 | 590 | 1812 | 0.3161–0.9167 | 17 | 1 |
| xgboost__age_excluded | SEX | 1 | selection_rate | 2402 | 590 | 1812 | 0.0000–0.7311 | 17 | 0 |
| xgboost__age_excluded | SEX | 1 | true_positive_rate | 2402 | 590 | 1812 | 0.0000–0.9407 | 17 | 0 |
| xgboost__age_excluded | SEX | 2 | false_positive_rate | 3598 | 737 | 2861 | 0.0000–0.6340 | 17 | 0 |
| xgboost__age_excluded | SEX | 2 | precision | 3598 | 737 | 2861 | 0.2668–0.7348 | 17 | 1 |
| xgboost__age_excluded | SEX | 2 | selection_rate | 3598 | 737 | 2861 | 0.0000–0.6876 | 17 | 0 |
| xgboost__age_excluded | SEX | 2 | true_positive_rate | 3598 | 737 | 2861 | 0.0000–0.8955 | 17 | 0 |
| xgboost__age_included | AGE_BAND | 30_39 | false_positive_rate | 2249 | 437 | 1812 | 0.0000–0.5822 | 17 | 0 |
| xgboost__age_included | AGE_BAND | 30_39 | precision | 2249 | 437 | 1812 | 0.2674–0.8182 | 17 | 1 |
| xgboost__age_included | AGE_BAND | 30_39 | selection_rate | 2249 | 437 | 1812 | 0.0000–0.6403 | 17 | 0 |
| xgboost__age_included | AGE_BAND | 30_39 | true_positive_rate | 2249 | 437 | 1812 | 0.0000–0.8810 | 17 | 0 |
| xgboost__age_included | AGE_BAND | 40_49 | false_positive_rate | 1261 | 290 | 971 | 0.0000–0.6704 | 17 | 0 |
| xgboost__age_included | AGE_BAND | 40_49 | precision | 1261 | 290 | 971 | 0.3008–1.0000 | 17 | 1 |
| xgboost__age_included | AGE_BAND | 40_49 | selection_rate | 1261 | 290 | 971 | 0.0000–0.7383 | 17 | 0 |
| xgboost__age_included | AGE_BAND | 40_49 | true_positive_rate | 1261 | 290 | 971 | 0.0000–0.9655 | 17 | 0 |
| xgboost__age_included | AGE_BAND | 50_plus | false_positive_rate | 573 | 155 | 418 | 0.0000–0.7679 | 17 | 0 |
| xgboost__age_included | AGE_BAND | 50_plus | precision | 573 | 155 | 418 | 0.3141–1.0000 | 17 | 2 |
| xgboost__age_included | AGE_BAND | 50_plus | selection_rate | 573 | 155 | 418 | 0.0000–0.8168 | 17 | 0 |
| xgboost__age_included | AGE_BAND | 50_plus | true_positive_rate | 573 | 155 | 418 | 0.0000–0.9484 | 17 | 0 |
| xgboost__age_included | AGE_BAND | under_30 | false_positive_rate | 1917 | 445 | 1472 | 0.0000–0.6712 | 17 | 0 |
| xgboost__age_included | AGE_BAND | under_30 | precision | 1917 | 445 | 1472 | 0.2912–0.8621 | 17 | 1 |
| xgboost__age_included | AGE_BAND | under_30 | selection_rate | 1917 | 445 | 1472 | 0.0000–0.7272 | 17 | 0 |
| xgboost__age_included | AGE_BAND | under_30 | true_positive_rate | 1917 | 445 | 1472 | 0.0000–0.9124 | 17 | 0 |
| xgboost__age_included | MARRIAGE | 1 | false_positive_rate | 2776 | 654 | 2122 | 0.0000–0.6442 | 17 | 0 |
| xgboost__age_included | MARRIAGE | 1 | precision | 2776 | 654 | 2122 | 0.3085–0.7857 | 17 | 1 |
| xgboost__age_included | MARRIAGE | 1 | selection_rate | 2776 | 654 | 2122 | 0.0000–0.7122 | 17 | 0 |
| xgboost__age_included | MARRIAGE | 1 | true_positive_rate | 2776 | 654 | 2122 | 0.0000–0.9327 | 17 | 0 |
| xgboost__age_included | MARRIAGE | 2 | false_positive_rate | 3133 | 653 | 2480 | 0.0000–0.6415 | 17 | 0 |
| xgboost__age_included | MARRIAGE | 2 | precision | 3133 | 653 | 2480 | 0.2698–1.0000 | 17 | 1 |
| xgboost__age_included | MARRIAGE | 2 | selection_rate | 3133 | 653 | 2480 | 0.0000–0.6955 | 17 | 0 |
| xgboost__age_included | MARRIAGE | 2 | true_positive_rate | 3133 | 653 | 2480 | 0.0000–0.9005 | 17 | 0 |
| xgboost__age_included | MARRIAGE | 3 | false_positive_rate | 91 | 20 | 71 | 0.0000–0.8028 | 17 | 17 |
| xgboost__age_included | MARRIAGE | 3 | precision | 91 | 20 | 71 | 0.0000–0.6364 | 17 | 17 |
| xgboost__age_included | MARRIAGE | 3 | selection_rate | 91 | 20 | 71 | 0.0000–0.8462 | 17 | 17 |
| xgboost__age_included | MARRIAGE | 3 | true_positive_rate | 91 | 20 | 71 | 0.0000–1.0000 | 17 | 17 |
| xgboost__age_included | SEX | 1 | false_positive_rate | 2402 | 590 | 1812 | 0.0000–0.6705 | 17 | 0 |
| xgboost__age_included | SEX | 1 | precision | 2402 | 590 | 1812 | 0.3136–1.0000 | 17 | 1 |
| xgboost__age_included | SEX | 1 | selection_rate | 2402 | 590 | 1812 | 0.0000–0.7369 | 17 | 0 |
| xgboost__age_included | SEX | 1 | true_positive_rate | 2402 | 590 | 1812 | 0.0000–0.9407 | 17 | 0 |
| xgboost__age_included | SEX | 2 | false_positive_rate | 3598 | 737 | 2861 | 0.0000–0.6292 | 17 | 0 |
| xgboost__age_included | SEX | 2 | precision | 3598 | 737 | 2861 | 0.2692–0.7457 | 17 | 1 |
| xgboost__age_included | SEX | 2 | selection_rate | 3598 | 737 | 2861 | 0.0000–0.6845 | 17 | 0 |
| xgboost__age_included | SEX | 2 | true_positive_rate | 3598 | 737 | 2861 | 0.0000–0.8996 | 17 | 0 |

### Subgroup risk profiles

| Model variant | Grouping | Group | n | Defaults | Non-defaults | AUC | AUC 95% CI | Brier | Brier 95% CI | Mean predicted | Predicted 95% CI | Observed | Observed 95% CI | Flagged |
|---|---|---|---:|---:|---:|---:|---|---:|---|---:|---|---:|---|---|
| logistic_regression__age_excluded | AGE_BAND | 30_39 | 2249 | 437 | 1812 | 0.6902 | [0.6570, 0.7204] | 0.1376 | [0.1288, 0.1468] | 0.2026 | [0.1970, 0.2084] | 0.1943 | [0.1797, 0.2104] | False |
| logistic_regression__age_excluded | AGE_BAND | 40_49 | 1261 | 290 | 971 | 0.7242 | [0.6835, 0.7585] | 0.1483 | [0.1358, 0.1619] | 0.2117 | [0.2031, 0.2204] | 0.2300 | [0.2074, 0.2552] | False |
| logistic_regression__age_excluded | AGE_BAND | 50_plus | 573 | 155 | 418 | 0.7432 | [0.6951, 0.7921] | 0.1641 | [0.1442, 0.1835] | 0.2332 | [0.2195, 0.2462] | 0.2705 | [0.2343, 0.3068] | False |
| logistic_regression__age_excluded | AGE_BAND | under_30 | 1917 | 445 | 1472 | 0.7239 | [0.6934, 0.7537] | 0.1492 | [0.1394, 0.1586] | 0.2457 | [0.2388, 0.2522] | 0.2321 | [0.2139, 0.2508] | False |
| logistic_regression__age_excluded | MARRIAGE | 1 | 2776 | 654 | 2122 | 0.7213 | [0.6957, 0.7474] | 0.1516 | [0.1427, 0.1609] | 0.2160 | [0.2105, 0.2216] | 0.2356 | [0.2204, 0.2517] | False |
| logistic_regression__age_excluded | MARRIAGE | 2 | 3133 | 653 | 2480 | 0.7126 | [0.6865, 0.7387] | 0.1409 | [0.1333, 0.1485] | 0.2253 | [0.2202, 0.2302] | 0.2084 | [0.1947, 0.2217] | False |
| logistic_regression__age_excluded | MARRIAGE | 3 | 91 | 20 | 71 | 0.7000 | [0.5464, 0.8349] | 0.1554 | [0.1119, 0.2021] | 0.2380 | [0.2122, 0.2649] | 0.2198 | [0.1379, 0.3134] | True |
| logistic_regression__age_excluded | SEX | 1 | 2402 | 590 | 1812 | 0.7438 | [0.7199, 0.7678] | 0.1529 | [0.1438, 0.1619] | 0.2334 | [0.2273, 0.2395] | 0.2456 | [0.2293, 0.2628] | False |
| logistic_regression__age_excluded | SEX | 2 | 3598 | 737 | 2861 | 0.6915 | [0.6649, 0.7167] | 0.1416 | [0.1345, 0.1489] | 0.2130 | [0.2082, 0.2181] | 0.2048 | [0.1927, 0.2177] | False |
| logistic_regression__age_included | AGE_BAND | 30_39 | 2249 | 437 | 1812 | 0.6908 | [0.6578, 0.7213] | 0.1375 | [0.1286, 0.1467] | 0.2007 | [0.1951, 0.2065] | 0.1943 | [0.1797, 0.2104] | False |
| logistic_regression__age_included | AGE_BAND | 40_49 | 1261 | 290 | 971 | 0.7256 | [0.6841, 0.7593] | 0.1476 | [0.1354, 0.1608] | 0.2245 | [0.2157, 0.2335] | 0.2300 | [0.2074, 0.2552] | False |
| logistic_regression__age_included | AGE_BAND | 50_plus | 573 | 155 | 418 | 0.7444 | [0.6966, 0.7927] | 0.1621 | [0.1434, 0.1796] | 0.2637 | [0.2492, 0.2777] | 0.2705 | [0.2343, 0.3068] | False |
| logistic_regression__age_included | AGE_BAND | under_30 | 1917 | 445 | 1472 | 0.7236 | [0.6935, 0.7532] | 0.1491 | [0.1389, 0.1589] | 0.2311 | [0.2244, 0.2373] | 0.2321 | [0.2139, 0.2508] | False |
| logistic_regression__age_included | MARRIAGE | 1 | 2776 | 654 | 2122 | 0.7213 | [0.6971, 0.7474] | 0.1509 | [0.1422, 0.1599] | 0.2226 | [0.2172, 0.2285] | 0.2356 | [0.2204, 0.2517] | False |
| logistic_regression__age_included | MARRIAGE | 2 | 3133 | 653 | 2480 | 0.7124 | [0.6861, 0.7376] | 0.1407 | [0.1329, 0.1483] | 0.2194 | [0.2143, 0.2242] | 0.2084 | [0.1947, 0.2217] | False |
| logistic_regression__age_included | MARRIAGE | 3 | 91 | 20 | 71 | 0.6859 | [0.5267, 0.8294] | 0.1573 | [0.1140, 0.2027] | 0.2523 | [0.2249, 0.2811] | 0.2198 | [0.1379, 0.3134] | True |
| logistic_regression__age_included | SEX | 1 | 2402 | 590 | 1812 | 0.7471 | [0.7238, 0.7700] | 0.1521 | [0.1434, 0.1609] | 0.2361 | [0.2299, 0.2423] | 0.2456 | [0.2293, 0.2628] | False |
| logistic_regression__age_included | SEX | 2 | 3598 | 737 | 2861 | 0.6891 | [0.6624, 0.7140] | 0.1414 | [0.1343, 0.1489] | 0.2116 | [0.2067, 0.2167] | 0.2048 | [0.1927, 0.2177] | False |
| random_forest__age_excluded | AGE_BAND | 30_39 | 2249 | 437 | 1812 | 0.7704 | [0.7437, 0.7946] | 0.1285 | [0.1198, 0.1374] | 0.2048 | [0.1974, 0.2126] | 0.1943 | [0.1797, 0.2104] | False |
| random_forest__age_excluded | AGE_BAND | 40_49 | 1261 | 290 | 971 | 0.7927 | [0.7620, 0.8232] | 0.1367 | [0.1246, 0.1499] | 0.2164 | [0.2060, 0.2275] | 0.2300 | [0.2074, 0.2552] | False |
| random_forest__age_excluded | AGE_BAND | 50_plus | 573 | 155 | 418 | 0.7751 | [0.7278, 0.8211] | 0.1499 | [0.1314, 0.1691] | 0.2480 | [0.2323, 0.2647] | 0.2705 | [0.2343, 0.3068] | False |
| random_forest__age_excluded | AGE_BAND | under_30 | 1917 | 445 | 1472 | 0.7918 | [0.7688, 0.8155] | 0.1362 | [0.1269, 0.1458] | 0.2413 | [0.2326, 0.2497] | 0.2321 | [0.2139, 0.2508] | False |
| random_forest__age_excluded | MARRIAGE | 1 | 2776 | 654 | 2122 | 0.7835 | [0.7630, 0.8032] | 0.1399 | [0.1317, 0.1489] | 0.2230 | [0.2160, 0.2305] | 0.2356 | [0.2204, 0.2517] | False |
| random_forest__age_excluded | MARRIAGE | 2 | 3133 | 653 | 2480 | 0.7851 | [0.7647, 0.8056] | 0.1296 | [0.1219, 0.1371] | 0.2228 | [0.2163, 0.2290] | 0.2084 | [0.1947, 0.2217] | False |
| random_forest__age_excluded | MARRIAGE | 3 | 91 | 20 | 71 | 0.7401 | [0.6049, 0.8650] | 0.1524 | [0.1078, 0.2041] | 0.2332 | [0.2011, 0.2682] | 0.2198 | [0.1379, 0.3134] | True |
| random_forest__age_excluded | SEX | 1 | 2402 | 590 | 1812 | 0.7961 | [0.7752, 0.8161] | 0.1428 | [0.1341, 0.1514] | 0.2397 | [0.2319, 0.2476] | 0.2456 | [0.2293, 0.2628] | False |
| random_forest__age_excluded | SEX | 2 | 3598 | 737 | 2861 | 0.7708 | [0.7496, 0.7919] | 0.1293 | [0.1220, 0.1366] | 0.2119 | [0.2059, 0.2183] | 0.2048 | [0.1927, 0.2177] | False |
| random_forest__age_included | AGE_BAND | 30_39 | 2249 | 437 | 1812 | 0.7680 | [0.7416, 0.7927] | 0.1285 | [0.1198, 0.1375] | 0.2020 | [0.1943, 0.2096] | 0.1943 | [0.1797, 0.2104] | False |
| random_forest__age_included | AGE_BAND | 40_49 | 1261 | 290 | 971 | 0.7965 | [0.7667, 0.8254] | 0.1363 | [0.1244, 0.1492] | 0.2205 | [0.2101, 0.2318] | 0.2300 | [0.2074, 0.2552] | False |
| random_forest__age_included | AGE_BAND | 50_plus | 573 | 155 | 418 | 0.7816 | [0.7358, 0.8258] | 0.1484 | [0.1310, 0.1667] | 0.2611 | [0.2459, 0.2774] | 0.2705 | [0.2343, 0.3068] | False |
| random_forest__age_included | AGE_BAND | under_30 | 1917 | 445 | 1472 | 0.7903 | [0.7676, 0.8145] | 0.1361 | [0.1269, 0.1458] | 0.2374 | [0.2290, 0.2458] | 0.2321 | [0.2139, 0.2508] | False |
| random_forest__age_included | MARRIAGE | 1 | 2776 | 654 | 2122 | 0.7855 | [0.7651, 0.8058] | 0.1397 | [0.1316, 0.1481] | 0.2255 | [0.2183, 0.2331] | 0.2356 | [0.2204, 0.2517] | False |
| random_forest__age_included | MARRIAGE | 2 | 3133 | 653 | 2480 | 0.7835 | [0.7631, 0.8036] | 0.1294 | [0.1220, 0.1369] | 0.2202 | [0.2136, 0.2262] | 0.2084 | [0.1947, 0.2217] | False |
| random_forest__age_included | MARRIAGE | 3 | 91 | 20 | 71 | 0.7373 | [0.5953, 0.8702] | 0.1501 | [0.1068, 0.2007] | 0.2350 | [0.2036, 0.2714] | 0.2198 | [0.1379, 0.3134] | True |
| random_forest__age_included | SEX | 1 | 2402 | 590 | 1812 | 0.7972 | [0.7764, 0.8172] | 0.1426 | [0.1339, 0.1511] | 0.2399 | [0.2323, 0.2477] | 0.2456 | [0.2293, 0.2628] | False |
| random_forest__age_included | SEX | 2 | 3598 | 737 | 2861 | 0.7701 | [0.7489, 0.7911] | 0.1291 | [0.1216, 0.1363] | 0.2115 | [0.2056, 0.2178] | 0.2048 | [0.1927, 0.2177] | False |
| xgboost__age_excluded | AGE_BAND | 30_39 | 2249 | 437 | 1812 | 0.7734 | [0.7469, 0.7963] | 0.1277 | [0.1185, 0.1366] | 0.2017 | [0.1943, 0.2095] | 0.1943 | [0.1797, 0.2104] | False |
| xgboost__age_excluded | AGE_BAND | 40_49 | 1261 | 290 | 971 | 0.8031 | [0.7734, 0.8309] | 0.1359 | [0.1237, 0.1488] | 0.2149 | [0.2046, 0.2264] | 0.2300 | [0.2074, 0.2552] | False |
| xgboost__age_excluded | AGE_BAND | 50_plus | 573 | 155 | 418 | 0.7780 | [0.7316, 0.8230] | 0.1506 | [0.1310, 0.1702] | 0.2467 | [0.2307, 0.2636] | 0.2705 | [0.2343, 0.3068] | False |
| xgboost__age_excluded | AGE_BAND | under_30 | 1917 | 445 | 1472 | 0.7926 | [0.7696, 0.8175] | 0.1342 | [0.1245, 0.1439] | 0.2421 | [0.2332, 0.2509] | 0.2321 | [0.2139, 0.2508] | False |
| xgboost__age_excluded | MARRIAGE | 1 | 2776 | 654 | 2122 | 0.7930 | [0.7724, 0.8130] | 0.1386 | [0.1302, 0.1471] | 0.2212 | [0.2139, 0.2288] | 0.2356 | [0.2204, 0.2517] | False |
| xgboost__age_excluded | MARRIAGE | 2 | 3133 | 653 | 2480 | 0.7820 | [0.7611, 0.8029] | 0.1290 | [0.1212, 0.1368] | 0.2219 | [0.2151, 0.2282] | 0.2084 | [0.1947, 0.2217] | False |
| xgboost__age_excluded | MARRIAGE | 3 | 91 | 20 | 71 | 0.7810 | [0.6714, 0.8923] | 0.1453 | [0.1013, 0.1940] | 0.2299 | [0.1972, 0.2665] | 0.2198 | [0.1379, 0.3134] | True |
| xgboost__age_excluded | SEX | 1 | 2402 | 590 | 1812 | 0.7995 | [0.7785, 0.8205] | 0.1416 | [0.1326, 0.1503] | 0.2382 | [0.2304, 0.2463] | 0.2456 | [0.2293, 0.2628] | False |
| xgboost__age_excluded | SEX | 2 | 3598 | 737 | 2861 | 0.7746 | [0.7547, 0.7971] | 0.1284 | [0.1209, 0.1359] | 0.2106 | [0.2045, 0.2171] | 0.2048 | [0.1927, 0.2177] | False |
| xgboost__age_included | AGE_BAND | 30_39 | 2249 | 437 | 1812 | 0.7726 | [0.7456, 0.7963] | 0.1276 | [0.1185, 0.1366] | 0.2006 | [0.1931, 0.2084] | 0.1943 | [0.1797, 0.2104] | False |
| xgboost__age_included | AGE_BAND | 40_49 | 1261 | 290 | 971 | 0.8068 | [0.7774, 0.8342] | 0.1348 | [0.1233, 0.1472] | 0.2269 | [0.2159, 0.2389] | 0.2300 | [0.2074, 0.2552] | False |
| xgboost__age_included | AGE_BAND | 50_plus | 573 | 155 | 418 | 0.7856 | [0.7420, 0.8298] | 0.1493 | [0.1310, 0.1677] | 0.2590 | [0.2440, 0.2759] | 0.2705 | [0.2343, 0.3068] | False |
| xgboost__age_included | AGE_BAND | under_30 | 1917 | 445 | 1472 | 0.7916 | [0.7686, 0.8171] | 0.1341 | [0.1243, 0.1440] | 0.2330 | [0.2242, 0.2416] | 0.2321 | [0.2139, 0.2508] | False |
| xgboost__age_included | MARRIAGE | 1 | 2776 | 654 | 2122 | 0.7950 | [0.7740, 0.8148] | 0.1382 | [0.1300, 0.1466] | 0.2262 | [0.2190, 0.2340] | 0.2356 | [0.2204, 0.2517] | False |
| xgboost__age_included | MARRIAGE | 2 | 3133 | 653 | 2480 | 0.7822 | [0.7605, 0.8032] | 0.1286 | [0.1206, 0.1365] | 0.2179 | [0.2111, 0.2241] | 0.2084 | [0.1947, 0.2217] | False |
| xgboost__age_included | MARRIAGE | 3 | 91 | 20 | 71 | 0.7838 | [0.6669, 0.8980] | 0.1437 | [0.1035, 0.1903] | 0.2385 | [0.2072, 0.2738] | 0.2198 | [0.1379, 0.3134] | True |
| xgboost__age_included | SEX | 1 | 2402 | 590 | 1812 | 0.8014 | [0.7807, 0.8221] | 0.1412 | [0.1324, 0.1497] | 0.2402 | [0.2323, 0.2484] | 0.2456 | [0.2293, 0.2628] | False |
| xgboost__age_included | SEX | 2 | 3598 | 737 | 2861 | 0.7757 | [0.7553, 0.7980] | 0.1279 | [0.1205, 0.1355] | 0.2099 | [0.2037, 0.2164] | 0.2048 | [0.1927, 0.2177] | False |

6 profile rows have small sample/class counts or unstable estimates. Undefined denominators remain unavailable; intervals are omitted where fewer than 95% of replicates are valid.

### Largest threshold-specific gaps

| Model | Grouping | Metric | Largest gap | Threshold | 95% CI |
|---|---|---|---:|---:|---:|
| logistic_regression__age_excluded | AGE_BAND | demographic_parity_difference | 0.1774 | 0.20 | [0.1487, 0.2051] |
| logistic_regression__age_excluded | AGE_BAND | equalized_odds_difference | 0.1804 | 0.20 | [0.1519, 0.2136] |
| logistic_regression__age_excluded | AGE_BAND | false_positive_rate | 0.1804 | 0.20 | [0.1477, 0.2132] |
| logistic_regression__age_excluded | AGE_BAND | precision | 0.8000 | 0.90 | [0.5000, 1.0000] |
| logistic_regression__age_excluded | AGE_BAND | selection_rate | 0.1774 | 0.20 | [0.1487, 0.2051] |
| logistic_regression__age_excluded | AGE_BAND | true_positive_rate | 0.1356 | 0.15 | [0.0883, 0.1944] |
| logistic_regression__age_excluded | MARRIAGE | demographic_parity_difference | 0.1674 | 0.20 | [0.0663, 0.2686] |
| logistic_regression__age_excluded | MARRIAGE | equalized_odds_difference | 0.2009 | 0.20 | [0.0972, 0.3277] |
| logistic_regression__age_excluded | MARRIAGE | false_positive_rate | 0.2009 | 0.20 | [0.0838, 0.3237] |
| logistic_regression__age_excluded | MARRIAGE | precision | 0.7241 | 0.70 | [0.6540, 0.8841] |
| logistic_regression__age_excluded | MARRIAGE | selection_rate | 0.1674 | 0.20 | [0.0663, 0.2686] |
| logistic_regression__age_excluded | MARRIAGE | true_positive_rate | 0.1292 | 0.55 | [0.0347, 0.2003] |
| logistic_regression__age_excluded | SEX | demographic_parity_difference | 0.0519 | 0.20 | [0.0254, 0.0770] |
| logistic_regression__age_excluded | SEX | equalized_odds_difference | 0.0933 | 0.35 | [0.0404, 0.1509] |
| logistic_regression__age_excluded | SEX | false_positive_rate | 0.0278 | 0.20 | [0.0026, 0.0565] |
| logistic_regression__age_excluded | SEX | precision | 0.4167 | 0.90 | [0.0000, 1.0000] |
| logistic_regression__age_excluded | SEX | selection_rate | 0.0519 | 0.20 | [0.0254, 0.0770] |
| logistic_regression__age_excluded | SEX | true_positive_rate | 0.0933 | 0.35 | [0.0404, 0.1509] |
| logistic_regression__age_included | AGE_BAND | demographic_parity_difference | 0.2284 | 0.25 | [0.1845, 0.2723] |
| logistic_regression__age_included | AGE_BAND | equalized_odds_difference | 0.2082 | 0.25 | [0.1708, 0.2748] |
| logistic_regression__age_included | AGE_BAND | false_positive_rate | 0.2082 | 0.25 | [0.1593, 0.2625] |
| logistic_regression__age_included | AGE_BAND | precision | 0.8000 | 0.90 | [0.3667, 1.0000] |
| logistic_regression__age_included | AGE_BAND | selection_rate | 0.2284 | 0.25 | [0.1845, 0.2723] |
| logistic_regression__age_included | AGE_BAND | true_positive_rate | 0.1908 | 0.30 | [0.1013, 0.2790] |
| logistic_regression__age_included | MARRIAGE | demographic_parity_difference | 0.1795 | 0.20 | [0.0756, 0.2842] |
| logistic_regression__age_included | MARRIAGE | equalized_odds_difference | 0.2093 | 0.20 | [0.1083, 0.3361] |
| logistic_regression__age_included | MARRIAGE | false_positive_rate | 0.2093 | 0.20 | [0.0958, 0.3355] |
| logistic_regression__age_included | MARRIAGE | precision | 0.7391 | 0.70 | [0.6598, 0.8807] |
| logistic_regression__age_included | MARRIAGE | selection_rate | 0.1795 | 0.20 | [0.0756, 0.2842] |
| logistic_regression__age_included | MARRIAGE | true_positive_rate | 0.1064 | 0.25 | [0.0244, 0.3043] |
| logistic_regression__age_included | SEX | demographic_parity_difference | 0.0703 | 0.20 | [0.0456, 0.0948] |
| logistic_regression__age_included | SEX | equalized_odds_difference | 0.1148 | 0.20 | [0.0657, 0.1609] |
| logistic_regression__age_included | SEX | false_positive_rate | 0.0428 | 0.20 | [0.0168, 0.0715] |
| logistic_regression__age_included | SEX | precision | 0.1818 | 0.80 | [0.0111, 0.5311] |
| logistic_regression__age_included | SEX | selection_rate | 0.0703 | 0.20 | [0.0456, 0.0948] |
| logistic_regression__age_included | SEX | true_positive_rate | 0.1148 | 0.20 | [0.0657, 0.1609] |
| random_forest__age_excluded | AGE_BAND | demographic_parity_difference | 0.1017 | 0.10 | [0.0684, 0.1412] |
| random_forest__age_excluded | AGE_BAND | equalized_odds_difference | 0.1242 | 0.50 | [0.0774, 0.2091] |
| random_forest__age_excluded | AGE_BAND | false_positive_rate | 0.0990 | 0.10 | [0.0614, 0.1511] |
| random_forest__age_excluded | AGE_BAND | precision | 0.3684 | 0.85 | [0.2093, 0.6000] |
| random_forest__age_excluded | AGE_BAND | selection_rate | 0.1017 | 0.10 | [0.0684, 0.1412] |
| random_forest__age_excluded | AGE_BAND | true_positive_rate | 0.1242 | 0.50 | [0.0774, 0.2091] |
| random_forest__age_excluded | MARRIAGE | demographic_parity_difference | 0.1485 | 0.15 | [0.0483, 0.2449] |
| random_forest__age_excluded | MARRIAGE | equalized_odds_difference | 0.1793 | 0.15 | [0.0807, 0.2855] |
| random_forest__age_excluded | MARRIAGE | false_positive_rate | 0.1793 | 0.15 | [0.0603, 0.2855] |
| random_forest__age_excluded | MARRIAGE | precision | 0.8065 | 0.80 | [0.7347, 0.9250] |
| random_forest__age_excluded | MARRIAGE | selection_rate | 0.1485 | 0.15 | [0.0483, 0.2449] |
| random_forest__age_excluded | MARRIAGE | true_positive_rate | 0.1273 | 0.30 | [0.0189, 0.3491] |
| random_forest__age_excluded | SEX | demographic_parity_difference | 0.0727 | 0.20 | [0.0476, 0.0977] |
| random_forest__age_excluded | SEX | equalized_odds_difference | 0.0924 | 0.20 | [0.0484, 0.1445] |
| random_forest__age_excluded | SEX | false_positive_rate | 0.0442 | 0.20 | [0.0185, 0.0699] |
| random_forest__age_excluded | SEX | precision | 0.2289 | 0.85 | [0.0208, 0.5000] |
| random_forest__age_excluded | SEX | selection_rate | 0.0727 | 0.20 | [0.0476, 0.0977] |
| random_forest__age_excluded | SEX | true_positive_rate | 0.0924 | 0.20 | [0.0429, 0.1445] |
| random_forest__age_included | AGE_BAND | demographic_parity_difference | 0.1810 | 0.10 | [0.1421, 0.2162] |
| random_forest__age_included | AGE_BAND | equalized_odds_difference | 0.1947 | 0.10 | [0.1467, 0.2402] |
| random_forest__age_included | AGE_BAND | false_positive_rate | 0.1947 | 0.10 | [0.1467, 0.2402] |
| random_forest__age_included | AGE_BAND | precision | 0.3529 | 0.85 | [0.1905, 0.6154] |
| random_forest__age_included | AGE_BAND | selection_rate | 0.1810 | 0.10 | [0.1421, 0.2162] |
| random_forest__age_included | AGE_BAND | true_positive_rate | 0.1346 | 0.45 | [0.0796, 0.2228] |
| random_forest__age_included | MARRIAGE | demographic_parity_difference | 0.1334 | 0.10 | [0.0646, 0.2067] |
| random_forest__age_included | MARRIAGE | equalized_odds_difference | 0.1774 | 0.10 | [0.0968, 0.2606] |
| random_forest__age_included | MARRIAGE | false_positive_rate | 0.1774 | 0.10 | [0.0946, 0.2598] |
| random_forest__age_included | MARRIAGE | precision | 0.8182 | 0.75 | [0.7258, 0.9090] |
| random_forest__age_included | MARRIAGE | selection_rate | 0.1334 | 0.10 | [0.0646, 0.2067] |
| random_forest__age_included | MARRIAGE | true_positive_rate | 0.1634 | 0.60 | [0.0345, 0.2834] |
| random_forest__age_included | SEX | demographic_parity_difference | 0.0727 | 0.20 | [0.0481, 0.0977] |
| random_forest__age_included | SEX | equalized_odds_difference | 0.0908 | 0.25 | [0.0440, 0.1434] |
| random_forest__age_included | SEX | false_positive_rate | 0.0490 | 0.15 | [0.0195, 0.0768] |
| random_forest__age_included | SEX | precision | 0.2222 | 0.90 | [0.0000, 0.5837] |
| random_forest__age_included | SEX | selection_rate | 0.0727 | 0.20 | [0.0481, 0.0977] |
| random_forest__age_included | SEX | true_positive_rate | 0.0908 | 0.25 | [0.0404, 0.1434] |
| xgboost__age_excluded | AGE_BAND | demographic_parity_difference | 0.1323 | 0.10 | [0.1028, 0.1701] |
| xgboost__age_excluded | AGE_BAND | equalized_odds_difference | 0.1381 | 0.10 | [0.1082, 0.1877] |
| xgboost__age_excluded | AGE_BAND | false_positive_rate | 0.1381 | 0.10 | [0.1082, 0.1877] |
| xgboost__age_excluded | AGE_BAND | precision | 0.3333 | 0.85 | [0.1111, 1.0000] |
| xgboost__age_excluded | AGE_BAND | selection_rate | 0.1323 | 0.10 | [0.1028, 0.1701] |
| xgboost__age_excluded | AGE_BAND | true_positive_rate | 0.1173 | 0.50 | [0.0771, 0.2037] |
| xgboost__age_excluded | MARRIAGE | demographic_parity_difference | 0.1017 | 0.10 | [0.0289, 0.1815] |
| xgboost__age_excluded | MARRIAGE | equalized_odds_difference | 0.1557 | 0.65 | [0.0444, 0.2695] |
| xgboost__age_excluded | MARRIAGE | false_positive_rate | 0.1273 | 0.10 | [0.0438, 0.2259] |
| xgboost__age_excluded | MARRIAGE | precision | 0.7849 | 0.75 | [0.7205, 0.8673] |
| xgboost__age_excluded | MARRIAGE | selection_rate | 0.1017 | 0.10 | [0.0289, 0.1815] |
| xgboost__age_excluded | MARRIAGE | true_positive_rate | 0.1557 | 0.65 | [0.0424, 0.2695] |
| xgboost__age_excluded | SEX | demographic_parity_difference | 0.0692 | 0.20 | [0.0445, 0.0950] |
| xgboost__age_excluded | SEX | equalized_odds_difference | 0.0901 | 0.25 | [0.0394, 0.1450] |
| xgboost__age_excluded | SEX | false_positive_rate | 0.0454 | 0.15 | [0.0176, 0.0745] |
| xgboost__age_excluded | SEX | precision | 0.2917 | 0.85 | [0.0129, 0.7000] |
| xgboost__age_excluded | SEX | selection_rate | 0.0692 | 0.20 | [0.0445, 0.0950] |
| xgboost__age_excluded | SEX | true_positive_rate | 0.0901 | 0.25 | [0.0379, 0.1450] |
| xgboost__age_included | AGE_BAND | demographic_parity_difference | 0.1765 | 0.10 | [0.1368, 0.2121] |
| xgboost__age_included | AGE_BAND | equalized_odds_difference | 0.1857 | 0.10 | [0.1355, 0.2310] |
| xgboost__age_included | AGE_BAND | false_positive_rate | 0.1857 | 0.10 | [0.1354, 0.2310] |
| xgboost__age_included | AGE_BAND | precision | 0.2500 | 0.85 | [0.0000, 1.0000] |
| xgboost__age_included | AGE_BAND | selection_rate | 0.1765 | 0.10 | [0.1368, 0.2121] |
| xgboost__age_included | AGE_BAND | true_positive_rate | 0.1477 | 0.40 | [0.0741, 0.2395] |
| xgboost__age_included | MARRIAGE | demographic_parity_difference | 0.1507 | 0.10 | [0.0741, 0.2272] |
| xgboost__age_included | MARRIAGE | equalized_odds_difference | 0.2027 | 0.65 | [0.0838, 0.2780] |
| xgboost__age_included | MARRIAGE | false_positive_rate | 0.1613 | 0.10 | [0.0742, 0.2585] |
| xgboost__age_included | MARRIAGE | precision | 0.8000 | 0.80 | [0.7084, 0.9091] |
| xgboost__age_included | MARRIAGE | selection_rate | 0.1507 | 0.10 | [0.0741, 0.2272] |
| xgboost__age_included | MARRIAGE | true_positive_rate | 0.2027 | 0.65 | [0.0838, 0.2780] |
| xgboost__age_included | SEX | demographic_parity_difference | 0.0760 | 0.15 | [0.0497, 0.1010] |
| xgboost__age_included | SEX | equalized_odds_difference | 0.0837 | 0.25 | [0.0358, 0.1341] |
| xgboost__age_included | SEX | false_positive_rate | 0.0558 | 0.15 | [0.0273, 0.0833] |
| xgboost__age_included | SEX | precision | 0.3333 | 0.85 | [0.0000, 0.6667] |
| xgboost__age_included | SEX | selection_rate | 0.0760 | 0.15 | [0.0497, 0.1010] |
| xgboost__age_included | SEX | true_positive_rate | 0.0837 | 0.25 | [0.0295, 0.1341] |

The displayed maxima are descriptive across the diagnostic grid. They are not chosen operating thresholds.

## Part C — AGE ablation

All three candidate pipelines were refit with AGE excluded using training partition rows only and the original frozen best hyperparameters. XGBoost used a duplicate-group-isolated internal training early-stopping split. Validation was used only for scoring. No AGE-excluded hyperparameter search, calibration fit or candidate reselection was run.

| Candidate | Metric | AGE included | AGE excluded | Excluded − included |
|---|---|---:|---:|---:|
| logistic_regression | ROC-AUC | 0.716171 | 0.715632 | -0.000540 |
| random_forest | ROC-AUC | 0.783576 | 0.783291 | -0.000285 |
| xgboost | ROC-AUC | 0.788417 | 0.786883 | -0.001534 |
| logistic_regression | Log loss | 0.468149 | 0.469269 | +0.001120 |
| random_forest | Log loss | 0.428248 | 0.428752 | +0.000504 |
| xgboost | Log loss | 0.424908 | 0.425889 | +0.000980 |
| logistic_regression | Brier | 0.145685 | 0.146094 | +0.000408 |
| random_forest | Brier | 0.134460 | 0.134715 | +0.000255 |
| xgboost | Brier | 0.133243 | 0.133666 | +0.000423 |

### AGE-included versus AGE-excluded subgroup gaps

| Candidate | Grouping | Threshold | Metric | AGE included gap | AGE excluded gap | Delta |
|---|---|---:|---|---:|---:|---:|
| logistic_regression | AGE_BAND | 0.25 | demographic_parity_difference | 0.2284 | 0.0743 | -0.1542 |
| logistic_regression | AGE_BAND | 0.25 | equalized_odds_difference | 0.2082 | 0.1091 | -0.0991 |
| logistic_regression | AGE_BAND | 0.25 | false_positive_rate | 0.2082 | 0.0685 | -0.1396 |
| logistic_regression | AGE_BAND | 0.65 | precision | 0.1845 | 0.2707 | +0.0862 |
| logistic_regression | AGE_BAND | 0.25 | selection_rate | 0.2284 | 0.0743 | -0.1542 |
| logistic_regression | AGE_BAND | 0.30 | true_positive_rate | 0.1908 | 0.1005 | -0.0903 |
| logistic_regression | MARRIAGE | 0.25 | demographic_parity_difference | 0.1482 | 0.0485 | -0.0997 |
| logistic_regression | MARRIAGE | 0.25 | equalized_odds_difference | 0.1546 | 0.0586 | -0.0960 |
| logistic_regression | MARRIAGE | 0.25 | false_positive_rate | 0.1546 | 0.0586 | -0.0960 |
| logistic_regression | MARRIAGE | 0.65 | precision | 0.2400 | 0.7105 | +0.4705 |
| logistic_regression | MARRIAGE | 0.25 | selection_rate | 0.1482 | 0.0485 | -0.0997 |
| logistic_regression | MARRIAGE | 0.40 | true_positive_rate | 0.0838 | 0.0193 | -0.0645 |
| logistic_regression | SEX | 0.20 | demographic_parity_difference | 0.0703 | 0.0519 | -0.0183 |
| logistic_regression | SEX | 0.60 | equalized_odds_difference | 0.0399 | 0.0071 | -0.0329 |
| logistic_regression | SEX | 0.20 | false_positive_rate | 0.0428 | 0.0278 | -0.0150 |
| logistic_regression | SEX | 0.90 | precision | 0.1667 | 0.4167 | +0.2500 |
| logistic_regression | SEX | 0.20 | selection_rate | 0.0703 | 0.0519 | -0.0183 |
| logistic_regression | SEX | 0.60 | true_positive_rate | 0.0399 | 0.0071 | -0.0329 |
| random_forest | AGE_BAND | 0.10 | demographic_parity_difference | 0.1810 | 0.1017 | -0.0792 |
| random_forest | AGE_BAND | 0.10 | equalized_odds_difference | 0.1947 | 0.0990 | -0.0957 |
| random_forest | AGE_BAND | 0.10 | false_positive_rate | 0.1947 | 0.0990 | -0.0957 |
| random_forest | AGE_BAND | 0.80 | precision | 0.1754 | 0.2222 | +0.0468 |
| random_forest | AGE_BAND | 0.10 | selection_rate | 0.1810 | 0.1017 | -0.0792 |
| random_forest | AGE_BAND | 0.35 | true_positive_rate | 0.1101 | 0.0678 | -0.0422 |
| random_forest | MARRIAGE | 0.15 | demographic_parity_difference | 0.1064 | 0.1485 | +0.0422 |
| random_forest | MARRIAGE | 0.15 | equalized_odds_difference | 0.1158 | 0.1793 | +0.0635 |
| random_forest | MARRIAGE | 0.15 | false_positive_rate | 0.1158 | 0.1793 | +0.0635 |
| random_forest | MARRIAGE | 0.70 | precision | 0.7547 | 0.2586 | -0.4961 |
| random_forest | MARRIAGE | 0.15 | selection_rate | 0.1064 | 0.1485 | +0.0422 |
| random_forest | MARRIAGE | 0.30 | true_positive_rate | 0.0712 | 0.1273 | +0.0561 |
| random_forest | SEX | 0.25 | demographic_parity_difference | 0.0667 | 0.0576 | -0.0090 |
| random_forest | SEX | 0.85 | equalized_odds_difference | 0.0071 | 0.0207 | +0.0136 |
| random_forest | SEX | 0.25 | false_positive_rate | 0.0368 | 0.0267 | -0.0100 |
| random_forest | SEX | 0.85 | precision | 0.0108 | 0.2289 | +0.2181 |
| random_forest | SEX | 0.25 | selection_rate | 0.0667 | 0.0576 | -0.0090 |
| random_forest | SEX | 0.85 | true_positive_rate | 0.0071 | 0.0207 | +0.0136 |
| xgboost | AGE_BAND | 0.20 | demographic_parity_difference | 0.1299 | 0.0796 | -0.0502 |
| xgboost | AGE_BAND | 0.10 | equalized_odds_difference | 0.1857 | 0.1381 | -0.0477 |
| xgboost | AGE_BAND | 0.10 | false_positive_rate | 0.1857 | 0.1381 | -0.0477 |
| xgboost | AGE_BAND | 0.85 | precision | 0.2500 | 0.3333 | +0.0833 |
| xgboost | AGE_BAND | 0.20 | selection_rate | 0.1299 | 0.0796 | -0.0502 |
| xgboost | AGE_BAND | 0.20 | true_positive_rate | 0.1339 | 0.0929 | -0.0410 |
| xgboost | MARRIAGE | 0.20 | demographic_parity_difference | 0.1071 | 0.0364 | -0.0707 |
| xgboost | MARRIAGE | 0.55 | equalized_odds_difference | 0.1854 | 0.0823 | -0.1031 |
| xgboost | MARRIAGE | 0.20 | false_positive_rate | 0.1097 | 0.0366 | -0.0731 |
| xgboost | MARRIAGE | 0.75 | precision | 0.3041 | 0.7849 | +0.4808 |
| xgboost | MARRIAGE | 0.20 | selection_rate | 0.1071 | 0.0364 | -0.0707 |
| xgboost | MARRIAGE | 0.55 | true_positive_rate | 0.1854 | 0.0823 | -0.1031 |
| xgboost | SEX | 0.15 | demographic_parity_difference | 0.0760 | 0.0657 | -0.0103 |
| xgboost | SEX | 0.15 | equalized_odds_difference | 0.0754 | 0.0642 | -0.0112 |
| xgboost | SEX | 0.10 | false_positive_rate | 0.0414 | 0.0288 | -0.0126 |
| xgboost | SEX | 0.80 | precision | 0.1273 | 0.2091 | +0.0818 |
| xgboost | SEX | 0.15 | selection_rate | 0.0760 | 0.0657 | -0.0103 |
| xgboost | SEX | 0.15 | true_positive_rate | 0.0754 | 0.0642 | -0.0112 |

Each AGE policy retains its own marginal cluster-bootstrap interval in the gap source table. The delta is a point-estimate difference without a paired confidence interval. Hyperparameters were not retuned after AGE removal; the ablation is exploratory, not causal and not a new candidate selection.

## Evidence-linked findings

- **FV-MARRIAGE-SAMPLE** (diagnostic_limitation): 6 model/subgroup profiles have small sample/class counts or unstable cluster-bootstrap intervals. Evidence: subgroup_risk_profiles.csv with filter {"flagged": true, "grouping": "MARRIAGE"}.
- **FV-DEMOGRAPHIC_PARITY_DIFFERENCE-MAX** (descriptive_signal): Largest demographic_parity_difference across the diagnostic grid was 0.228419 for logistic_regression__age_included / AGE_BAND at 0.25. Evidence: threshold_fairness_gaps.csv with filter {"grouping": "AGE_BAND", "metric": "demographic_parity_difference", "model": "logistic_regression__age_included", "threshold": 0.25}.
- **FV-EQUALIZED_ODDS_DIFFERENCE-MAX** (descriptive_signal): Largest equalized_odds_difference across the diagnostic grid was 0.209256 for logistic_regression__age_included / MARRIAGE at 0.20. Evidence: threshold_fairness_gaps.csv with filter {"grouping": "MARRIAGE", "metric": "equalized_odds_difference", "model": "logistic_regression__age_included", "threshold": 0.2}.
- **FV-AGE-ABLATION-LOGISTIC_REGRESSION** (exploratory): Removing AGE changed validation ROC-AUC by -0.000540 under frozen original hyperparameters. Evidence: age_ablation_comparison.csv with filter {"candidate": "logistic_regression"}.
- **FV-AGE-ABLATION-RANDOM_FOREST** (exploratory): Removing AGE changed validation ROC-AUC by -0.000285 under frozen original hyperparameters. Evidence: age_ablation_comparison.csv with filter {"candidate": "random_forest"}.
- **FV-AGE-ABLATION-XGBOOST** (exploratory): Removing AGE changed validation ROC-AUC by -0.001534 under frozen original hyperparameters. Evidence: age_ablation_comparison.csv with filter {"candidate": "xgboost"}.

## Limitations and restrictions

Small-sample groups, low class counts, undefined denominators and unstable estimates are flagged. Duplicate-group bootstrap preserves the recorded group IDs only and does not address unknown dependence or population representativeness.

No fairness certification, legal compliance conclusion, production champion, operating threshold, calibration fit, serving approval or final-test evaluation is claimed. Registered null acceptance thresholds remain unresolved.

## Reproduction

The specialist workflow verifies the pinned model and sidecar artifact IDs/digests, reads train/validation partitions, reproduces the candidate comparison, performs training-only AGE-excluded refits and writes all outputs under reports/validation/fairness/.