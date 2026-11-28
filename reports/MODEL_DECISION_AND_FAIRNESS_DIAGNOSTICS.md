# Development Candidate Selection and Fairness Diagnostics

**Disposition:** development candidate evidence completed. No production champion, calibration fit, operating threshold or fairness certification is declared.

## Controlled provenance and scope

- Controlled fitted-model run/artifact: 46134589735 / 15260620104; archive SHA256 `8c55a6120edb20ba06135f20638a72c38d00097556d7d33601daa3e2d4074449`.
- Data Engineering sidecar run/artifact: 46147611839 / 15264840781; archive SHA256 `16d5becb2cd61f3465dab719b6f45b59d2d775a78df8a990660045aa615b33ca`.
- Dataset SHA256: `e0950b3b66ead082139f09b01deddf92900bcd0486562bfe01f06cf9a88162f2`. Training and validation membership SHA256: `cd6ce7af97867230e4e6754a2f422ceaa44785642c867deb66911056fb61d5b8` / `c45be8fe273c8d300d2d454a888b8a53cd285302b464ef3eb7bc7b1be2116b1b`.
- Artifact-compatible runtime: Python 3.11.18, NumPy 2.4.6, pandas 3.1.1, scikit-learn 1.9.1, XGBoost 3.2.0, joblib 1.6.0 and statsmodels 0.14.6.
- Models were loaded as fitted; no retraining, refitting, calibration fitting or test outcome access occurred. Training and Data Engineering validation labels matched by row key.
- Fairness calculations use validation rows only (6,000 total); test labels, outcomes, predictions and metrics were not read.

## Part A — registered development candidate disposition

The primary training-only CV metric is negative log loss; CV ROC-AUC is also reported. Candidate disposition follows the registered rule: validation ROC-AUC within 0.005 of the best, raw validation calibration slope in [0.9, 1.1], then simplicity order. The diagnostic fit must have converged for its slope estimate to count as a valid slope-gate result. All three supplied calibration diagnostics converged.

| Candidate | CV −log loss (mean ± SD) | CV ROC-AUC (mean ± SD) | Validation ROC-AUC | Raw calibration intercept | Raw calibration slope | Fit converged | Within 0.005 | Slope gate |
|---|---:|---:|---:|---:|---:|---|---|---|
| logistic_regression | -0.465180 ± 0.004705 | 0.724758 ± 0.010270 | 0.716171 | -0.0356 | 0.9697 | Yes | No | Pass |
| random_forest | -0.426555 ± 0.009622 | 0.784523 ± 0.011865 | 0.783576 | -0.0024 | 1.0094 | Yes | Yes | Pass |
| xgboost | -0.425370 ± 0.008529 | 0.786497 ± 0.011345 | 0.788417 | 0.0105 | 1.0157 | Yes | Yes | Pass |

**Development disposition: random_forest is selected under the registered rule.** This is not a production champion designation.

Best validation ROC-AUC: **0.788417**. Registered tolerance floor: **0.783417**. Random Forest is within the floor by approximately 0.000159 AUC; XGBoost is also within tolerance. Logistic Regression is outside tolerance.

Within-tolerance candidates: random_forest, xgboost. Eligible candidates are ordered by logistic_regression → random_forest → xgboost; selected: random_forest.

CV negative log-loss ranking: xgboost → random_forest → logistic_regression. CV ranking is reported as registered; it does not override the explicit validation-AUC-tolerance and simplicity disposition.

## Part B — threshold-dependent fairness diagnostics

- Fixed diagnostic-only threshold grid: 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90. No operating threshold was selected or recommended.
- Sensitive groupings: SEX, MARRIAGE and AGE_BAND. Validation class counts: 1,327 positive and 4,673 negative.
- Cluster bootstrap: 1,000 duplicate-group resamples, seed 42, 5,977 groups including 23 repeated groups.
- Subgroup table contains selection rate, TPR, FPR, precision, group n, positive/negative counts and 95% percentile cluster-bootstrap confidence intervals. The gaps table contains maximum-minus-minimum subgroup gaps with corresponding intervals.
- Undefined denominators remain unavailable; subgroup or gap estimates with small samples, undefined point estimates or fewer than 95% valid bootstrap replicates are flagged unstable.

### Largest defined subgroup gaps across the diagnostic grid

| Model | Grouping | Selection-rate gap | TPR gap | FPR gap | Precision gap |
|---|---|---:|---:|---:|---:|
| logistic_regression | AGE_BAND | 0.228 @ 0.25 | 0.191 @ 0.30 | 0.208 @ 0.25 | 0.800 @ 0.90 |
| logistic_regression | MARRIAGE | 0.179 @ 0.20 | 0.106 @ 0.25 | 0.209 @ 0.20 | 0.739 @ 0.70 |
| logistic_regression | SEX | 0.070 @ 0.20 | 0.115 @ 0.20 | 0.043 @ 0.20 | 0.182 @ 0.80 |
| random_forest | AGE_BAND | 0.181 @ 0.10 | 0.135 @ 0.45 | 0.195 @ 0.10 | 0.353 @ 0.85 |
| random_forest | MARRIAGE | 0.133 @ 0.10 | 0.163 @ 0.60 | 0.177 @ 0.10 | 0.818 @ 0.75 |
| random_forest | SEX | 0.073 @ 0.20 | 0.091 @ 0.25 | 0.049 @ 0.15 | 0.222 @ 0.90 |
| xgboost | AGE_BAND | 0.176 @ 0.10 | 0.148 @ 0.40 | 0.186 @ 0.10 | 0.250 @ 0.85 |
| xgboost | MARRIAGE | 0.151 @ 0.10 | 0.203 @ 0.65 | 0.161 @ 0.10 | 0.800 @ 0.80 |
| xgboost | SEX | 0.076 @ 0.15 | 0.084 @ 0.25 | 0.056 @ 0.15 | 0.333 @ 0.85 |

MARRIAGE category 3 contains 91 validation records and is flagged as small-sample. Other subgroup rows are flagged when n is below 100 or either class count is below 20. Threshold-specific precision and gap estimates may be undefined where no positive predictions occur.

## Limitations and restrictions

These descriptive validation-only diagnostics do not constitute fairness certification, demographic-parity/equalized-odds certification, legal compliance, or an operating policy recommendation. Cluster bootstrap reflects the available duplicate-group structure only and does not resolve population representativeness or other unobserved dependence.

Raw calibration intercept/slope are diagnostics only; no calibrator or threshold was fitted. A development candidate is not a production champion. Final-test access and release/serving approval remain outside this analysis.

## Reproduction

Run `scripts/run_model_decision_diagnostics.py` with the two controlled artifact roots, output directory `reports/decision_diagnostics`, 1,000 resamples and seed 42. The specialist workflow verifies immutable artifact digests, downloads the artifacts by ID, and runs the same command.
