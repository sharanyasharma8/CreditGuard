# Independent validation addendum

**Status:** completed for the supplied train/validation inputs, with explicit blocked and not-run diagnostics.  
**Branch:** `phase2/validation-foundation`  
**Scope:** persisted training and validation partitions only. No test features, labels, predictions, or metrics were loaded or analysed.

## Provenance and continuity with the raw review

- Corrected training: run **46134589735**, artifact **15260620104**, source revision `db0e12a2dc0d18d7a3befe2028992bbcc001ecd5`, archive SHA256 `8c55a6120edb20ba06135f20638a72c38d00097556d7d33601daa3e2d4074449`.
- Clean-environment check: run **46135028121**, artifact **15260038480**, status `verified`, archive SHA256 `0a85e55c22e656149c997f83fb572b0d88a5d3ec374316d1b7704cebe9c5d52e`. It reports clean-process model loads and exact 6,000-row prediction reproduction for all candidates, no development import, and no test labels/metrics accessed.
- Data Engineering: run **46137103698**, artifact **15260436543**, source revision `59030e946ec74b5ddda1934f07c44ea5c15f1b41`, archive SHA256 `88418c12ac615f6e4b5a24ec8bb4c6f6d94beb63696322c1b9894641eeebf2f3`.
- Prepared-data SHA256: `e0950b3b66ead082139f09b01deddf92900bcd0486562bfe01f06cf9a88162f2`. Train membership SHA256: `cd6ce7af97867230e4e6754a2f422ceaa44785642c867deb66911056fb61d5b8`. Validation membership SHA256: `c45be8fe273c8d300d2d454a888b8a53cd285302b464ef3eb7bc7b1be2116b1b`.
- Validation prediction Parquet SHA256 `793af16d422e81891cfd3ac7ec9c85a12f26bb9a2b6cfd36f170fb7857a0c1d8` and canonical validation-label SHA256 `94ee8fb84cf206e60328a52b206863ad4146d4736b4ea05adeff0ef2a5dd5552` match the prior raw-review evidence. The split-manifest SHA256 `da8600ee1cb741323e342bc4ec47f5662c86ee6435de642e2f08742f85969d2e` and split-index SHA256 `c91211d7418dd19a5e54c0161a89abf3913035fb960a51b47142f4fb33a2e103` are unchanged. The original raw validation review is therefore rebound to the corrected training artifact by identical frozen predictions, labels and membership evidence. Its performance calculations were **not repeated**.

## Sidecar ingestion

The independent reader verifies `validation_sidecar_manifest.json` before parsing sidecar CSVs. It validates version 1, data source revision and source hash, exact 21-feature order, exactly eight train/validation sidecar records, relative paths, hashes, row counts, exact columns, unique row keys, membership hashes, and key/group isolation. It reads `split_indices.csv` as membership evidence only. The export contains 18,000 train and 6,000 validation records with separate feature, label, SEX/MARRIAGE and duplicate-group files. No test sidecar files are present. Sensitive attributes are not added to the predictive matrix.

Synthetic tests cover missing keys, duplicate keys, misaligned data, feature order, invalid labels, blank groups, group identity in both directions, manifest tampering, wrong hashes, wrong membership and test-boundary violations.

## Group-aware uncertainty

Workflow **46143640573** produced the duplicate-group cluster bootstrap artifact **15262728477** (archive SHA256 `272b7ec9602a02b328b9a22d7270321565872fbd02a288a86a24a86ffc7a12b2`). It reused the existing row-bootstrap table; it did not repeat the raw validation review.

The validation partition has 6,000 rows and 5,977 duplicate groups: 5,954 singleton groups, 23 repeated pairs (46 rows), and 6 repeated groups with conflicting labels. The runner drew 1,000 group-bootstrap samples with seed 42, sampling 5,977 groups with replacement and retaining all rows in sampled groups. Resample sizes ranged from 5,984 to 6,016 rows (mean 5,999.914). Across 12 candidate/metric intervals, grouped-to-row interval-width ratios ranged from **0.913 to 1.052**; group intervals were not uniformly wider. This sensitivity result addresses the persisted duplicate-feature grouping only. The small number of repeated groups limits what can be inferred about dependence; it does not prove independence or rule out other clustering mechanisms.

## Subgroup performance

Threshold-free diagnostics were calculated separately for SEX, MARRIAGE and AGE bands (`under_30`, `30_39`, `40_49`, `50_plus`) on the 6,000-row validation partition. Observed default-rate intervals are Wilson 95% intervals; ROC-AUC and Brier intervals use 1,000 within-subgroup record-bootstrap samples (seed 42). The detailed table records counts, defaults, default-rate intervals, and candidate ROC-AUC intervals.

| Grouping | Group | n | Defaults | Default rate | 95% rate CI |
|---|---:|---:|---:|---:|---:|
| SEX | 1 | 2,402 | 590 | 24.56% | 22.88–26.32% |
| SEX | 2 | 3,598 | 737 | 20.48% | 19.20–21.83% |
| MARRIAGE | 1 | 2,776 | 654 | 23.56% | 22.02–25.17% |
| MARRIAGE | 2 | 3,133 | 653 | 20.84% | 19.46–22.30% |
| MARRIAGE | 3 | 91 | 20 | 21.98% | 14.70–31.52% |
| AGE | under 30 | 1,917 | 445 | 23.21% | 21.38–25.16% |
| AGE | 30–39 | 2,249 | 437 | 19.43% | 17.85–21.12% |
| AGE | 40–49 | 1,261 | 290 | 23.00% | 20.76–25.40% |
| AGE | 50+ | 573 | 155 | 27.05% | 23.58–30.83% |

MARRIAGE category 3 is flagged small-sample (n=91); its subgroup ROC-AUC intervals are wide (for example, 0.520–0.834 for Logistic Regression). These are subgroup performance descriptions, not a fairness pass/fail or causal disparity claim. No decision threshold was supplied, so selection-rate, TPR/FPR, demographic-parity and equalized-odds metrics were **not run**. Record-bootstrap subgroup intervals do not preserve duplicate clusters; they should be read alongside the cluster-bootstrap review and not as cluster-adjusted fairness intervals.

## Independent challenger

An independent fixed Logistic Regression (C=1.0) was fitted from the 18,000 training rows only. Numeric preprocessing and EDUCATION one-hot encoding are fit inside each fold. Five-fold `StratifiedGroupKFold` used `duplicate_group_id`; no group crossed folds. No hyperparameter search was performed.

- Training groups: 17,922.
- Group-aware CV ROC-AUC: **0.7251 ± 0.0116** (fold standard deviation).
- CV log loss: **0.4652 ± 0.0054**; Brier: **0.1444**.
- Frozen validation ROC-AUC: **0.7161**; log loss: **0.4683**; Brier: **0.1457**.
- Validation labels were used only for scoring, never fitting. This is a baseline challenge, not a model-selection exercise; no champion is declared.

## Sensitivity

A bounded multiplicative measurement perturbation was applied to LIMIT_BAL, all BILL_AMT columns and all PAY_AMT columns, at ±5% and ±10%, over five seeded repeats. SEX, MARRIAGE, AGE and categorical codes were not perturbed. Mean validation AUC changes were small: Logistic Regression −0.000009 / +0.000024, Random Forest −0.000070 / +0.000108, XGBoost −0.000726 / −0.000508. This is a narrow local stress check, not evidence of robustness to population, policy or missing-data shifts. The prior-shift scenarios in the original raw review remain hypothetical and were not recalculated.

Missingness stress testing is **blocked** because the serving owner has not established the serving missing-value policy. No imputation behavior is invented.

## Explainability and feature challenge

Grouped permutation importance (five repeats) ranked repayment-status features highest for all candidates, with mean AUC drops of 0.167 (Logistic Regression), 0.167 (Random Forest) and 0.169 (XGBoost). Payment amounts followed (0.018, 0.047 and 0.049 respectively). Credit-profile and bill-amount groups had smaller drops. These are validation discrimination-sensitivity measures, not causal effects.

One-way partial-dependence tables were generated for LIMIT_BAL, AGE and PAY_1. Correlation between inputs means the substituted values can create unrealistic feature combinations; the plots/tables are descriptive only. Ordinal repayment-code probes flagged 7 of 52 adjacent-code comparisons for Logistic Regression, 17 for Random Forest and 11 for XGBoost. The probes flag patterns for domain review and do not treat PAY codes as literal month counts or automatically reject a model.

## Explicit boundaries and remaining limitations

| Diagnostic / action | Status |
|---|---|
| Manifest-first sidecar ingestion and synthetic contract tests | **Completed** |
| Group-aware bootstrap, 1,000 resamples | **Completed** |
| SEX / MARRIAGE / AGE subgroup performance | **Completed**, descriptive and threshold-free |
| Independent fixed Logistic Regression with group-aware CV | **Completed** |
| Monetary input perturbation | **Completed**, narrow stress only |
| Grouped permutation, partial dependence and repayment-code probes | **Completed**, descriptive |
| Missingness stress | **Blocked** — serving missing-value policy unavailable |
| Calibration fitting or calibration assessment | **Not run** |
| Threshold sweeps or threshold selection | **Not run** |
| Champion selection | **Not run** |
| Test features, labels, predictions or performance | **Not run / prohibited** |
| Serving approval | **Not run** |

This package is an independent train/validation assessment with stated limitations, not comprehensive model validation, a fairness certification, a champion recommendation or serving approval.


## Workflow and artifact verification

- Independent sidecar assessment: workflow **46143786373**, artifact **15263077380**, archive SHA256 \`8613ed352d02543096df7d093b36168a8811f4c1edf6541766a7f7c3c1da5a26\`; completed successfully with the clean-environment artifact mandatory.
- Group-bootstrap uncertainty: workflow **46143640573**, artifact **15262728477**, archive SHA256 \`272b7ec9602a02b328b9a22d7270321565872fbd02a288a86a24a86ffc7a12b2\`; completed successfully.
- CreditGuard CI: workflow **46144030462**; lint, tests, UCI acquisition, EDA table/figure generation, notebook execution and artifact upload all succeeded on report commit \`30aeddac973deca984050ac12f3b6bb22c7ced93\`.
- Independent validation checks: workflow **46144030550**; Ruff, synthetic tests and synthetic demonstration all succeeded on the same report commit.
- The branch PR remains open and unmerged. No merge was performed.
