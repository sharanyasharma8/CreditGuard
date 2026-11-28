# Account 5 ‚Äî Development Candidate and Full Fairness Assessment

**Disposition:** development candidate selection and validation-only subgroup assessment reproduced. This report does not declare a production champion, certify fairness, select an operating threshold or approve serving.

## Controlled provenance and scope

- Source head: `7fdba345410b7011d2acebef27be03d11cdc4081`; workflow run `46190416539` (attempt `1`).
- Training model run/artifact: `46134589735` / `15260620104`; archive SHA256 `8c55a6120edb20ba06135f20638a72c38d00097556d7d33601daa3e2d4074449`.
- Data Engineering sidecar run/artifact: `46147611839` / `15264840781`; archive SHA256 `16d5becb2cd61f3465dab719b6f45b59d2d775a78df8a990660045aa615b33ca`.
- Dataset SHA256 `e0950b3b66ead082139f09b01deddf92900bcd0486562bfe01f06cf9a88162f2`; train split SHA256 `cd6ce7af97867230e4e6754a2f422ceaa44785642c867deb66911056fb61d5b8`; validation split SHA256 `c45be8fe273c8d300d2d454a888b8a53cd285302b464ef3eb7bc7b1be2116b1b`.
- Training rows `18,000`; validation rows `6,000`; validation defaults/non-defaults `1,327/4,673`.
- Runtime: `{"joblib": "1.6.0", "numpy": "2.4.6", "pandas": "3.1.1", "python": "3.11.18", "scikit_learn": "1.9.1", "statsmodels": "0.14.6", "xgboost": "3.2.0"}`.
- Only the controlled training and validation artifacts/sidecars were read. Final-test rows, labels, outcomes, predictions and metrics were not accessed.

## Part A ‚Äî Registered candidate rule and reproducible disposition

The registered rule is unchanged: training-only CV negative log loss is the primary tuning metric; candidates must be within 0.005 of the best validation ROC-AUC; raw validation calibration slope must lie in [0.9, 1.1] and its diagnostic must explicitly converge; simplicity order remains Logistic Regression ‚Üí Random Forest ‚Üí XGBoost.

| Candidate | CV negative log loss (higher is better) | CV ROC-AUC | Validation ROC-AUC | Raw intercept | Raw slope | Converged | AUC tolerance | Slope gate | Eligible |
|---|---:|---:|---:|---:|---:|---|---|---|---|
| logistic_regression | -0.465180 | 0.724758 | 0.716171 | -0.0356 | 0.9697 | True | False | True | False |
| random_forest | -0.426555 | 0.784523 | 0.783576 | -0.0024 | 1.0094 | True | True | True | True |
| xgboost | -0.425370 | 0.786497 | 0.788417 | 0.0105 | 1.0157 | True | True | True | True |

**Development candidate:** `random_forest`. Best validation ROC-AUC `0.788417`; registered eligibility floor `0.783417`. Random Forest and XGBoost meet the AUC/slope/convergence gates; registered simplicity order selects Random Forest. This is not a production-champion claim.

## Part B ‚Äî Full validation subgroup-risk assessment

The assessment covers SEX, all four registered AGE_BAND categories (under_30, 30_39, 40_49, 50_plus), and MARRIAGE as a supplemental diagnostic grouping. The displayed risk-profile rows show the AGE-included candidate variants; the full 54-row table also contains the three AGE-excluded variants.
The threshold diagnostic grid has 17 cutoffs: 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90. No operating threshold was selected or recommended.
The cluster bootstrap used `duplicate_group_id` with 5,977 clusters, 23 repeated clusters, 1,000 resamples, seed 42, and 95% percentile intervals.
The threshold sweep contains 3,672 subgroup-metric rows and 1,836 subgroup-gap rows. It reports selection rate, TPR, FPR and precision, with n/default/non-default counts and cluster-bootstrap CIs. Gap metrics add demographic-parity difference and equalized-odds difference.

### Threshold-independent risk profiles

| Model variant | Grouping | Subgroup | n | Defaults | Non-defaults | AUC (95% CI) | Brier (95% CI) | Mean predicted default (95% CI) | Observed default (95% CI) | Flags |
|---|---|---|---:|---:|---:|---|---|---|---|---|
| logistic_regression__age_included | AGE_BAND | 30_39 | 2249 | 437 | 1812 | 0.6908 [0.6578, 0.7213] | 0.1375 [0.1286, 0.1467] | 0.2007 [0.1951, 0.2065] | 0.1943 [0.1797, 0.2104] | ‚Äî |
| logistic_regression__age_included | AGE_BAND | 40_49 | 1261 | 290 | 971 | 0.7256 [0.6841, 0.7593] | 0.1476 [0.1354, 0.1608] | 0.2245 [0.2157, 0.2335] | 0.2300 [0.2074, 0.2552] | ‚Äî |
| logistic_regression__age_included | AGE_BAND | 50_plus | 573 | 155 | 418 | 0.7444 [0.6966, 0.7927] | 0.1621 [0.1434, 0.1796] | 0.2637 [0.2492, 0.2777] | 0.2705 [0.2343, 0.3068] | ‚Äî |
| logistic_regression__age_included | AGE_BAND | under_30 | 1917 | 445 | 1472 | 0.7236 [0.6935, 0.7532] | 0.1491 [0.1389, 0.1589] | 0.2311 [0.2244, 0.2373] | 0.2321 [0.2139, 0.2508] | ‚Äî |
| logistic_regression__age_included | MARRIAGE | 1 | 2776 | 654 | 2122 | 0.7213 [0.6971, 0.7474] | 0.1509 [0.1422, 0.1599] | 0.2226 [0.2172, 0.2285] | 0.2356 [0.2204, 0.2517] | ‚Äî |
| logistic_regression__age_included | MARRIAGE | 2 | 3133 | 653 | 2480 | 0.7124 [0.6861, 0.7376] | 0.1407 [0.1329, 0.1483] | 0.2194 [0.2143, 0.2242] | 0.2084 [0.1947, 0.2217] | ‚Äî |
| logistic_regression__age_included | MARRIAGE | 3 | 91 | 20 | 71 | 0.6859 [0.5267, 0.8294] | 0.1573 [0.1140, 0.2027] | 0.2523 [0.2249, 0.2811] | 0.2198 [0.1379, 0.3134] | small n, unstable |
| logistic_regression__age_included | SEX | 1 | 2402 | 590 | 1812 | 0.7471 [0.7238, 0.7700] | 0.1521 [0.1434, 0.1609] | 0.2361 [0.2299, 0.2423] | 0.2456 [0.2293, 0.2628] | ‚Äî |
| logistic_regression__age_included | SEX | 2 | 3598 | 737 | 2861 | 0.6891 [0.6624, 0.7140] | 0.1414 [0.1343, 0.1489] | 0.2116 [0.2067, 0.2167] | 0.2048 [0.1927, 0.2177] | ‚Äî |
| random_forest__age_included | AGE_BAND | 30_39 | 2249 | 437 | 1812 | 0.7680 [0.7416, 0.7927] | 0.1285 [0.1198, 0.1375] | 0.2020 [0.1943, 0.2096] | 0.1943 [0.1797, 0.2104] | ‚Äî |
| random_forest__age_included | AGE_BAND | 40_49 | 1261 | 290 | 971 | 0.7965 [0.7667, 0.8254] | 0.1363 [0.1244, 0.1492] | 0.2205 [0.2101, 0.2318] | 0.2300 [0.2074, 0.2552] | ‚Äî |
| random_forest__age_included | AGE_BAND | 50_plus | 573 | 155 | 418 | 0.7816 [0.7358, 0.8258] | 0.1484 [0.1310, 0.1667] | 0.2611 [0.2459, 0.2774] | 0.2705 [0.2343, 0.3068] | ‚Äî |
| random_forest__age_included | AGE_BAND | under_30 | 1917 | 445 | 1472 | 0.7903 [0.7676, 0.8145] | 0.1361 [0.1269, 0.1458] | 0.2374 [0.2290, 0.2458] | 0.2321 [0.2139, 0.2508] | ‚Äî |
| random_forest__age_included | MARRIAGE | 1 | 2776 | 654 | 2122 | 0.7855 [0.7651, 0.8058] | 0.1397 [0.1316, 0.1481] | 0.2255 [0.2183, 0.2331] | 0.2356 [0.2204, 0.2517] | ‚Äî |
| random_forest__age_included | MARRIAGE | 2 | 3133 | 653 | 2480 | 0.7835 [0.7631, 0.8036] | 0.1294 [0.1220, 0.1369] | 0.2202 [0.2136, 0.2262] | 0.2084 [0.1947, 0.2217] | ‚Äî |
| random_forest__age_included | MARRIAGE | 3 | 91 | 20 | 71 | 0.7373 [0.5953, 0.8702] | 0.1501 [0.1068, 0.2007] | 0.2350 [0.2036, 0.2714] | 0.2198 [0.1379, 0.3134] | small n, unstable |
| random_forest__age_included | SEX | 1 | 2402 | 590 | 1812 | 0.7972 [0.7764, 0.8172] | 0.1426 [0.1339, 0.1511] | 0.2399 [0.2323, 0.2477] | 0.2456 [0.2293, 0.2628] | ‚Äî |
| random_forest__age_included | SEX | 2 | 3598 | 737 | 2861 | 0.7701 [0.7489, 0.7911] | 0.1291 [0.1216, 0.1363] | 0.2115 [0.2056, 0.2178] | 0.2048 [0.1927, 0.2177] | ‚Äî |
| xgboost__age_included | AGE_BAND | 30_39 | 2249 | 437 | 1812 | 0.7726 [0.7456, 0.7963] | 0.1276 [0.1185, 0.1366] | 0.2006 [0.1931, 0.2084] | 0.1943 [0.1797, 0.2104] | ‚Äî |
| xgboost__age_included | AGE_BAND | 40_49 | 1261 | 290 | 971 | 0.8068 [0.7774, 0.8342] | 0.1348 [0.1233, 0.1472] | 0.2269 [0.2159, 0.2389] | 0.2300 [0.2074, 0.2552] | ‚Äî |
| xgboost__age_included | AGE_BAND | 50_plus | 573 | 155 | 418 | 0.7543 [0.7047, 0.7992] | 0.1458 [0.1266, 0.1657] | 0.2525 [0.2357, 0.2702] | 0.2705 [0.2343, 0.3068] | ‚Äî |
| xgboost__age_included | MARRIAGE | 1 | 2776 | 654 | 2122 | 0.7846 [0.7641, 0.8054] | 0.1422 [0.1346, 0.1505] | 0.2246 [0.2179, 0.2313] | 0.2356 [0.2204, 0.2517] | ‚Äî |
| xgboost__age_included | MARRIAGE | 2 | 3133 | 653 | 2480 | 0.7747 [0.7537, 0.7964] | 0.1315 [0.1237, 0.1394] | 0.2190 [0.2125, 0.2256] | 0.2084 [0.1947, 0.2217] | ‚Äî |
| xgboost__age_included | MARRIAGE | 3 | 91 | 20 | 71 | 0.7213 [0.5758, 0.8394] | 0.1492 [0.1066, 0.1981] | 0.2363 [0.2049, 0.2687] | 0.2198 [0.1379, 0.3134] | small n, unstable |
| xgboost__age_included | SEX | 1 | 2402 | 590 | 1812 | 0.7593 [0.7341, 0.7814] | 0.1432 [0.1343, 0.1520] | 0.2361 [0.2299, 0.2423] | 0.2456 [0.2293, 0.2628] | ‚Äî |
| xgboost__age_included | SEX | 2 | 3598 | 737 | 2861 | 0.7419 [0.7129, 0.7699] | 0.1371 [0.1288, 0.1459] | 0.2115 [0.2056, 0.2178] | 0.2048 [0.1927, 0.2177] | ‚Äî |
| random_forest__age_excluded | AGE_BAND | 30_39 | 2249 | 437 | 1812 | 0.7704 [0.7437, 0.7946] | 0.1285 [0.1198, 0.1374] | 0.2048 [0.1974, 0.2126] | 0.1943 [0.1797, 0.2104] | ‚Äî |
| random_forest__age_excluded | AGE_BAND | 40_49 | 1261 | 290 | 971 | 0.7927 [0.7620, 0.8232] | 0.1367 [0.1246, 0.1499] | 0.2164 [0.2060, 0.2275] | 0.2300 [0.2074, 0.2552] | ‚Äî |
| random_forest__age_excluded | AGE_BAND | 50_plus | 573 | 155 | 418 | 0.7960 [0.7511, 0.8366] | 0.1479 [0.1298, 0.1678] | 0.2648 [0.2490, 0.2807] | 0.2705 [0.2343, 0.3068] | ‚Äî |
| xgboost__age_excluded | AGE_BAND | under_30 | 1917 | 445 | 1472 | 0.7744 [0.7440, 0.8019] | 0.1365 [0.1267, 0.1464] | 0.2431 [0.2362, 0.2497] | 0.2321 [0.2139, 0.2508] | ‚Äî |
| xgboost__age_excluded | MARRIAGE | 1 | 2776 | 654 | 2122 | 0.7827 [0.7625, 0.8045] | 0.1389 [0.1309, 0.1469] | 0.2296 [0.2224, 0.2369] | 0.2356 [0.2204, 0.2517] | ‚Äî |
| xgboost__age_excluded | MARRIAGE | 2 | 3133 | 653 | 2480 | 0.7730 [0.7518, 0.7946] | 0.1302 [0.1229, 0.1380] | 0.2183 [0.2116, 0.2259] | 0.2084 [0.1947, 0.2217] | ‚Äî |
| xgboost__age_excluded | MARRIAGE | 3 | 91 | 20 | 71 | 0.7213 [0.5758, 0.8394] | 0.1492 [0.1066, 0.1981] | 0.2363 [0.2049, 0.2687] | 0.2198 [0.1379, 0.3134] | small n, unstable |
| xgboost__age_excluded | SEX | 1 | 2402 | 590 | 1812 | 0.7593 [0.7341, 0.7814] | 0.1432 [0.1343, 0.1520] | 0.2361 [0.2299, 0.2423] | 0.2456 [0.2293, 0.2628] | ‚Äî |
| xgboost__age_excluded | SEX | 2 | 3598 | 737 | 2861 | 0.7419 [0.7129, 0.7699] | 0.1371 [0.1288, 0.1459] | 0.2115 [0.2056, 0.2178] | 0.2048 [0.1927, 0.2177] | ‚Äî |

### Largest threshold-specific subgroup gaps

| Model variant | Grouping | Gap measure | Largest gap | Cutoff | 95% cluster-bootstrap CI | Unstable |
|---|---|---|---:|---:|---|---|
| logistic_regression__age_excluded | AGE_BAND | demographic_parity_difference | 0.0743 | 0.10 | [0.0469, 0.1032] | False |
| logistic_regression__age_excluded | AGE_BAND | equalized_odds_difference | 0.1091 | 0.25 | [0.0705, 0.1542] | False |
| logistic_regression__age_excluded | MARRIAGE | demographic_parity_difference | 0.0485 | 0.25 | [0.0308, 0.0658] | False |
| logistic_regression__age_excluded | MARRIAGE | equalized_odds_difference | 0.0586 | 0.25 | [0.0363, 0.0844] | False |
| logistic_regression__age_excluded | SEX | demographic_parity_difference | 0.0519 | 0.20 | [0.0337, 0.0739] | False |
| logistic_regression__age_excluded | SEX | equalized_odds_difference | 0.0071 | 0.60 | [0.0017, 0.0149] | False |
| logistic_regression__age_included | AGE_BAND | demographic_parity_difference | 0.2284 | 0.25 | [0.1921, 0.2637] | False |
| logistic_regression__age_included | AGE_BAND | equalized_odds_difference | 0.2082 | 0.25 | [0.1698, 0.2476] | False |
| logistic_regression__age_included | MARRIAGE | demographic_parity_difference | 0.1482 | 0.25 | [0.1130, 0.1784] | False |
| logistic_regression__age_included | MARRIAGE | equalized_odds_difference | 0.1546 | 0.25 | [0.1199, 0.1878] | False |
| logistic_regression__age_included | SEX | demographic_parity_difference | 0.0703 | 0.20 | [0.0480, 0.0898] | False |
| logistic_regression__age_included | SEX | equalized_odds_difference | 0.0399 | 0.60 | [0.0188, 0.0624] | False |
| random_forest__age_excluded | AGE_BAND | demographic_parity_difference | 0.1017 | 0.10 | [0.0755, 0.1311] | False |
| random_forest__age_excluded | AGE_BAND | equalized_odds_difference | 0.0990 | 0.10 | [0.0698, 0.1290] | False |
| random_forest__age_excluded | MARRIAGE | demographic_parity_difference | 0.1485 | 0.15 | [0.1166, 0.1822] | False |
| random_forest__age_excluded | MARRIAGE | equalized_odds_difference | 0.1793 | 0.15 | [0.1411, 0.2135] | False |
| random_forest__age_included | AGE_BAND | demographic_parity_difference | 0.1810 | 0.10 | [0.1404, 0.2205] | False |
| random_forest__age_included | AGE_BAND | equalized_odds_difference | 0.1947 | 0.10 | [0.1536, 0.2321] | False |
| random_forest__age_included | MARRIAGE | demographic_parity_difference | 0.1339 | 0.10 | [0.1041, 0.1647] | False |
| random_forest__age_included | MARRIAGE | equalized_odds_difference | 0.1627 | 0.10 | [0.1291, 0.1974] | False |
| random_forest__age_included | SEX | demographic_parity_difference | 0.0733 | 0.20 | [0.0500, 0.0974] | False |
| random_forest__age_included | SEX | equalized_odds_difference | 0.0491 | 0.25 | [0.0243, 0.0749] | False |
| xgboost__age_excluded | AGE_BAND | demographic_parity_difference | 0.1017 | 0.10 | [0.0755, 0.1311] | False |
| xgboost__age_excluded | AGE_BAND | equalized_odds_difference | 0.0990 | 0.10 | [0.0698, 0.1290] | False |
| xgboost__age_excluded | MARRIAGE | demographic_parity_difference | 0.1485 | 0.15 | [0.1166, 0.1822] | False |
| xgboost__age_excluded | MARRIAGE | equalized_odds_difference | 0.1793 | 0.15 | [0.1411, 0.2135] | False |
| xgboost__age_included | AGE_BAND | demographic_parity_difference | 0.1765 | 0.10 | [0.1368, 0.2121] | False |
| xgboost__age_included | AGE_BAND | equalized_odds_difference | 0.1857 | 0.10 | [0.1355, 0.2310] | False |
| xgboost__age_included | MARRIAGE | demographic_parity_difference | 0.1507 | 0.10 | [0.0741, 0.2272] | False |
| xgboost__age_included | MARRIAGE | equalized_odds_difference | 0.2027 | 0.65 | [0.0838, 0.2780] | False |
| xgboost__age_included | SEX | demographic_parity_difference | 0.0760 | 0.15 | [0.0497, 0.1010] | False |
| xgboost__age_included | SEX | equalized_odds_difference | 0.0837 | 0.25 | [0.0358, 0.1341] | False |

Undefined denominators remain unavailable, never coerced to zero. A group/gap estimate is flagged when its sample/class count is small, a point metric is undefined, or fewer than 95% of bootstrap draws are valid. In particular, MARRIAGE category 3 has n=91 and is flagged small-sample.

## Part C ‚Äî AGE ablation

Each candidate pipeline was lefit with AGE excluded using only the 18,000 training partition rows. The original frozen best hyperparameters were reused; the AGE-excluded variant was not searched. XGBoost early stopping used a group-isolated internal split within training only. Validation was used solely for scoring; no test data were accessed.

### AGE-included versus AGE-excluded gap changes

The following rows summarize the largest absolute AGE-excluded-minus-included DP/EO point-estimate change across the diagnostic grid for each candidate/grouping. The CSV retains all 918 model/group/threshold/metric comparisons. CIs are marginal to each policy; the delta has no paired CI.

| Candidate | Grouping | Gap measure | Cutoff | AGE included | AGE excluded | Delta |
|---|---|---|---:|---:|---:|---:|
| logistic_regression | AGE_BAND | demographic_parity_difference | 0.25 | 0.2284 | 0.0743 | -0.1542 |
| logistic_regression | AGE_BAND | equalized_odds_difference | 0.25 | 0.2082 | 0.1091 | -0.0991 |
| logistic_regression | MARRIAGE | demographic_parity_difference | 0.25 | 0.1482 | 0.0485 | -0.0997 |
| logistic_regression | MARRIAGE | equalized_odds_difference | 0.25 | 0.1546 | 0.0586 | -0.0960 |
| logistic_regression | SEX | demographic_parity_difference | 0.0703 | 0.20 | [0.0480, 0.0898] |
| logistic_regression | SEX | equalized_odds_difference | 0.0399 | 0.60 | [0.0188, 0.0624] |
| random_forest | AGE_BAND | demographic_parity_difference | 0.1810 | 0.10 | [0.1404, 0.2205] |
| random_forest | AGE_BAND | equalized_odds_difference | 0.1947 | 0.10 | [0.1536, 0.2321] | False |
| random_forest | MARRIAGE | demographic_parity_difference | 0.1485 | 0.15 | [0.1166, 0.1822] |
| random_forest | MARRIAGE | equalized_odds_difference | 0.1793 | 0.15 | [0.1411, 0.2135] | False |
| random_forest | SEX | demographic_parity_difference | 0.0733 | 0.20 | [0.0500, 0.0974] | False |
| random_forest | SEX | equalized_odds_difference | 0.0491 | 0.25 | [0.0243, 0.0749] | False |
| xgboost__age_excluded | AGE_BAND | demographic_parity_difference | 0.1017 | 0.10 | [0.0755, 0.1311] | False |
| xgboost__age_excluded | AGE_BAND | equalized_odds_difference | 0.0990 | 0.10 | [0.0698, 0.1290] | False |
| xgboost__age_excluded | MARRIAGE | demographic_parity_difference | 0.1485 | 0.15 | [0.1166, 0.1822] | False |
| xgboost__age_excluded | MARRIAGE | equalized_odds_difference | 0.1793 | 0.15 | [0.1411, 0.2135] | False |
| xgboost__age_included | AGE_BAND | demographic_parity_difference | 0.1765 | 0.10 | [0.1368, 0.2121] | False |
| xgboost__age_included | AGE_BAND | equalized_odds_difference | 0.1857 | 0.10 | [0.1355, 0.2310] | False |
| xgboost__age_included | MARRIAGE | demographic_parity_difference | 0.1507 | 0.10 | [0.0741, 0.2272] | False |
| xgboost__age_included | MARRIAGE | equalized_odds_difference | 0.2027 | 0.65 | [0.0838, 0.2780] | False |
| xgboost__age_included | SEX | demographic_parity_difference | 0.0760 | 0.15 | [0.0497, 0.1010] | False |
| xgboost__age_included | SEX | equalized_odds_difference | 0.0837 | 0.25 | [0.0358, 0.1341] | False |

Undefined denominators remain unavailable, never coerced to zero. A group/gap estimate is flagged when its sample/class count is small, a point metric is undefined, or fewer than 95% of bootstrap draws are valid. In particular, MARRIAGE category 3 has n=91 and is flagged small-sample.

## Part C ‚Äî AGE ablation

Each candidate pipeline was refit with AGE excluded using only the 18,000 training partition rows. The original frozen best hyperparameters were reused; the AGE-excluded variant was not searched. XGBoost early stopping used a group-isolated internal split within training only. Validation was used solely for scoring; no test data were accessed.

| Candidate | AGE policy | Validation ROC-AUC | Log loss | Brier | Mean predicted default | Observed default | Raw calibration intercept | Raw calibration slope | Converged |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| logistic_regression | age_excluded | 0.715632 | 0.469269 | 0.146094 | 0.221184 | 0.221167 | -0.0373 | 0.9669 | True |
| logistic_regression | age_included | 0.716171 | 0.468149 | 0.145685 | 0.221406 | 0.221167 | -0.0356 | 0.9697 | True |
| random_forest | age_excluded | 0.783291 | 0.428752 | 0.134715 | 0.223035 | 0.221167 | -0.0159 | 0.9980 | True |
| random_forest | age_included | 0.783576 | 0.428248 | 0.134460 | 0.222850 | 0.221167 | -0.0024 | 1.0094 | True |
| xgboost | age_excluded | 0.786883 | 0.425889 | 0.133666 | 0.221677 | 0.221167 | 0.0139 | 1.0162 | True |
| xgboost | age_included  | 0.788417 | 0.424908 | 0.133243 | 0.222052 | 0.221167 | 0.0105 | 1.0157 | True |

Detailed only for risk profiles of AGE-included candidates; full table files in the artifact include age_excluded variants. All risk-profile information about the excluded variants remains in the authorized artifact table.

### AGE-included versus AGE-excluded gap changes

The following rows summarize the largest absolute AGE-excluded-minus-included DP/EO point-estimate change across the diagnostic grid for each candidate/grouping. The CSV retains all 918 model/group/threshold/metric comparisons. CIs are marginal to each policy; the delta has no paired CI.

| Candidate | Grouping | Gap measure | Cutoff | AGE included | AGE excluded | Delta |
|---|---|---|---:|---:|---:|---:|
| logistic_regression | AGE_BAND | demographic_parity_difference | 0.25 | 0.2284 | 0.0743 | -0.1542 |
| logistic_regression | AGE_BAND | equalized_odds_difference | 0.25 | 0.2082 | 0.1091 | -0.0991 |
| logistic_regression | MARRIAGE | demographic_parity_difference | 0.25 | 0.1482 | 0.0485 | -0.0997 |
| logistic_regression | MARRIAGE | equalized_odds_difference | 0.25 | 0.1546 | 0.0586 | -0.0960 |
| logistic_regression | SEX | demographic_parity_difference | 0.0703 | 0.20 | [0.0480, 0.0898] |
| logistic_regression | SEX | equalized_odds_difference | 0.0399 | 0.60 | [0.0188, 0.0624] |
| random_forest | AGE_BAND | demographic_parity_difference | 0.1810 | 0.10 | [0.1404, 0.2205] |
| random_forest | AGE_BAND | equalized_odds_difference | 0.1947 | 0.10 | [0.1536, 0.2321] | False |
| random_forest | MARRIAGE | demographic_parity_difference | 0.1485 | 0.15 | [0.1166, 0.1822] |
| random_forest | MARRIAGE | equalized_odds_difference | 0.1793 | 0.15 | [0.1411, 0.2135] | False |
| random_forest | SEX | demographic_parity_difference | 0.0733 | 0.20 | [0.0500, 0.0974] | False |
| random_forest | SEX | equalized_odds_difference | 0.0491 | 0.25 | [0.0243, 0.0749] | False |
| xgboost__age_excluded | AGE_BAND | demographic_parity_difference | 0.1017 | 0.10 | [0.0755, 0.1311] | False |
| xgboost__age_excluded | AGE_BAND | equalized_odds_difference | 0.0990 | 0.10 | [0.0698, 0.1290] | False |
| xgboost__age_excluded | MARRIAGE | demographic_parity_difference | 0.1485 | 0.15 | [0.1166, 0.1822] | False |
| xgboost__age_excluded | MARRIAGE | equalized_odds_difference | 0.1793 | 0.15 | [0.1411, 0.2135] | False |
| xgboost__age_included | AGE_BAND | demographic_parity_difference | 0.1765 | 0.10 | [0.1368, 0.2121] | False |
| xgboost__age_included | AGE_BAND | equalized_odds_difference | 0.1857 | 0.10 | [0.1355, 0.2310] | False |
| xgboost__age_included | MARRIAGE | demographic_parity_difference | 0.1507 | 0.10 | [0.0741, 0.2272] | False |
| xgboost__age_included | MARRIAGE | equalized_odds_difference | 0.2027 | 0.65 | [0.0838, 0.2780] | False |
| xgboost__age_included | SEX | demographic_parity_difference | 0.0760 | 0.15 | [0.0497, 0.1010] | False |
| xgboost__age_included | SEX | equalized_odds_difference | 0.0837 | 0.25 | [0.0358, 0.1341] | False |

Undefined denominators remain unavailable, never coerced to zero. A group/gap estimate is flagged when its sample/class count is small, a point metric is undefined, or fewer than 95% of bootstrap draws are valid. In particular, MARRIAGE category 3 has n=91 and is flagged small-sample.

## Part C ‚Äî AGE ablation

Each candidate pipeline was refit with AGE excluded using only the 18,000 training partition rows. The original frozen best hyperparameters were reused; the AGE-excluded variant was not searched. XGBoost early stopping used a group-isolated internal split within training only. Validation was used solely for scoring; no test data were accessed.

| Candidate | AGE policy | Validation ROC-AUC | Log loss | Brier | Mean predicted default | Observed default | Raw calibration intercept | Raw calibration slope | Converged |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| logistic_regression | age_excluded | 0.715632 | 0.469269 | 0.146094 | 0.221184 | 0.221167 | -0.0373 | 0.9669 | True |
| logistic_regression | age_included | 0.716171 | 0.468149 | 0.145685 | 0.221406 | 0.221167 | -0.0356 | 0.9697 | True |
| random_forest | age_excluded | 0.783291 | 0.428752 | 0.134715 | 0.223035 | 0.221167 | -0.0159 | 0.9980 | True |
| random_forest | age_included | 0.783576 | 0.428248 | 0.134460 | 0.222850 | 0.221167 | -0.0024 | 1.0094 | True |
| xgboost | age_excluded | 0.786883 | 0.425889 | 0.133666 | 0.221677 | 0.221167 | 0.0139 | 1.0162 | True |
| xgboost | age_included | 0.788417 | 0.424908 | 0.133243 | 0.222052 | 0.221167 | 0.0105 | 1.0157 | True |

The above table isn't comparing calibration diagnostics recommendations, it is just descriptive. The primary counts changed slightly between AGE policies.

### AGE-included versus AGE-excluded gap changes

The following rows summarize the largest absolute AGE-excluded-minus-included DP/EO point-estimate change across the diagnostic grid for each candidate/grouping. The CSV retains all 918 model/group/threshold/metric comparisons. CIs are marginal to each policy; the delta has no paired CI.

| Candidate | Grouping | Gap measure | Cutoff | AGE included | AGE excluded | Delta |
|---|---|---|---:|---:|---:|---:|
| logistic_regression | AGE_BAND | demographic_parity_difference | 0.25 | 0.2284 | 0.0743 | -0.1542 |
| logistic_regression | AGE_BAND | equalized_odds_difference | 0.25 | 0.2082 | 0.1091 | -0.0991 |
| logistic_regression | MARRIAGE | demographic_parity_difference | 0.25 | 0.1482 | 0.0485 | -0.0997 |
| logistic_regression | MARRIAGE | equalized_odds_difference | 0.25 | 0.1546 | 0.0586 | -0.0960 |
| logistic_regression | SEX | demographic_parity_difference | 0.0703 | 0.20 | [0.0480, 0.0898] |
| logistic_regression | SEX | equalized_odds_difference | 0.0399 | 0.60 | [0.0188, 0.0624] |
| random_forest | AGE_BAND | demographic_parity_difference | 0.1810 | 0.10 | [0.1404, 0.2205] |
| random_forest | AGE_BAND | equalized_odds_difference | 0.1947 | 0.10 | [0.1536, 0.2321] | False |
| random_forest | MARRIAGE | demographic_parity_difference | 0.1485 | 0.15 | [0.1166, 0.1822] |
| random_forest | MARRIAGE | equalized_odds_difference | 0.1793 | 0.15 | [0.1411, 0.2135] | False |
| random_forest | SEX | demographic_parity_difference | 0.0733 | 0.20 | [0.0500, 0.0974] | False |
| random_forest | SEX | equalized_odds_difference | 0.0491 | 0.25 | [0.0243, 0.0749] | False |
| xgboost__age_excluded | AGE_BAND | demographic_parity_difference | 0.1017 | 0.10 | [0.0755, 0.1311] | False |
| xgboost__age_excluded | AGE_BAND | equalized_odds_difference | 0.0990 | 0.10 | [0.0698, 0.1290] | False |
| xgboost__age_excluded | MARRIAGE | demographic_parity_difference | 0.1485 | 0.15 | [0.1166, 0.1822] | False |
| xgboost__age_excluded | MARRIAGE | equalized_odds_difference | 0.1793 | 0.15 | [0.1411, 0.2135] | False |
| xgboost__age_included | AGE_BAND | demographic_parity_difference | 0.1765 | 0.10 | [0.1368, 0.2121] | False |
| xgboost__age_included | AGE_BAND | equalized_odds_difference | 0.1857 | 0.10 | [0.1355, 0.2310] | False |
| xgboost__age_included | MARRIAGE | demographic_parity_difference | 0.1507 | 0.10 | [0.0741, 0.2272] | False |
| xgboost__age_included | MARRIAGE | equalized_odds_difference | 0.2027 | 0.65 | [0.0838, 0.2780] | False |
| xgboost__age_included | SEX | demographic_parity_difference | 0.0760 | 0.15 | [0.0497, 0.1010] | False |
| xgboost__age_included | SEX | equalized_odds_difference | 0.0837 | 0.25 | [0.0358, 0.1341] | False |

Undefined denominators remain unavailable, never coerced to zero. A group/gap estimate is flagged when its sample/class count is small, a point metric is undefined, or fewer than 95% of bootstrap draws are valid. In particular, MARRIAGE category 3 has n=91 and is flagged small-sample.

## Part C ‚Äî AGE ablation

Each candidate pipeline was refit with AGE excluded using only the 18,000 training partition rows. The original frozen best hyperparameters were reused; the AGE-excluded variant was not searched. XGBoost early stopping used a group-isolated internal split within training only. Validation was used solely for scoring; no test data were accessed.

| Candidate | AGE policy | Validation ROC-AUC | Log loss | Brier | Mean predicted default | Observed default | Raw calibration intercept | Raw calibration slope | Converged |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| logistic_regression | age_excluded | 0.715632 | 0.469269 | 0.146094 | 0.221184 | 0.221167 | -0.0373 | 0.9669 | True |
| logistic_regression | age_included | 0.716171 | 0.468149 | 0.145685 | 0.221406 | 0.221167 | -0.0356 | 0.9697 | True |
| random_forest | age_excluded | 0.783291 | 0.428752 | 0.134715 | 0.223035 | 0.221167 | -0.0159 | 0.9980 | True |
| random_forest | age_included | 0.783576 | 0.428248 | 0.134460 | 0.222850 | 0.221167 | -0.0024 | 1.0094 | True |
| xgboost | age_excluded | 0.786883 | 0.425889 | 0.133666 | 0.221677 | 0.221167 | 0.0139 | 1.0162 | True |
| xgboost | age_included _çŒM»ççLåLÃÃç»ååååLàåååLMç»åLHKåMM»ùYHÇïHXõ›ôHXõH\€â›€€\\ö[ô»ÿ[Xúò][€àXY€õ‹›X‹»ôX€€[Y[ô][€úÀ&¢∑°â◊^