# Independent validation addendum

**Status:** PASS WITH LIMITATIONS — controlled frozen-artifact compatibility, no-refit train/validation diagnostics, subgroup and feature challenges, and validation-only singleton/pair challenge completed. The separate challenger-fit baseline below is historical and was not repeated in the current no-refit pass; missingness stress and approval-dependent work remain blocked or not run.  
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

MARRIAGE category 3 is flagged small-sample (n=91); its subgroup ROC-AUC intervals are wide (for example, 0.520–0.834 for Logistic Regression). These are subgroup performance descriptions, not a fairness pass/fail or causal disparity claim. No decision threshold was supplied, so selection-rate, TPR/FPR, demographic-parity and equalized-odds metrics were **not run**. Record-bootstrap subgroup intervals do not preserve duplicate clusters; they should be read alongside the cluster-bootstrap review and not as cluster-adjusted fairness intervals. The statement that threshold-dependent metrics were not run refers specifically to this Account 3 independent no-refit assessment; it does not describe the separate Account 5 diagnostic supplement appended below.

## Historical independent challenger baseline (not run in current no-refit refresh)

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
| Independent fixed Logistic Regression with group-aware CV (historical baseline) | **Completed earlier; not repeated in current no-refit pass** |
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



## Current artifact close-out — 28 November 2026

This section supersedes the older run and artifact IDs in the historical provenance and workflow sections above. Those older references remain as historical review lineage only.

### Latest upstream provenance

- Controlled training run **46134589735**, artifact **15260620104**, model source SHA db0e12a2dc0d18d7a3befe2028992bbcc001ecd5, archive SHA256 8c55a6120edb20ba06135f20638a72c38d00097556d7d33601daa3e2d4074449. Training provenance records local integration commit c79791388979f8f40d2722ea1ceb697cca012278 and Data Engineering source SHA 28c066294de346c32a53f8ac425fa7f2159f3d7d. The duplicate run 46135031900 / artifact 15260665457 is not part of the selected evidence.
- Current Data Engineering run **46147611839**, artifact **15264840781**, source SHA 43f4895873ca1b6ca95ab47284f4bdd6e82267a7, archive SHA256 16d5becb2cd61f3465dab719b6f45b59d2d775a78df8a990660045aa615b33ca.
- These training and Data Engineering source revisions differ. The verifier records this difference; compatibility is established by matching prepared-data hash, split membership hashes, prediction/label hashes, split manifest/index hashes, sidecar file hashes and row-key/group joins, not by claiming identical commits.
- Prepared data SHA256: e0950b3b66ead082139f09b01deddf92900bcd0486562bfe01f06cf9a88162f2. Training membership SHA256: cd6ce7af97867230e4e6754a2f422ceaa44785642c867deb66911056fb61d5b8. Validation membership SHA256: c45be8fe273c8d300d2d454a888b8a53cd285302b464ef3eb7bc7b1be2116b1b.
- Validation predictions SHA256: 793af16d422e81891cfd3ac7ec9c85a12f26bb9a2b6cfd36f170fb7857a0c1d8. Canonical validation labels SHA256: 94ee8fb84cf206e60328a52b206863ad4146d4736b4ea05adeff0ef2a5dd5552. Split manifest SHA256: da8600ee1cb741323e342bc4ec47f5662c86ee6435de642e2f08742f85969d2e. Split-index SHA256: c91211d7418dd19a5e54c0161a89abf3913035fb960a51b47142f4fb33a2e103.

### Model portability and sidecar integrity

Independent train-validation sidecar assessment workflow **46151375018** completed successfully on the code-equivalent commit fda90f94a40a3c8f86f770bcc25d2baa56ae1010 and emitted combined evidence artifact **15265792911**. Its clean-environment verification JSON SHA256 is 9c1be87ce95edeb5b59e1c06b85b897b8d306553dfd8fc9c9aa5e36580fca6ba. All three fitted pipelines were loaded in fresh isolated Python processes with imports from src/development blocked. Each reproduced all 6,000 frozen validation predictions with maximum absolute probability difference 0.0. The artifact and manifest hashes matched the training provenance.

The data sidecar verifier confirmed 18,000 train rows and 6,000 validation rows, the canonical 21-feature schema, separately persisted SEX/MARRIAGE fields, no sensitive/target/ID fields in predictors, canonical validation labels equal to the validation label sidecar, both train and validation duplicate-group sidecars agree with split-index rows, train/validation keys and group IDs are disjoint, no group crosses train/validation/test, and no test sidecar files were exported. The original raw validation calculations were not repeated; the earlier raw-review prediction, label and membership hashes match the current frozen evidence.

### Singleton versus repeated-pair validation challenge

Final specialist workflow **46151899953** completed successfully on implementation commit **852531ac3becce8faf6a13297ff7ed87ed9424a0** and produced artifact **15265713290** (30-day retention). It verified clean portability, sidecar integrity, independent train/validation diagnostics and the group-type challenge. Inputs were restricted to frozen validation predictions, canonical validation labels, duplicate-group IDs and split membership evidence. No sensitive attributes or test-partition content were read.

The 6,000-row validation partition contains **5,977 groups**: 5,954 singleton groups (5,954 rows) and 23 repeated pairs (46 rows). Singleton rows contain 1,311 defaults and 4,643 non-defaults (22.02% default rate). Repeated-pair rows contain 16 defaults and 30 non-defaults (34.78% default rate); six pairs have conflicting labels, five are all-default and 12 are all-non-default. The pair sample is only 23 groups.

| Candidate | Group type | Groups / rows | Default rate | ROC-AUC | Average precision | Log loss | Brier |
|---|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | Singleton | 5,954 / 5,954 | 22.02% | 0.7183 | 0.4989 | 0.4655 | 0.1448 |
| Logistic Regression | Repeated pair | 23 / 46 | 34.78% | 0.4292 | 0.4093 | 0.8095 | 0.2654 |
| Random Forest | Singleton | 5,954 / 5,954 | 22.02% | 0.7838 | 0.5506 | 0.4267 | 0.1338 |
| Random Forest | Repeated pair | 23 / 46 | 34.78% | 0.6083 | 0.4271 | 0.6240 | 0.2182 |
| XGBoost | Singleton | 5,954 / 5,954 | 22.02% | 0.7888 | 0.5571 | 0.4233 | 0.1326 |
| XGBoost | Repeated pair | 23 / 46 | 34.78% | 0.5396 | 0.3815 | 0.6325 | 0.2216 |

Mean predicted probabilities also differ: Random Forest 0.2219 singleton versus 0.3489 repeated pair; XGBoost 0.2213 versus 0.3215. For every one of the 23 pairs, all three models assign identical raw scores to both rows (maximum within-pair probability range 0.0). That is expected for duplicate feature vectors; six pairs nevertheless have conflicting observed labels.

A stratified cluster percentile bootstrap (1,000 resamples, seed 42) sampled whole groups with replacement independently within the singleton and repeated-pair strata. Pair-minus-singleton estimates and 95% percentile intervals:

| Candidate | Metric | Pair minus singleton | 95% interval |
|---|---|---:|---:|
| Logistic Regression | ROC-AUC | -0.2892 | [-0.5303, -0.0340] |
| Logistic Regression | Average precision | -0.0896 | [-0.3241, +0.1859] |
| Logistic Regression | Log loss | +0.3440 | [+0.0441, +0.7048] |
| Logistic Regression | Brier | +0.1206 | [+0.0173, +0.2376] |
| Random Forest | ROC-AUC | -0.1755 | [-0.3797, -0.0081] |
| Random Forest | Average precision | -0.1235 | [-0.2743, +0.1016] |
| Random Forest | Log loss | +0.1973 | [+0.0926, +0.3056] |
| Random Forest | Brier | +0.0844 | [+0.0344, +0.1355] |
| XGBoost | ROC-AUC | -0.2492 | [-0.4524, -0.0689] |
| XGBoost | Average precision | -0.1757 | [-0.3353, +0.0384] |
| XGBoost | Log loss | +0.2092 | [+0.0829, +0.3360] |
| XGBoost | Brier | +0.0891 | [+0.0309, +0.1488] |

These are descriptive differences on one fixed validation partition, not causal estimates, fairness measures or model-selection evidence. Only 23 repeated-pair groups are available; intervals are wide, and average-precision intervals cross zero for all candidates.

The final full-validation group bootstrap was rerun on workflow **46151899929**, artifact **15265079249**, on the same implementation commit, using 5,977 duplicate groups and 1,000 resamples (seed 42). Resample sizes ranged from 5,984 to 6,016 rows (mean 5,999.914). Group-to-row interval-width ratios ranged from **0.913 to 1.052**, so group intervals were not uniformly wider. This addresses the known duplicate-feature grouping only.

### Challenger and existing diagnostics

The independent fixed Logistic Regression challenger used 18,000 training rows and 17,922 training groups; five-fold StratifiedGroupKFold grouped by duplicate_group_id; preprocessing was fit within each fold. CV ROC-AUC was 0.72514 ± 0.01161, CV log-loss 0.46524 ± 0.00538 and CV Brier 0.14439. Frozen validation ROC-AUC was 0.71613, log-loss 0.46827 and Brier 0.14569. Validation labels were used only for diagnostics, not fitting. No hyperparameter search was performed and no champion was selected.

Existing addendum diagnostics remain descriptive: subgroup performance across SEX, MARRIAGE and AGE bands; a small-sample warning for MARRIAGE category 3 (n=91); bounded monetary perturbation at ±5% and ±10%; grouped permutation importance; partial dependence on LIMIT_BAL, AGE and PAY_1; and ordinal repayment-code probes (7/52 LR, 17/52 RF, 11/52 XGBoost). Record-bootstrap subgroup intervals do not preserve duplicate clusters. These are not fairness certification or causal feature-effect claims.

Random Forest training manifests record a mean CV log-loss validation-minus-train gap of 0.0996 and mean CV ROC-AUC train-minus-validation gap of 0.1422; all five fold ROC-AUC gaps were positive (approximately 0.1230–0.1612). This is a generalisation-risk diagnostic, not a diagnosis of cause or an automatic rejection. The DQ-01 group composition is a plausible representativeness consideration, not a proven explanation. No hyperparameters were changed.

### Reproducible commands

~~~bash
python scripts/verify_validation_artifact_handoff.py --training-artifact-dir /tmp/creditguard-training-artifact --data-artifact-dir /tmp/creditguard-data-artifact --output-json /tmp/creditguard-clean-verification/clean_environment_artifact_verification.json
PYTHONPATH=src python scripts/run_validation_sidecar_assessment.py --training-artifact-dir /tmp/creditguard-training-artifact --data-artifact-dir /tmp/creditguard-data-artifact --verification-artifact-dir /tmp/creditguard-clean-verification --output-dir /tmp/creditguard-independent-validation-extension --permutation-repeats 5 --random-seed 42
python scripts/run_validation_group_type_challenge.py --training-artifact-dir /tmp/creditguard-training-artifact --data-artifact-dir /tmp/creditguard-data-artifact --output-dir /tmp/creditguard-independent-validation-extension/group_type_challenge --n-resamples 1000 --seed 42
~~~

### Explicit boundaries and final disposition

**PASS WITH LIMITATIONS.** Current model/data artifact compatibility, isolated-process model portability, prediction parity, sidecar integrity, sensitive-field separation, duplicate-group isolation, independent challenger, subgroup diagnostics, monetary sensitivity, feature challenges, full-validation group bootstrap and singleton/pair challenge have completed.

Missingness stress is **blocked** pending the Serving owner's missing-value policy. Threshold-dependent fairness metrics require an owner-approved threshold and were not run. Calibration fitting/approval, threshold selection, champion declaration and serving approval remain with their respective owners. Test features, labels, predictions and performance were not read; no candidates were retrained; no hyperparameter search or tuning was performed; no calibration was fit; no fairness certification or champion selection was made.


## Final verification on the implementation head

The last implementation/documentation head tested for PR #11 is **852531ac3becce8faf6a13297ff7ed87ed9424a0**. On that exact SHA:

- CreditGuard CI **46151903996** — success (Ruff and the full configured pytest suite); EDA evidence artifact **15265643168**.
- Independent validation checks **46151903982** — success (synthetic independent validation suite and reproducible synthetic example).
- Group-aware validation uncertainty **46151899929** — success; artifact **15265079249**.
- Independent train-validation sidecar assessment **46151899953** — success; artifact **15265713290**. The clean-load JSON SHA256 is **1db9f7221e844cc151b3752d28f0be93a5115d683c3f47cd3a2b95b4c35a2fdf**. It records all three candidate prediction reproductions at maximum absolute difference 0.0, verified artifact hashes, no development import and no test labels/features/predictions/performance read.

No model, calibration, threshold, champion or serving-readiness behavior was changed. This is the tested implementation SHA; the follow-up documentation update does not change implementation behavior.

## Current artifact integrity refresh — 28 November 2026

The current input-sidecar refresh is documented in `reports/current_artifact_validation_refresh.md`. It supersedes the older Data Engineering sidecar source ID recorded in the earlier assessment sections above, but does not silently relabel or recalculate the historical numeric results.

The selected current inputs are training run **46134589735** / artifact **15260620104** (archive SHA256 `8c55a6120edb20ba06135f20638a72c38d00097556d7d33601daa3e2d4074449`) and Data Engineering run **46147611839** / artifact **15264840781** (archive SHA256 `16d5becb2cd61f3465dab719b6f45b59d2d775a78df8a990660045aa615b33ca`). All eight train/validation sidecars in the current data archive were checked against their manifest hashes; row counts, unique row keys, dataset hash and train/validation membership hashes match the controlled handoff. The frozen validation predictions, canonical labels, split-manifest and split-index hashes also match the controlled training bundle.

The current real-data assessment path has been changed so it does not fit the independent Logistic Regression challenger. Existing challenger CV/metric tables in this document belong to the earlier, explicitly separate baseline experiment and are not results from the current no-refit refresh. The current run may load the three already-fitted candidates for validation prediction parity and diagnostics only. No new fitting or retraining, hyperparameter search, calibration, threshold selection, champion selection, or final-test evaluation is authorized or performed in this refresh.

Test sidecars are absent from the current data artifact; the data manifest records `test_data_exported: false`, and the frozen training provenance records `test_data_accessed: false`. Split membership metadata remains available for provenance checks, but no test feature, label, sensitive-attribute, prediction or performance values are exported or used.


## PR #11 exact-head closeout — 29 November 2026

The current PR head is **fec48fe6149de2f5f2bd3437bcc345802b4562f4** on `phase2/validation-foundation`, targeting `release/creditguard-integrated` at `2f4046ae4a5311d0ffed22b84870469a9c8db11b`. PR #11 is open, unmerged, non-draft and mergeable. The exact-head verification table, current controlled input provenance, preserved historical metric interpretation, DQ-01 and historical-dataset limitations, and owner-controlled blockers are consolidated in [current_artifact_validation_refresh.md](current_artifact_validation_refresh.md) and its machine-readable companion [current_artifact_validation_refresh.json](current_artifact_validation_refresh.json).

| Exact-head workflow | Run | Result |
|---|---:|---|
| [CreditGuard CI](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46159379563) | 46159379563 | **Success** — Ruff; 334 passed, 3 warnings; data/EDA/sidecar/DQ-01 and notebook steps passed |
| [Independent validation checks](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46159379555) | 46159379555 | **Success** — Ruff; 96 passed, 3 warnings; synthetic example passed |
| [Independent sidecar assessment](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46159379571) | 46159379571 | **Success** — artifact 15268697904, SHA256 `0cdec0483544312571fbd8a1db08f90cfcf1b4e692ad1d038e0fa037e6af2016` |
| [Group-aware validation uncertainty](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46159379686) | 46159379686 | **Success** — artifact 15268583012, SHA256 `1939bea8608d9ba5c251e7db02e26995fe64b7392a29f2b96215dc444ba3901b` |

Both specialist output artifacts are bound by GitHub metadata to the exact head above and were unexpired at verification. The sidecar workflow verifies controlled training run 46134589735/artifact 15260620104 and Data Engineering run 46147611839/artifact 15264840781 before downloading; excluded duplicate training run 46135031900/artifact 15260665457 is not used. No raw validation calculations were repeated, no model was fitted or refitted in this no-refit pass, and no calibration, threshold selection, champion selection, serving approval or final-test evaluation was performed. The independent Logistic Regression challenger results elsewhere in this addendum are explicitly historical and not current-refresh evidence.

**Final disposition: PASS WITH LIMITATIONS.** Missingness stress, approved calibration/threshold work and the final-test gate remain blocked or not run as described above. This is not production approval or fairness certification; the project owner retains the integration decision.

## Candidate selection and threshold-dependent fairness supplement — Account 5

This is a separate development-stage validation supplement integrated through [replacement PR #48](https://github.com/sharanyasharma8/CreditGuard/pull/48). It supplements the Account 3 no-refit assessment above; it does not revise Account 3's workflow scope, independently rerun its subgroup diagnostics, or turn any diagnostic cutoff into an operating policy.

### Registered candidate disposition

The registered rule in `config/validation_criteria.yaml` is unchanged:
- training-only cross-validation negative log-loss as the primary tuning/ranking metric;
- candidates within 0.005 of the best validation ROC-AUC;
- converged raw validation calibration slope in [0.90, 1.10];
- the registered simplicity order Logistic Regression → Random Forest → XGBoost.

The controlled comparison identifies **Random Forest as the development candidate**. Random Forest and XGBoost are inside the AUC tolerance and pass the raw calibration-slope range; Random Forest ranks ahead by the registered simplicity order. This is not a production champion or final approval.

### Diagnostic threshold sweep

The fixed grid contains 17 cutoffs from **0.10 to 0.90** in 0.05 increments. Selection rate, TPR, FPR, precision, demographic-parity differences and equalized-odds differences are calculated over the candidate and AGE-ablation variants. The grid is explicitly diagnostic only.

The maximum observed demographic-parity difference was **0.2284** and the maximum equalized-odds difference was **0.2093**. These are maxima across model variants and diagnostic cutoffs, not findings at an approved operating threshold. DP and EO differences are descriptive comparisons; they do not prove discrimination or the absence of discrimination, and are not a fairness pass/fail test.

Uncertainty uses 1,000 duplicate-group bootstrap resamples with seed 42 across 5,977 validation clusters (23 repeated groups). These are duplicate-cluster resamples, not record-bootstrap intervals.

### Subgroup calibration and support withholding

The calibration assessment contains **138 profiles**: **120 estimable diagnostic fits** and **18 withheld** under the minimum support screen (at least 100 rows, at least 20 observations in each outcome class and at least 30 duplicate-group clusters). In particular, MARRIAGE category 3 has **91 validation observations** and its calibration GLM remains withheld; the SEX×MARRIAGE cells with 43 and 48 observations are also withheld across the six model variants. Their observed rates and Brier estimates remain descriptive only.

Pairwise SEX×AGE_BAND and SEX×MARRIAGE profiles are included; no three-way intersection is emitted. Exploratory paired intervals are not multiplicity-adjusted.

### Exact source and artifact binding

The exact integrated code SHA, workflow run ID, upstream artifact identities and generated output SHA256 values are recorded in `provenance_manifest.json` inside the `creditguard-model-decision-diagnostics` artifact attached to PR #48's exact-head workflow. The `source_commit` field identifies the precise integration revision; `input_sha256` and `output_sha256` bind the frozen inputs and generated report/tables. The archive digest is available from GitHub Actions artifact metadata and is recorded in PR #48. Do not substitute the historical PR #38 source SHA or historical ZIP digest as the integrated-code evidence reference.

The full machine-readable and narrative results are in [MODEL_DECISION_AND_FAIRNESS_DIAGNOSTICS.md](MODEL_DECISION_AND_FAIRNESS_DIAGNOSTICS.md) and `reports/validation/fairness/`.

### Boundaries

No final-test data/outcomes were accessed; no frozen candidate models were refit; no calibrator was fitted; no operating threshold was selected or recommended; no production champion was declared; and no fairness certification or production-use approval is made. The grid-wide DP/EO maxima and subgroup contrasts remain descriptive development diagnostics only.

