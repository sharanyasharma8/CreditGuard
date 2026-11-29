# Current validation artifact refresh — 2026-11-28

## Scope

**Historical snapshot qualification — MR-11:** this 28 November refresh predates upstream exporter remediation. A later governance review found aggregate final-test outcome-summary metadata and test row identifiers in upstream split/data-quality exports; these were redacted from the distributable governance evidence. This historical snapshot must not be used to attest to a strictly untouched final-test metadata boundary. No row-level final-test records or final-test performance metrics were used in the validation work described here. Independent inspection of newly generated real-data exports remains required.

This is a provenance and input-integrity refresh for the independent validation workstream. It supersedes the older data-sidecar source identity in earlier reports. It does not replace the separately documented historical raw-validation metric tables.

No model was fit or refit. The three frozen candidate estimators may be loaded for prediction parity and validation-only diagnostics. No calibration, threshold search, champion selection, tuning or final-test evaluation was performed.

## Controlled source artifacts

| Role | Workflow run | Artifact | SHA256 |
|---|---:|---:|---|
| Frozen model training | 46134589735 | 15260620104 | `8c55a6120edb20ba06135f20638a72c38d00097556d7d33601daa3e2d4074449` |
| Paired clean-process verification | 46135028121 | 15260038480 | `0a85e55c22e656149c997f83fb572b0d88a5d3ec374316d1b7704cebe9c5d52e` |
| Data Engineering train/validation sidecars | 46147611839 | 15264840781 | `16d5becb2cd61f3465dab719b6f45b59d2d775a78df8a990660045aa615b33ca` |

The controlled training provenance distinguishes the model source revision `db0e12a2dc0d18d7a3befe2028992bbcc001ecd5`, local integration commit `c79791388979f8f40d2722ea1ceb697cca012278` and Data Engineering source revision `28c066294de346c32a53f8ac425fa7f2159f3d7d`. The current sidecar producer revision is `43f4895873ca1b6ca95ab47284f4bdd6e82267a7`. These revision roles are distinct and are not collapsed.

## Frozen validation prediction and split evidence

The controlled training archive contains the validation-only canonical labels and raw prediction export:

| Item | SHA256 |
|---|---|
| Validation predictions Parquet | `793af16d422e81891cfd3ac7ec9c85a12f26bb9a2b6cfd36f170fb7857a0c1d8` |
| Canonical validation labels | `94ee8fb84cf206e60328a52b206863ad4146d4736b4ea05adeff0ef2a5dd5552` |
| Split manifest | `da8600ee1cb741323e342bc4ec47f5662c86ee6435de642e2f08742f85969d2e` |
| Split indices | `c91211d7418dd19a5e54c0161a89abf3913035fb960a51b47142f4fb33a2e103` |

The validation partition has 6,000 rows, 1,327 defaults and 4,673 non-defaults. Each of the three candidates has 6,000 frozen validation predictions. The dataset SHA256 is `e0950b3b66ead082139f09b01deddf92900bcd0486562bfe01f06cf9a88162f2`; training and validation membership SHA256 values are `cd6ce7af97867230e4e6754a2f422ceaa44785642c867deb66911056fb61d5b8` and `c45be8fe273c8d300d2d454a888b8a53cd285302b464ef3eb7bc7b1be2116b1b`.

## Eight sidecars independently checked

The current data ZIP contains these files under `data/processed/validation_sidecars/`. Their SHA256 values were recomputed from the downloaded artifact and match the entries in `validation_sidecar_manifest.json`.

| Split | File | Rows | SHA256 |
|---|---|---:|---|
| Train | `train_features.csv` | 18,000 | `524d39006486953049a0a62c2ae2c07084464d6ec08482943c4674f0c7b7476f` |
| Train | `train_labels.csv` | 18,000 | `8163f35ec6103aeeb122f9767a0ee7ebf65ab4fc555c1e617fc183a42d455871` |
| Train | `train_sensitive_attributes.csv` | 18,000 | `524bc8680f221a60452e95020889b218a0177a7ad3268e6c9f03a304a23b053e` |
| Train | `train_duplicate_groups.csv` | 18,000 | `853a0098da0a23c24be1d05878b9accdc851ffe3dc987c6d829ff2b84282660d` |
| Validation | `validation_features.csv` | 6,000 | `ec52f362389aff0a6c75749d4e99b18f5fb5cad8c0e20ea91132e4c3ee406465` |
| Validation | `validation_labels.csv` | 6,000 | `94ee8fb84cf206e60328a52b206863ad4146d4736b4ea05adeff0ef2a5dd5552` |
| Validation | `validation_sensitive_attributes.csv` | 6,000 | `405aa751e60f464d1fade42802360021c1b3c5e72324d48c4711592e1ade1ac2` |
| Validation | `validation_duplicate_groups.csv` | 6,000 | `1c406a519345a3afc826a2cfe28d05de7573d3389dc576fd39b7da84d44f0fde` |

All eight files have the expected row counts and consistent unique row-key membership within each split. The feature exports use the canonical 21 model features and do not include ID, target, SEX or MARRIAGE columns. Sensitive attributes, labels and duplicate-group IDs are kept in separate sidecars. Dataset, train-membership and validation-membership digests match the frozen model provenance and sidecar manifest.

## Test-data boundary

The current Data Engineering manifest reports `test_data_exported: false`; the artifact has no test feature, test label, test sensitive-attribute or test prediction sidecars. Training provenance records `test_data_accessed: false`. Split membership metadata may describe which source rows belong to each partition, but it is not a test-feature or test-outcome export. The validation assessment is restricted to the frozen train/validation sidecars and validation predictions.

## Current assessment disposition

- Artifact archive digests, the eight sidecar file hashes, row counts, row-key uniqueness and split provenance: **verified locally**.
- Clean-process artifact loading and prediction parity: the paired verifier workflow is recorded as **success** for the controlled artifact.
- Validation-only subgroup, grouped uncertainty, feature explainability and bounded sensitivity: run only against the frozen candidates and validation partition in the updated workflow; the exact-head workflow result is recorded separately when available.
- Independent challenger fitting: **not run** in this refresh because model fitting/retraining is outside the current authorization.

**Scope clarification:** this statement is specific to this no-refit refresh and remains true for that run. A separate task-scoped conceptual-challenge workflow (PR #45; source revision `f590c534766c6c7b6678508a6e63b6b8016371fa`) did fit an independent statsmodels Logistic Regression comparator on the 18,000 training sidecar rows only and scored it on 6,000 validation rows only. That separate experiment is not being retroactively attributed to this refresh. Its fit scope and exact evidence hashes are documented in [conceptual_challenge_integration.md](conceptual_challenge_integration.md).
- Missingness stress: **blocked** pending the serving missing-value policy.
- Calibration, threshold-dependent fairness, threshold selection, champion selection, final-test evaluation and serving approval: **not run**.

A passing input-integrity review is not a model approval, fairness certification or release-readiness conclusion.

## Exact-head duplicate-group bootstrap — completed

On validation implementation head `6614c55ecd982255e151eaafdb6d366f6b7919a1`, Group-aware validation uncertainty workflow **46157816114** completed successfully and uploaded artifact **15268790752**, archive SHA256 `9d125ee080dbea7d25744db164879388674e76464ac03d5d8f46f055086e2c45`.

The run bound its inputs to the corrected training artifact 15260620104 and current data artifact 15264840781. It performed 1,000 cluster-bootstrap resamples (seed 42) over 5,977 validation duplicate groups and 6,000 validation rows. The groups comprise 5,954 singletons, 23 repeated pairs (46 rows) and 6 groups with conflicting target labels. Resample sizes ranged from 5,984 to 6,016 rows (mean 5,999.914).

Across the 12 candidate/metric intervals (ROC-AUC, PR-AUC, KS and Brier for each of three candidates), group-to-row interval-width ratios ranged from **0.913 to 1.052**. Group-bootstrap intervals were therefore not uniformly wider than row-bootstrap intervals. This is a sensitivity comparison for the persisted duplicate-group structure, not a proof that all dependence has been addressed.

The bootstrap runner did not deserialize model artifacts, read training features/labels or sensitive attributes, repeat the raw validation review, or access test labels/features/predictions/metrics. Calibration and threshold analysis were not performed.

## Exact-head workflow verification — 28 November 2026

The following Actions runs completed successfully for the validation implementation head `6614c55ecd982255e151eaafdb6d366f6b7919a1`. Later commits changed only report documentation.

| Workflow | Run | Result | Evidence |
|---|---:|---|---|
| [CreditGuard CI](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46157816049) | 46157816049 | **Success** | Ruff clean; full repository suite **200 passed, 3 warnings**; UCI acquisition, EDA generation, sidecar export, notebook execution and uploads succeeded |
| [Independent validation checks](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46157816063) | 46157816063 | **Success** | Targeted Ruff clean; **96 passed, 3 warnings**; reproducible synthetic validation example passed |
| [Independent train-validation sidecar assessment](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46157816079) | 46157816079 | **Success** | Corrected training/data artifact checks; clean-process load; frozen prediction parity; sidecar validation; subgroup, sensitivity and explainability diagnostics; singleton/repeated-pair challenge |
| [Group-aware validation uncertainty](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46157816114) | 46157816114 | **Success** | 1,000 duplicate-group bootstrap resamples; current controlled input artifacts |

The independent sidecar assessment produced artifact **15268636088** (archive SHA256 `4b9cba8c7d090f033ff258ee4ad5d72c82c623e291f9b8ee50ba7b4a393ba1b6`). The clean-environment verifier loaded all three fitted estimators in fresh isolated processes while blocking imports from `src/development`. It reproduced all 6,000 frozen validation probabilities per model with maximum absolute difference **0.0**; model artifact and manifest hashes matched provenance. The verified runtime was Python 3.11 with NumPy 2.4.6, pandas 3.1.1, scikit-learn 1.9.1, SciPy 1.17.1, XGBoost 3.2.0 and joblib 1.6.0. This is training-runtime portability evidence, not proof of compatibility with the separately pinned serving runtime.

### Current validation-only diagnostic results

The sidecar assessment used frozen predictions and fitted candidate artifacts only. It did not fit the independent Logistic Regression challenger or retrain any candidate. The challenger status is explicitly `not_run` in the output JSON. The three frozen candidates were rescored on the validation feature matrix only to verify probability parity; validation labels were used for metrics, not fitting.

Subgroup diagnostics generated 27 candidate/group rows (three candidates across SEX 1/2, MARRIAGE 1/2/3 and four AGE bands), each with 1,000 bootstrap attempts and 95% intervals. MARRIAGE category 3 has only **91** observations and is flagged as small-sample. No threshold-dependent selection-rate, TPR/FPR, demographic-parity or equalized-odds measures were calculated because no decision threshold was approved. These are descriptive subgroup performance measures, not a fairness pass or certification.

Grouped permutation importance (five repeats) consistently identifies repayment-status features as the largest validation discrimination-sensitivity group: AUC drops were **0.1674** (Logistic Regression), **0.1666** (Random Forest) and **0.1692** (XGBoost). Payment-amount group drops were 0.0177, 0.0472 and 0.0492 respectively. These are not causal effects. Partial-dependence tables were generated for LIMIT_BAL, AGE and PAY_1; ordinal repayment-code probes flagged 7/52, 17/52 and 11/52 adjacent-code comparisons for LR, RF and XGBoost. The probes treat codes as ordinal inputs, not literal month counts.

Bounded multiplicative noise was applied to monetary inputs only (LIMIT_BAL, bill amounts and payment amounts), at ±5% and ±10% over five seeded repeats. Mean validation AUC changes were:

| Candidate | ±5% mean AUC change | ±10% mean AUC change |
|---|---:|---:|
| Logistic Regression | -0.000009 | +0.000024 |
| Random Forest | -0.000070 | +0.000108 |
| XGBoost | -0.000726 | -0.000508 |

This is a narrow local perturbation check, not evidence of robustness to population, policy or missing-data shifts. Missingness stress remains blocked pending the Serving owner's missing-value policy.

### Singleton versus repeated-pair challenge

The validation partition contains **5,977 duplicate-feature groups**: 5,954 singleton groups (5,954 rows) and 23 repeated pairs (46 rows). Six of the repeated pairs have conflicting target labels; five are all-default and 12 are all-non-default. All three candidates assign identical raw probabilities to both rows in every repeated pair (maximum within-pair probability range 0.0), as expected for identical feature vectors.

| Candidate | Group type | Rows | Default rate | ROC-AUC | Log loss | Brier |
|---|---|---:|---:|---:|---:|---:|
| Logistic Regression | Singleton | 5,954 | 22.02% | 0.7183 | 0.4655 | 0.1448 |
| Logistic Regression | Repeated pair | 46 | 34.78% | 0.4292 | 0.8095 | 0.2654 |
| Random Forest | Singleton | 5,954 | 22.02% | 0.7838 | 0.4267 | 0.1338 |
| Random Forest | Repeated pair | 46 | 34.78% | 0.6083 | 0.6240 | 0.2182 |
| XGBoost | Singleton | 5,954 | 22.02% | 0.7888 | 0.4233 | 0.1326 |
| XGBoost | Repeated pair | 46 | 34.78% | 0.5396 | 0.6325 | 0.2216 |

The repeated-pair subgroup contains only 23 groups; its metrics are highly uncertain and descriptive, not a cause finding or model-selection result. This challenge used only validation predictions, labels and duplicate-group membership, not sensitive attributes or test-partition content.

The group-bootstrap run uploaded artifact **15268790752** (archive SHA256 `9d125ee080dbea7d25744db164879388674e76464ac03d5d8f46f055086e2c45`). Across 12 candidate/metric intervals, group-to-row confidence-interval width ratios ranged from **0.913 to 1.052**; intervals were not uniformly wider. This is a sensitivity comparison for the known duplicate-group structure, not a correction for every possible dependence mechanism.

## Remaining release blockers

- The model-development PR #5 still needs its own current-head CI and review; controlled-artifact portability does not merge or approve that PR.
- Serving-runtime dependency compatibility remains for the Serving owner to prove against the exact deployment pins.
- Missingness stress cannot be run until the serving missing-value policy is defined.
- Calibration, threshold-dependent fairness, threshold selection, champion selection, final-test evaluation and serving approval remain **not run**. The final-test gate remains closed.
- PR #11 remains open and unmerged. No merge, retraining, model tuning or test evaluation was performed by this workstream.

Companion machine-readable evidence summary: [current_artifact_validation_refresh.json](current_artifact_validation_refresh.json).


## Latest corrected-artifact assessment — 28 November 2026

The previous exact-head workflow references above are historical. The validation implementation has since been reconciled with the model-aware release foundation. On branch head `fb4028519975c08b58d9aca0e511192e944859d4`, the current workflow results are:

| Check | Workflow | Result |
|---|---:|---|
| Repository CI | [46158767260](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46158767260) | Success — Ruff, applicable full suite, acquisition, EDA, sidecar/DQ export and notebook execution |
| Synthetic independent validation | [46158767234](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46158767234) | Success |
| Corrected real-data sidecar assessment | [46158767253](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46158767253) | Success; uploaded artifact 15268542637, SHA256 `e7bd0651aa87f7e563dcac98d7f3da6beed127d6491e2d8771c9a7f55014715c` |
| Group-aware uncertainty | [46158767352](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46158767352) | Success; uploaded artifact 15268867040, SHA256 `7d5d909a49d8f50cd2038d1ae725ee704ad6b082f3f96673ed67561067f02f0e` |

The current assessment downloaded and verified controlled training artifact **15260620104** (run 46134589735; SHA256 `8c55a6120edb20ba06135f20638a72c38d00097556d7d33601daa3e2d4074449`) and current train/validation sidecar artifact **15264840781** (run 46147611839; SHA256 `16d5becb2cd61f3465dab719b6f45b59d2d775a78df8a990660045aa615b33ca`). All three candidate models loaded in clean processes and reproduced their 6,000 frozen validation predictions. Eight sidecar hashes, row counts, unique keys and membership hashes passed. The workflow generated subgroup probability and grouped permutation diagnostics.

Safety disposition from the current run: calibration not performed; champion not selected; no test rows written; no test labels, feature values, predictions or performance metrics read. The test partition appears only in split-membership metadata. No refitting, tuning or independent-challenger fit was performed. Missingness stress remains blocked by the unresolved serving missing-value policy. These results do not certify fairness, authorize a champion, approve serving or constitute final-test evaluation.


## Current PR-head closeout — 29 November 2026

### Exact repository and workflow state

- PR [#11](https://github.com/sharanyasharma8/CreditGuard/pull/11) is **open, unmerged, non-draft and mergeable**. Base: `release/creditguard-integrated` at `2f4046ae4a5311d0ffed22b84870469a9c8db11b`. Tested PR head: `fec48fe6149de2f5f2bd3437bcc345802b4562f4`.
- All four Actions runs below are associated with this exact head and completed successfully. The latest sidecar and group-bootstrap output artifacts are confirmed by GitHub metadata as produced from this branch and SHA, and were unexpired when checked.

| Workflow | Run | Result on exact PR head | Output evidence |
|---|---:|---|---|
| [CreditGuard CI](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46159379563) | 46159379563 | **Success** — Ruff clean; **334 passed, 3 warnings**; acquisition, EDA, split/sidecar and DQ-01 export, notebook execution and evidence uploads passed | Full repository verification |
| [Independent validation checks](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46159379555) | 46159379555 | **Success** — independent-validation Ruff checks clean; **96 passed, 3 warnings**; synthetic example passed | Synthetic validation and fail-closed gate suite |
| [Independent train-validation sidecar assessment](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46159379571) | 46159379571 | **Success** — selected upstream artifacts, clean-process portability, sidecar integrity, validation diagnostics and singleton/repeated-pair challenge passed | Artifact **15268697904**, SHA256 `0cdec0483544312571fbd8a1db08f90cfcf1b4e692ad1d038e0fa037e6af2016` |
| [Group-aware validation uncertainty](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46159379686) | 46159379686 | **Success** — frozen duplicate-group bootstrap passed | Artifact **15268583012**, SHA256 `1939bea8608d9ba5c251e7db02e26995fe64b7392a29f2b96215dc444ba3901b` |

The sidecar and group-bootstrap artifact metadata both bind their `head_sha` to `fec48fe6149de2f5f2bd3437bcc345802b4562f4`; both artifacts were unexpired at verification. Each workflow's job and all listed steps completed successfully. The PR has no submitted reviews or inline review threads at this check; merge and integration authorization remains with the project owner.

### Controlled input provenance and boundary

The exact-head sidecar workflow explicitly verifies and downloads only the controlled training artifact **run 46134589735 / artifact 15260620104**, archive SHA256 `8c55a6120edb20ba06135f20638a72c38d00097556d7d33601daa3e2d4074449`, and the current Data Engineering sidecar artifact **run 46147611839 / artifact 15264840781**, archive SHA256 `16d5becb2cd61f3465dab719b6f45b59d2d775a78df8a990660045aa615b33ca`. The paired clean verifier is **run 46135028121 / artifact 15260038480**, archive SHA256 `0a85e55c22e656149c997f83fb572b0d88a5d3ec374316d1b7704cebe9c5d52e`. The duplicate training run **46135031900 / artifact 15260665457 is excluded and is not an input**.

The current Data Engineering archive supplies eight row-keyed train/validation sidecars: features, labels, sensitive attributes and duplicate-group IDs for each split. The workflow verifies the source and membership hashes, exact canonical 21-feature order, row counts, unique/aligned row keys, label and duplicate-group joins, and split isolation. It consumes no test feature, label, sensitive-attribute or prediction sidecar. The controlled training provenance records `test_data_accessed: false`; the current data manifest records `test_data_exported: false`. Split-membership metadata is used only for provenance/isolation checks; no final-test outcomes or performance metrics were opened or evaluated.

### Consolidated evidence — interpretation and provenance

The evidence package is **PASS WITH LIMITATIONS**. The exact-head workflows above verify the current code and assessment path. Some persisted metric tables below are deliberately retained historical calculations: their original source run/artifact is preserved, and the current package establishes that the frozen validation-prediction, canonical-label, split-manifest and membership hashes match; it does **not** claim those old calculations were rerun.

| Evidence area | Preserved result | Interpretation / boundary |
|---|---|---|
| Historical raw validation performance | 6,000 validation rows; 1,327 defaults (22.12%). ROC-AUC: LR **0.7162**, RF **0.7836**, XGBoost **0.7884**. PR-AUC: **0.4976 / 0.5504 / 0.5567**. Brier: **0.1457 / 0.1345 / 0.1332**. | Original calculations remain from historical review run **46069817208 / artifact 15234114129**. Current frozen prediction SHA `793af16d422e81891cfd3ac7ec9c85a12f26bb9a2b6cfd36f170fb7857a0c1d8`, validation-label SHA `94ee8fb84cf206e60328a52b206863ad4146d4736b4ea05adeff0ef2a5dd5552`, split-manifest and split-index hashes match; no raw performance recalculation is claimed. |
| Calibration | Candidate scores are raw/uncalibrated. Brier scores above are retained as historical proper-scoring-rule results. | Calibration fitting, calibration slope/intercept, reliability assessment, threshold-dependent metrics and threshold selection were **not run**. Brier score alone is not calibration approval. |
| Subgroup / fairness diagnostics | Validation-only descriptive summaries for SEX, MARRIAGE and AGE bands; 9 group rows per candidate with 1,000 within-group record-bootstrap attempts. MARRIAGE=3 has **n=91** and is flagged small-sample. | No threshold-dependent selection-rate, TPR/FPR, demographic-parity or equalized-odds analysis. Record-bootstrap intervals do not preserve duplicate clusters. These results are not fairness certification. |
| Explainability / feature challenge | Five-repeat grouped permutation: repayment-status AUC drop **0.1674 / 0.1666 / 0.1692** (LR/RF/XGBoost); payment-amount drop **0.0177 / 0.0472 / 0.0492**. Partial-dependence tables for LIMIT_BAL, AGE and PAY_1. Ordinal repayment probes flag **7/52, 17/52, 11/52** adjacent comparisons. | Validation discrimination-sensitivity evidence, not causal feature effects. Ordinal codes are not interpreted as literal month counts; correlated-feature partial dependence can create implausible combinations. |
| Sensitivity | Five seeded repeats of bounded monetary-input noise: mean AUC changes at ±5% / ±10% were LR **−0.000009 / +0.000024**, RF **−0.000070 / +0.000108**, XGBoost **−0.000726 / −0.000508**. | Narrow local measurement perturbation only; not a population, policy or missing-data robustness claim. Missingness stress remains blocked by the serving missing-value policy. |
| Effective challenge / duplicate-group structure | 6,000 validation rows comprise **5,954 singleton groups** and **23 repeated-pair groups** (46 rows); six pairs have conflicting labels. All three models give identical raw probabilities within each identical-feature pair. | Repeated-pair performance differences are descriptive and highly uncertain because only 23 pairs exist. The independent Logistic Regression challenger fit is **not run** in the current no-refit refresh; the older fixed-C group-CV challenger remains historical and is not presented as fresh evidence. |
| Group-aware uncertainty | 1,000 duplicate-group bootstrap resamples (seed 42); group-to-row interval-width ratios **0.913–1.052**. | Group intervals are not uniformly wider. This addresses the persisted duplicate-feature groups only, not every dependence or sampling-design concern. |
| Random Forest generalisation signal | Existing training-manifest CV gap: mean train-minus-held-out ROC-AUC **0.1422**; mean held-out-minus-train log-loss **0.0996**; all five fold AUC gaps positive. | Material diagnostic signal, not automatic rejection or diagnosis of cause. DQ-01 is a plausible representativeness consideration, not a demonstrated cause; no hyperparameters were changed. |

### Historical dataset and DQ-01 limitations remain open

The source is the **historical UCI Default of Credit Card Clients** dataset. It has no suitable observation timestamp, so an out-of-time split and temporal generalisation claim are unavailable. The data handoff records 30,000 prepared rows and a 60/20/20 split; this is not current-population or production-representativeness evidence.

DQ-01 remains an accepted **Medium** representativeness limitation, not leakage: all 13 repeated processed-feature groups of size three and all four groups of size four (55 rows) are allocated to training, while validation and test contain only size-two repeated groups. The deterministic largest-first greedy allocator preserves whole groups and row/class balance but has no group-size-profile objective. Practical metric impact has not been established. The 6,000-row validation subset itself has 23 repeated pairs, not the larger groups. Do not attribute the RF generalisation gap to DQ-01 without further evidence.

### Owner-controlled limitations and findings

- Missingness stress: **blocked** until Serving defines and tests its missing-value policy; no imputation behavior is assumed.
- Calibration, threshold-dependent fairness metrics and threshold selection: **not run**; require the Calibration owner's frozen calibrator/threshold contract and authorized decision policy.
- Champion selection and serving approval: **not performed**; independently owned approvals are not granted by validation evidence.
- Final-test evaluation: **not performed**; the fail-closed gate remains closed pending registered non-null criteria, a frozen champion/calibrator handoff and supervisor-signed authorization.
- No fairness certification, model approval or production-readiness finding is made.

Historical reports retain their original run IDs, artifact IDs, hashes and interpretation. This closeout adds exact-head verification and corrects current provenance metadata; it does not relabel historical results as newly calculated.
