# Conceptual-challenge capability — release integration and evidence reconciliation

**Current integration branch:** `integration/conceptual-challenge-current-release`  
**Integration base:** `release/creditguard-integrated` at `7a28055f30b782abbd3c6cbfbfae30939d5c378a`  
**Original analytical implementation:** PR [#45](https://github.com/sharanyasharma8/CreditGuard/pull/45), code-bearing commit `f590c534766c6c7b6678508a6e63b6b8016371fa`  
**Original execution:** independent sidecar assessment workflow run [46259557442](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46259557442)  
**Original conceptual artifact:** [15308929343](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46259557442/artifacts/15308929343)  
**Disposition:** completed with limitations; **NOT APPROVED FOR REAL LENDING USE**

**MR-11 boundary qualification:** this conceptual challenge used train/validation sidecars only and no row-level final-test records or performance metrics. Aggregate final-test outcome-summary metadata and test row identifiers were identified in upstream exports and redacted from the distributable governance evidence; strict untouched-test attestation remains withheld pending independent inspection of newly generated real-data exports.

## 1. Why the challenger statements appeared to conflict

The main validation report and `current_artifact_validation_refresh.md` describe the core no-refit validation refresh. That specific run correctly states that it did not fit an independent challenger. The later conceptual-challenge work in PR #45 was a separate, task-scoped effective-challenge execution whose declared scope explicitly included an independently preprocessed statsmodels Logistic Regression comparator. The PR #45 workflow actually executed that comparator and emitted fitted coefficients, VIF values, validation predictions and summary metrics. Therefore:

- “Not run” remains accurate for the core no-refit refresh and must not be retroactively rewritten as a fit performed by that refresh.
- The separate PR #45 conceptual-challenge run did fit a challenger under its separately declared task scope and training-only protocol.
- This task-level authorization does not constitute supervisor sign-off, institutional model-risk approval or permission to alter frozen development candidates.

## 2. Exact execution and artifact provenance

The release-based reproduction ran on PR #49 head `78a94878ffa83e42ccc80e4ee4ee9855c53c6572`: CreditGuard CI `46268952128` (529 passed, 3 skipped), independent validation checks `46268952155` (120 passed), group-aware uncertainty `46268952137`, and sidecar assessment `46268952149`. The challenger evidence bundle was artifact `15314025403`, ZIP SHA-256 `5fe866d97e9685b9bfa9e036a4c8c3e4e3996dec143fb813d7ca91ab1542e673`. The recorded manifest and 61 files were hash-verified by the workflow. These runs predate integration into the current release commit; exact-head verification is required after this replacement PR is opened.

| Evidence item | Exact identity |
|---|---|
| Workflow | Independent train-validation sidecar assessment |
| Workflow run | `46259557442` |
| Workflow result | Completed successfully; conceptual-challenge and upload steps succeeded |
| Run head / runner revision | `f590c534766c6c7b6678508a6e63b6b8016371fa` |
| Runner file Git blob | `c82706e572f0db37ddbd2b9215f124d16891e4b4` |
| Conceptual evidence artifact | `15308929343` |
| Conceptual artifact ZIP SHA-256 | `e35cd76d0bc79d3c61c3acb3c4fb724ec11516a9ff738c0fe3f0068f6f477537` |
| Evidence manifest SHA-256 | `2d48fec32e58b64ca502d590570ec78a64dff0e0185b755f29049d0287710102` |
| Summary SHA-256 | `7b364ee54abc781e0edf6a0722cf5e858f29fdb1f6eb3fc3ce943d17cb0b7b53` |
| Provenance SHA-256 | `5676203f9e65285a76696b6ca8986a36a4e230d9cdeef85c34db84ebe8fe4823` |
| Challenger comparison CSV SHA-256 | `a81add593eb02f5e7e9a6d7620fe22deacfa2cc1adb7f3abc847f08e453b9add` |
| VIF CSV SHA-256 | `543d0247b33fa49aa2fd4a2e6c6b65ff512418a32c3a2be8ad1e180d8f15ac75` |
| Coefficients CSV SHA-256 | `df1a570b2ce189816c498ceb14b0f7d8ba38bc2f954aab99869912d4a00667fc` |
| Ablation summary CSV SHA-256 | `22b1cfe8bec040292475e3b1ed8f277e828c6e627f501d5b738d28cf8ef6b7fb` |
| Repayment summary CSV SHA-256 | `66d197aa076305a44e4ecea754e070cf9d70f7dd4d402243276128c9b3121acb` |
| Findings CSV SHA-256 | `ce3b3d9f0691537d563eb6547af5992b47db494baee05aad5c1b02ae4afe8f00` |

The archive contains 61 manifest-listed payload files. Their file sizes and SHA-256 hashes were independently recomputed; there were zero mismatches. The artifact was generated at the workflow run whose head SHA equals the source revision in both `summary.json` and `provenance.json`.

### Input artifacts

| Input | Run / artifact | Archive SHA-256 |
|---|---|---|
| Frozen model training | run `46134589735`, artifact `15260620104` | `8c55a6120edb20ba06135f20638a72c38d00097556d7d33601daa3e2d4074449` |
| Train/validation sidecars | run `46147611839`, artifact `15264840781` | `16d5becb2cd61f3465dab719b6f45b59d2d775a78df8a990660045aa615b33ca` |
| Canonical parsed source dataframe | — | `e0950b3b66ead082139f09b01deddf92900bcd0486562bfe01f06cf9a88162f2` |
| Raw workbook | — | `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933` |

The sidecar manifest contains exactly eight train/validation sidecars: 18,000 rows each for train features, labels, sensitive attributes and duplicate groups; 6,000 rows each for validation equivalents. The 21 ordered model features are row-key aligned. `SEX` and `MARRIAGE` are separately supplied and excluded from the predictive feature matrix.

## 3. Independent statsmodels Logistic Regression challenger — verified as fitted

The exact runner imports `fit_statsmodels_logistic_challenger` and invokes it with `X_train, y_train, X_val, y_val`. The challenger function derives EDUCATION categories, dummy columns, numeric means and standard deviations from training rows only, then fits an unpenalized statsmodels Logit using the transformed training design.

| Protocol item | Verified value |
|---|---|
| Fitting observations | 18,000 training rows |
| Fitting labels | 18,000 training labels |
| Preprocessing fit | Training rows only |
| Evaluation observations | 6,000 validation rows |
| Evaluation labels | 6,000 validation labels, scoring only |
| `validation_used_for_fit` | `false` |
| Fit convergence | `true` |
| Iterations | 7 |
| Education categories learned on train | 1, 2, 3, 4 |
| Unseen education codes in validation | 0 |
| Hyperparameter search | Not performed |
| Cross-validation for this statsmodels comparator | Not performed |
| Test data used | `false` |
| Development code imported | `false` |
| Champion selected | `false` |

Validation-only results: ROC-AUC **0.7160806577**, log loss **0.4683428167**, Brier **0.1456929501**. Compared with the frozen development Logistic Regression model, mean absolute validation probability difference was **0.0012317381**, maximum **0.0739387494**. This is a separate unpenalized statsmodels comparator; it is not the earlier regularized C=1.0 Logistic Regression baseline with five-fold group-aware CV described elsewhere in the historical addendum.

**Authorization assessment:** the fit was within the separate, declared PR #45 effective-challenge task scope, which explicitly specified this independent challenger. It was not performed by the core no-refit refresh, and it is not evidence of supervisor or institutional sign-off. The challenger is a diagnostic comparator only. It did not modify the three serialized candidate pipelines, select a champion, fit a calibrator, set an operating threshold or open final-test outcomes.

## 4. Key analytical observations and proper interpretation

### Repayment-status group ablation

Removing `PAY_1` through `PAY_6`, refitting the ablated diagnostic estimator on training rows and scoring on the unchanged validation split produced:

| Frozen candidate baseline | Full-feature validation AUC | Ablated validation AUC | AUC drop |
|---|---:|---:|---:|
| Logistic Regression | 0.7161714 | 0.6536295 | **0.0625419** |
| Random Forest | 0.7835756 | 0.7402413 | **0.0433343** |
| XGBoost | 0.7884165 | 0.7363118 | **0.0521048** |

These results show that repayment-status variables are predictively informative for these candidate estimators under this dataset/split and this refit protocol. They do not establish causal contribution, information leakage, business appropriateness or stability in another population. Feature ablation refits diagnostic estimator copies on training rows; it does not overwrite the frozen candidate artifacts.

### Repayment-direction probes

Adjacent documented positive repayment-delay codes were varied one feature at a time over a stratified 1,200-row validation subset. The aggregate challenge results were:

| Candidate | Violations | Comparisons | Minimum mean-risk change |
|---|---:|---:|---:|
| Logistic Regression | 3 | 21 | -0.0007553 |
| Random Forest | 10 | 21 | -0.0017029 |
| XGBoost | 9 | 21 | -0.0366279 |

The probes exclude `-2` and `0` because source semantics are not documented for the assumed ordinal ordering. A violation means that a model's mean predicted risk decreased in at least one adjacent positive-code comparison. It is a fitted-model response diagnostic, not proof of causation, customer-level harm or a policy mandate to impose monotonic constraints.

### Independent Logistic challenger multicollinearity

The training-design VIF table contains six terms above 10, all six monthly bill amount variables. The largest is `BILL_AMT2` at **26.4318559**. This flags substantial linear dependence among monthly bill-amount predictors. It makes individual coefficients less stable to interpret; it does not prove omitted-variable bias, unfairness or a causal relationship.

### Random Forest generalisation gap

The frozen training provenance records Random Forest mean training-fold ROC-AUC **0.9267407** versus held-out CV ROC-AUC **0.7845229**, a train-minus-held-out gap of **0.1422178**. This is inherited from the model-training run's five-fold provenance, not recalculated from test data. It is a generalisation-risk signal. It does not identify the mechanism or demonstrate that a specific feature or hyperparameter caused the gap.

### Findings

The evidence register records seven high-level findings themes: intended use (CS-01), prediction-time availability (CS-02), undocumented codes and raw-to-sidecar mapping (CS-03), repayment-direction response (CS-04, separately recorded per candidate), independent-Logit multicollinearity (CS-05), source-training provenance integration (CS-06) and Random Forest generalisation gap (CS-07). The register has separate model-specific CS-04 rows; thus there are nine row IDs but seven finding themes. All remain open; no remediation or risk acceptance is implied.

## 5. Remaining interpretation limits and use restrictions

- Permutation, PDP/ICE, repayment-direction and numeric perturbation use a stratified 1,200-row validation subset; SHAP uses 100 validation rows per model.
- PDP/ICE can create off-manifold combinations when correlated features are varied independently.
- SHAP and permutation attributions can be redistributed across correlated/proxy-like predictors; the association screen is univariate, descriptive and not a fairness assessment.
- Hypothetical prior-shift and X-only covariate-weighting scenarios are assumptions, not outcomes from a new population.
- Serving-schema missingness checks test rejection only; no imputation or predictions are made.
- No row-level final-test features, labels, predictions or final-test performance metrics were used. The conceptual runner did not open the validation-prediction Parquet. The separate MR-11 issue concerns aggregate test metadata in upstream shareable exports; strict attestation remains withheld until newly generated real-data outputs are independently inspected.
- No calibrator or threshold was fitted/selected. No champion, fairness certification, institutional independent-validation claim, real serving approval or deployment recommendation is made.

**Model-use disposition remains NOT APPROVED FOR REAL LENDING USE.**
