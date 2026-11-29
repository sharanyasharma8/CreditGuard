# Independent Validation Methodology

## 1. Purpose and independence

This methodology defines the independent assessment calculations and controls for CreditGuard. Validation accepts data frames, row-aligned targets, sensitive attributes, frozen predictions and serialized artifacts through documented interfaces. It does not import `src/development/`, invoke model-training functions or use development-side preprocessing code.

Calculations are implemented independently in `src/validation/`. Validation code must not treat a developer-produced metric or output as proof of its own correctness. Where a training manifest or validation-prediction file is consumed, validation verifies its structure, row membership, hashes and content before using it as evidence.

The data is the historical UCI Default of Credit Card Clients dataset. Any simulation or synthetic example in the validation package is labelled as such. Simulated monitoring results do not establish production stability, real customer performance, regulatory compliance or model suitability.

## 2. Input and data-integrity controls

Before calculating metrics, validation checks:

- Required predictive inputs and their numeric types, missing values and finite values.
- Binary target labels, both classes present and valid probability values in [0, 1].
- Exclusion of `ID`, `SEX` and `MARRIAGE` from predictive features; sensitive attributes are carried separately for subgroup testing.
- Identical ordered row indices across predictive features, labels and sensitive attributes.
- Unique row membership within train, validation and test, and no overlap between splits.
- Persisted split manifest and split-index CSV row counts, membership SHA256 values and duplicate-group IDs.
- Duplicate feature-group IDs remain within one split; no group crosses train, validation or test.
- Model artifact and manifest SHA256 checks, including an optional pinned manifest hash.

The validator does not recreate the data-preparation transformations. It verifies persisted evidence produced by the data owner. The frozen Data Engineering artifact currently persists `validation_labels.csv`, `split_manifest.json` and `split_indices.csv` (including validation `row_key` and `duplicate_group_id`), but does not persist train/validation feature matrices, row-level training labels or separately aligned SEX/MARRIAGE attributes. Group-bootstrap uncertainty can therefore be calculated, but subgroup analysis, an independently fitted Logistic Regression challenger and feature-based explainability remain blocked.

## 3. Performance and uncertainty

Let (y_i\in\{0,1\}) be the observed outcome and (p_i\in[0,1]) the predicted default probability.

| Measure | Independent definition |
|---|---|
| ROC-AUC | Rank-based area under the ROC curve, using average ranks for tied probabilities |
| Gini | (2\,\text{ROC-AUC}-1) |
| KS | Maximum absolute difference between cumulative positive and negative score distributions, evaluated at unique score thresholds |
| PR-AUC | Stepwise average precision, grouping tied probability thresholds |
| Precision | (TP/(TP+FP)), defined as 0 when the denominator is 0 |
| Recall / TPR | (TP/(TP+FN)), defined as 0 when the denominator is 0 |
| F1 | Harmonic mean of precision and recall, defined as 0 when both are 0 |
| Accuracy | ((TP+TN)/N) |
| Confusion matrix | (TN, FP, FN, TP) at the supplied operating threshold |
| Brier score | (N^{-1}\sum_i(p_i-y_i)^2) |

The operating threshold is an input to classification metrics. It must be frozen from the approved calibration/decision process for formal model assessment; validation must not tune it using the final test set.

### Gains, lift and capture

Rows are sorted by descending predicted default probability and divided into approximately equal-sized score deciles. For each decile:

- observed default rate = defaults / observations;
- lift = decile default rate / overall default rate;
- cumulative capture = cumulative defaults captured / all defaults;
- cumulative population share = cumulative observations / all observations.

Ties are kept together in ranking order where practical; equal-sized array chunks may split tied values across adjacent deciles, so decile summaries are descriptive rank segments rather than hard score cut-offs.

### Bootstrap confidence intervals

The specified implementation uses an ordinary row bootstrap with replacement and percentile intervals. The default workflow uses **1,000 valid resamples**, confidence level 95% and configured random seed 42. The reported interval is the empirical 2.5th and 97.5th percentiles of the valid bootstrap metric values.

ROC-AUC and KS are undefined when a resample contains only one target class. Such a draw is discarded and replaced using the same seeded generator. The output records valid resample count and total attempts. A safety limit prevents an endless loop; if the requested number of valid resamples cannot be obtained, the function raises rather than returning an interval with fewer draws. This row bootstrap treats records as independent sampling units and can separate rows belonging to the same duplicate feature group. It must not be described as group-adjusted.

The existing synthetic regression test uses 50 resamples for speed and checks seed reproducibility, exact percentile bounds against an independent calculation, and replacement of single-class draws. The function default remains 1,000 for the eventual full validation workflow.

**Design review.** The row bootstrap remains a simple record-level uncertainty estimate. A second, separate cluster bootstrap is now implemented in `validation.performance.bootstrap_group_confidence_intervals`. It draws the same number of `duplicate_group_id` clusters as the validation set, with replacement, and keeps every row in each selected cluster. A sampled cluster can appear more than once. Because clusters have different sizes, the number of sampled rows varies. One-class resamples are discarded and replaced, with the same bounded-attempt safeguard as the row bootstrap. The returned table identifies `sampling_unit=duplicate_group_id`, cluster count and resample row-count range. This is a sensitivity estimate for dependence represented by the persisted duplicate-feature groups; it is not a universal correction for every dependence or sampling-design issue.

### Duplicate-group sensitivity bootstrap

The frozen real-data run contains 6,000 validation rows and 5,977 distinct duplicate groups: 23 two-row groups (46 rows) and 5,954 singleton groups. A 1,000-resample, seed-42 cluster bootstrap was compared with the already-completed 1,000-resample row bootstrap. Point estimates are identical, as both use the same frozen observations. Group-to-row interval-width ratios ranged from 0.913 to 1.052, so grouped intervals were not uniformly wider. The small number of repeated validation rows helps explain why the intervals are similar; it does not prove that all observations are independent.

The row bootstrap and group bootstrap answer slightly different resampling questions. Row bootstrap allows members of a duplicate group to be sampled separately. Group bootstrap keeps those members together and samples groups as the units. The two interval sets must be reported side by side rather than replacing one with the other. The source outputs are `reports/tables/real_data_validation_group_bootstrap.csv` and `reports/tables/real_data_validation_group_vs_row_bootstrap.csv`.

## 4. Calibration diagnostics

Calibration is assessed using frozen raw and calibrated probability vectors with the same aligned labels. Validation does not fit or alter the project calibrator.

- Reliability table: quantile bins of predicted probabilities; report observation count, mean prediction, observed event rate and absolute gap.
- Expected calibration error (ECE): observation-weighted mean absolute gap across bins.
- Brier score: mean squared probability error.
- Log loss: binary cross-entropy.
- Calibration intercept and slope: logistic regression of observed outcomes against the logit of predicted probabilities. A well-calibrated score ideally has intercept 0 and slope 1.

Probabilities at exactly 0 or 1 are clipped only for the logit/log-loss calculations to avoid infinities; the original accepted probability vector is still validated to be finite and within [0, 1]. Constant-score inputs are represented by one reliability bin. Calibration conclusions require a suitable validation sample and uncertainty/context; synthetic examples are calculation checks only.

## 5. Explainability and effective challenge

Explainability is used to interrogate model behavior, not to infer causal effects.

- Independent logistic challenge: fit a separate statsmodels logistic regression using explicitly coded design preparation and report coefficients, odds ratios, confidence intervals, p-values and VIF.
- Grouped permutation importance: permute all members of a declared correlated feature group together on supplied validation observations, repeat with a fixed seed and report mean/std AUC reduction.
- Partial dependence: replace one feature over a grid of observed values and average the frozen estimator's predicted probability across supplied observations.
- Repayment-direction probes: vary ordinal repayment-status codes and report risk changes. Source codes are ordinal indicators; they must not be described as literal months unless the source documentation supports that interpretation.
- Group ablation: refit a challenger using training observations after removing a specified feature group, then score on the validation split.
- SHAP: optional tree explainer summaries may be produced for supported estimators and should be labelled as model-attribution explanations.

Effective challenge also compares an independently fit logistic model with a frozen development model, and can replicate a training candidate from an explicit manifest using training and validation inputs only. Replication must never load test data.

### Executable conceptual-challenge workflow

The reproducible real-data challenge is executed by `scripts/run_conceptual_challenge.py` from the pinned training-model archive and the separately pinned train/validation sidecar archive. The runner verifies both archive SHA256 values, the raw workbook checksum, the canonical parsed-dataframe checksum, model artifact checksums, sidecar manifest checksums, feature order, row-key alignment, and train/validation row and duplicate-group disjointness. It supports the nested workflow artifact layout (`models/`, `reports/`, `data/raw/`) and only opens the three model pipelines, their manifests, the training provenance, raw dataset manifest, and the eight explicitly allowlisted train/validation sidecar CSVs. The two known DQ-01 companion files are permitted as adjacent audit artifacts but are not opened as challenge inputs. ZIP integrity is established with the pinned archive digest and central-directory validation; the runner deliberately does not decompress every archive member.

Individual and grouped permutation importance use ten within-run repeats and three repeat seeds. Machine-readable outputs preserve within-seed repeat dispersion and between-seed variation; these are stability diagnostics, not confidence intervals. PDP/ICE replaces one input while holding other observations fixed, which can create off-manifold combinations when predictors are correlated. SHAP uses a linear explainer for Logistic Regression and a tree explainer for supported tree candidates. SHAP is expressed in model output units, including log-odds for the linear explainer. Individual permutation and SHAP values can be redistributed across correlated or proxy-like predictors; grouped importance and the correlation screen should therefore be considered together.

Repayment-direction checks vary documented positive ordinal status codes one feature at a time and exclude undocumented `-2` and `0` codes. They assess fitted-model response consistency, not causal effects or a required policy constraint. Group ablation refits the declared challenger on training data after removing each feature group and reports validation AUC change relative to the frozen full-feature candidate. The separately preprocessed statsmodels Logistic Regression challenger fits only on training rows and is scored on validation rows. Sensitivity analyses include ten-seed refits, explicit hyperparameter perturbations, bounded numeric input perturbations, hypothetical prior shift, X-only covariate reweighting and actual serving-schema missingness rejection. No calibrator, registered threshold or champion decision is changed.

A training-only univariate association screen compares each predictor with the separately held `SEX` and `MARRIAGE` attributes. It is an exploratory proxy-risk screen only: an association does not prove proxy use, discrimination, causality or fairness. It is not a fairness certification or substitute for subgroup outcome analysis.

## 6. Fairness and subgroup analysis

Subgroup analysis uses separately supplied `SEX` and `MARRIAGE` attributes plus `AGE` from the predictive feature sidecar. Report each attribute independently and use the specified age bands:

- `under_30`: age ≤ 29;
- `30_39`: age 30–39;
- `40_49`: age 40–49;
- `50_plus`: age ≥ 50.

The threshold-free probability report includes sample and class counts, observed default rate, mean predicted default probability, ROC-AUC where both classes are present, and Brier score. Groups below the configured minimum count are retained but receive a small-sample warning. No threshold is inferred for these diagnostics.

Selection rate, TPR, FPR, precision, demographic-parity difference and equalized-odds difference require decisions at an operating threshold. Those calculations may only use a threshold already frozen by the calibration/decision owner; independent validation does not search or select it. Bootstrap disparity intervals likewise preserve the observed sensitive-group sizes and require the same supplied threshold. Small subgroup counts are explicitly flagged. Differences are descriptive statistical evidence, not automatic legal or ethical pass/fail determinations, and require contextual review. Any policy thresholds must be registered separately before assessment.

## 7. Sensitivity and robustness

The available experiments use training and validation data only:

- Seed stability: refit using the required 10 seeds on training rows and compare validation ROC-AUC.
- Numeric input noise: apply reproducible multiplicative perturbations to numeric features and report the AUC change.
- Missingness stress: blocked unless the serving-owned missing-value rule is supplied. Validation does not invent an imputation policy. The supplied rule must preserve input row indices and columns and return complete data.
- Prior-probability shift: adjust probability odds to declared hypothetical base rates and report resulting classification/probability measures. These are sensitivity calculations under an assumed prior-shift model, not observed new-population results.
- Covariate slices: report performance on predeclared upper-quartile slices such as LIMIT_BAL and AGE when both target classes are present.
- Threshold sweep: calculate trade-offs and average cost using explicit false-negative and false-positive cost weights. The project config currently provides 5.0 and 1.0; these are assumptions that require owner approval for formal decision use.
- Hyperparameter sensitivity: refit configured alternatives on training observations and score on validation observations; the test split is not used.

An observed change in a synthetic perturbation is not evidence about live production behavior.

## 8. Drift and PSI

Population Stability Index is calculated from a reference distribution and a comparison distribution. Bin cut-points are derived from the reference observations only. Small proportions are floored by epsilon before calculating:

[
PSI=\sum_j (q_j-p_j)\ln(q_j/p_j)
]

where (p_j) is the reference share and (q_j) is the comparison share in bin (j).

The existing interpretation labels use conventional exploratory bands: below 0.10 “stable”, 0.10–0.25 “investigate”, above 0.25 “significant shift”. These are not registered model acceptance thresholds, legal standards or proof of model performance. Constant reference distributions with a different comparison distribution are not interpretable with the current quantile-bin method and are reported as such.

When production data is unavailable, use only deterministic simulated distributions and label the results as simulations. A simulated PSI scenario establishes that the calculation behaves as expected; it does not establish actual population or concept drift.

## 9. Findings and severity

Each finding record contains an ID, area, factual description, evidence reference, severity, recommendation, owner and status. The evidence reference should identify a reproducible artifact, test, file/line or source record.

Severity is assigned explicitly by the reviewer; it is never inferred by the findings writer:

- **High:** a confirmed issue that blocks independent verification, safe artifact loading, or a required control; should be resolved before the affected stage proceeds.
- **Medium:** a confirmed material weakness or evidence gap that may undermine reproducibility, representativeness or a control; requires resolution or documented risk acceptance by the owner.
- **Low:** a limitation, integration dependency or improvement with bounded immediate impact; must still be recorded with evidence and an owner.

A severity must be justified in the factual description/evidence and approved by the validation owner. A simulation, warning or unverified assumption must not be written as an observed real-world defect. Status values are Open, Remediated or Accepted; accepted risks require documented owner approval and rationale.

## 10. Final test access gate

The current `config/validation_criteria.yaml` remains draft and contains null acceptance thresholds. Do not change it to registered and do not manufacture thresholds.

Final test evaluation remains blocked until all of the following are evidenced:

1. Validation criteria reviewed, approved and registered by the project supervisor before test inspection.
2. Champion and operating threshold frozen.
3. Frozen model, calibrator and model manifest exist and their SHA256 checksums match.
4. Freeze manifest hashes the registered criteria and records frozen state.
5. A supervisor-issued HMAC-signed authorization JSON record is supplied. It binds the project name, authorization ID, approver label, approval/expiry timestamps, frozen champion name and threshold, registered criteria hash, and exact freeze-manifest hash.
6. The HMAC verification key is provisioned outside the repository in a supervisor-controlled environment variable named `CREDITGUARD_SUPERVISOR_AUTH_KEY`; the key must be at least 32 bytes.
7. The one-time authorization marker does not already exist.

The gate verifies the signed record with HMAC-SHA256 using the externally provisioned key. The signed claims are bound to the exact criteria hash, freeze-manifest hash, champion identifier and threshold; they also include a unique authorization ID and approval/expiry timestamps. A caller-supplied boolean no longer counts as authorization. The current CLI supports a read-only gate eligibility preflight only. It does not consume authorization and does not open test data. The future approved evaluator must consume the authorization immediately before opening the final test input and record the resulting consumption. The final test is to be evaluated once. No current validation metric, audit finding or synthetic example authorizes access.

The authorization key must be provisioned outside this repository by the project supervisor; it must not be checked into Git, written to a config file or included in logs. The local `.consumed` marker is an exclusive-create filesystem record, not a tamper-proof central ledger; an operator with write access could delete or replace it. Before final evaluation, the supervisor must control execution, retain authorization/consumption evidence in a durable append-only or otherwise access-controlled location, and ensure the evaluator is run only once. The current gate is a strong local fail-closed control, but the project supervisor still owns the operational control of the signing key and execution environment.

## 11. Current blockers and evidence required

| Blocker | Evidence required to close |
|---|---|
| Data-preparation sidecars are reproducibly exported as a pinned workflow artifact, but the implementation is not integrated on the release branch | Reviewed/merged split interface, split manifest and split-index CSV; independent row/group/hash verification |
| Model-development PR #5 not integrated | Reviewed/merged candidate artifacts and manifests; resolved XGBoost portability issue |
| Calibration PR #4 not integrated | Frozen calibrator and manifest, source artifact link/hash, validation hash and frozen threshold |
| Persisted validation input contract | Feature/label/sensitive/group export with stable row keys and hashes bound to split manifest |
| Serving missing-value behavior | The current request schema rejects missing required fields and the challenge verifies fail-closed behavior; serving-owner approval and production-policy evidence remain outstanding |
| Full 25-page specification unavailable in repository | Authoritative copy or signed requirements-to-config mapping |
| Acceptance criteria still draft | Supervisor-approved registered criteria; no post-test changes |
| No governance-frozen champion/calibrator/threshold package | Candidate model artifacts and train/validation sidecars have been verified as pinned workflow artifacts; a frozen champion, calibrator, registered criteria and operating threshold remain unavailable, so final-test access remains blocked |

## 12. Reproducible synthetic verification

Synthetic tests are under `tests/validation/`, `tests/unit/test_validation_foundation.py` and `tests/validation_gates/`. The diagnostic fixtures use seeded NumPy generators and fixed expected values. Use:

```bash
PYTHONPATH=src pytest -q tests/validation tests/unit/test_validation_foundation.py tests/validation_gates
ruff check src/validation tests/validation tests/unit/test_validation_foundation.py tests/validation_gates
```

The dedicated independent-validation workflow installs only the packages used by these tests: `numpy pandas scipy scikit-learn statsmodels fairlearn pytest ruff`. To reproduce it locally:

```bash
python -m pip install numpy pandas scipy scikit-learn statsmodels fairlearn pytest ruff
PYTHONPATH=src pytest -q tests/validation tests/unit/test_validation_foundation.py tests/validation_gates
ruff check src/validation tests/validation tests/validation_gates
ruff check tests/unit/test_validation_foundation.py scripts/run_validation.py scripts/run_validation_examples.py
```

The shared scaffold CI intentionally installs only the base test and EDA packages, so the extended diagnostic test modules use `pytest.importorskip` when scikit-learn, statsmodels or Fairlearn are absent. Do not interpret a skipped optional suite as a passed test of that suite. The dedicated workflow installs the required dependencies and must run these modules without skips.

Run the reproducible simulated demonstration from the repository root:

```bash
PYTHONPATH=src python scripts/run_validation_examples.py \
  --seed 42 \
  --observations 1000 \
  --resamples 1000 \
  --output-dir reports/synthetic_validation_examples
```

Every generated CSV and its JSON manifest is labelled `SYNTHETIC_SIMULATION_ONLY`. The run contains no UCI observations, model-development artifacts, production batches or final test records. The script does not create findings, since synthetic demonstrations are not evidence of project defects.

A complete CI run also executes the existing repository EDA pipeline. EDA source-data acquisition and notebook execution do not constitute final model test evaluation. Actual commands and results must be copied from the relevant CI run; do not treat this document as a record of a passing run until that run completes.


## 13. Conceptual-challenge execution evidence (2026-11-29)

The real-data conceptual challenge completed on branch `phase2/conceptual-challenge`, commit `f590c534766c6c7b6678508a6e63b6b8016371fa`, in PR [#45](https://github.com/sharanyasharma8/CreditGuard/pull/45). The three relevant GitHub Actions runs completed successfully:

| Workflow | Run ID | Result |
|---|---:|---|
| CreditGuard CI | 46259557417 | Success: lint, complete applicable test suite, reproducible synthetic example and EDA/sidecar evidence |
| Independent train-validation sidecar assessment | 46259557442 | Success: artifact/provenance checks, independent diagnostics and conceptual challenge |
| Independent validation checks | 46259557455 | Success: validation lint, synthetic validation tests and reproducible synthetic example |

The sidecar workflow executed `python scripts/run_conceptual_challenge.py` against the pinned model archive (training run `46134589735`, artifact `15260620104`, SHA256 `8c55a6120edb20ba06135f20638a72c38d00097556d7d33601daa3e2d4074449`) and train/validation sidecar archive (sidecar run `46147611839`, artifact `15264840781`, SHA256 `16d5becb2cd61f3465dab719b6f45b59d2d775a78df8a990660045aa615b33ca`). It verified the raw workbook and canonical parsed-dataframe checksums, model and sidecar manifests, the 21-feature order, row-key alignment and train/validation disjointness. It opened only the allowlisted model assets, provenance/manifests and train/validation sidecars.

The primary evidence bundle is GitHub artifact `creditguard-conceptual-challenge-46259557442` (artifact ID `15308929343`, ZIP SHA256 `e35cd76d0bc79d3c61c3acb3c4fb724ec11516a9ff738c0fe3f0068f6f477537`). Its evidence manifest lists 61 generated files; the file sizes and SHA256 values were independently checked against the archived contents with no mismatches. Supplemental independent-validation outputs are in artifact `creditguard-independent-validation-extension-46134589735` (artifact ID `15309228812`, ZIP SHA256 `788fe01a41daf722208ba091d57a47991e3cc770fb2dbc0de32d977ecbafc087`). The conceptual artifact is retained by GitHub Actions until its configured expiry; preserve it outside the workflow retention window if longer-term evidence retention is required.

The report records validation-set baseline AUCs of 0.7162 (Logistic Regression), 0.7836 (Random Forest) and 0.7884 (XGBoost), each on 6,000 validation rows. Training-only repayment-status ablation reduced validation AUC by 0.0625, 0.0433 and 0.0521 respectively. Adjacent positive repayment-code response checks reported 3/21, 10/21 and 9/21 directional violations respectively. The independent Logit challenge found six terms with VIF above 10 (maximum 26.43), while the findings register records seven open observations, including intended-use, prediction-time, undocumented-code, source-provenance and Random Forest generalization-gap limitations. Detailed tables and figure captions are in the evidence bundle rather than copied into this methodology page.

This evidence is a completed independent challenge of frozen candidate artifacts, not a champion selection, deployment decision, fairness certification or approval for operational reliance. No final-test data, labels or predictions were opened; no calibrator, threshold or champion decision was changed. The final-test access gate and the remaining integration/governance blockers in this document continue to apply.
