# Feature-engineering challenge: repayment history and statement behaviour

**Status:** completed research challenger; not integrated into the core training pipeline.  
**Decision:** retain two repayment-history summaries as an optional research challenger. Do not replace the frozen baseline or treat this result as a production approval.

## Executive finding

Two compact summaries of the six-month repayment-status history materially improved the Logistic Regression challenger under the fixed, duplicate-aware five-fold training evaluation. The baseline's mean held-out ROC-AUC was **0.7248** (fold standard deviation 0.0115); the 23-input challenger reached **0.7608** (0.0131). PR-AUC, Brier score and log loss also improved. A paired 1,000-resample duplicate-group bootstrap on the 6,000-row validation partition produced intervals excluding zero for all four metric differences.

The retained additions are:

1. `documented_delay_month_count`: number of the six repayment-status observations with source-documented positive delay codes 1–9.
2. `maximum_documented_delay_code`: maximum positive delay code across the six observations, or 0 when no positive delay code is present. Code 9 remains the source's open-ended “9 months and above” bucket; it is not interpreted as exactly nine months.

The summaries preserve all original 21 inputs. They are deterministic transformations of existing data, not new information. Their value is that a regularized linear model can use a compact count and severity summary in addition to its month-specific repayment inputs. The new summaries are correlated (Pearson correlation **0.822**) and partially redundant with raw PAY columns, so coefficient magnitudes should not be interpreted as independent causal effects.

## Scope and data contract

The source is the UCI *Default of Credit Card Clients* dataset (30,000 historical records). The project's predictive contract uses 21 columns: `LIMIT_BAL`, `EDUCATION`, `AGE`, `PAY_1`–`PAY_6`, `BILL_AMT1`–`BILL_AMT6` and `PAY_AMT1`–`PAY_AMT6`. Source `ID` is lineage-only; `SEX` and `MARRIAGE` remain separate descriptive subgroup fields and are not model inputs.

The UCI documentation orders the repayment observations from September 2005 back to April 2005: source `PAY_0` is September, followed by `PAY_2` (August), `PAY_3` (July), `PAY_4` (June), `PAY_5` (May) and `PAY_6` (April). The existing preparation maps source `PAY_0` to model column `PAY_1`; it does not create a source `PAY_1` observation. The UCI source describes `BILL_AMT1`–`BILL_AMT6` and `PAY_AMT1`–`PAY_AMT6` in the same September-to-April month order. It describes the latter as “previous payment” amounts but does not specify a precise statement-settlement pairing. For that reason, this challenge did **not** create payment-to-bill coverage ratios.

UCI's additional variable information documents `-1` as pay duly and positive codes `1`–`9` as delay categories. The source documentation does not define codes `-2` and `0`, although both occur frequently in the data. This challenge does not assign meanings to them, map them to each other, or overwrite them. The original status values remain unchanged and available to the model; engineered delay summaries count only codes 1–9. The existing data-preparation process handles the documented/observed education category mapping; this challenger does not recode source categories.

The supplied source audit reports negative statement balances in all six bill columns (approximately 1.97%–2.29% per column). Negative bills are preserved, not clipped. Credit limits must be strictly positive; an invalid zero denominator fails closed. Missing or non-finite feature values and repayment codes outside the source schema domain also fail closed. In the supplied data audit, no missing values were observed. The six payment-amount columns contained zeros and a right-skewed positive range; a signed `log1p` screen was used so an unusual negative amount would not be silently truncated.

**Prediction-time limitation:** the fields refer to April–September 2005 and the response is “default payment next month”. The tabular source has no row-level observation timestamp for an out-of-time split. This work can establish internal consistency with the source's month definitions, but not a current-production scoring timestamp or temporal transportability.

## Hypotheses and screening protocol

Three compact families were screened. All feature transformations are row-local and deterministic; no target information, global statistics, validation labels or final-test data enter their construction.

| Family | Candidate summaries | Rationale | Decision |
|---|---|---|---|
| Repayment history | documented delay-month count; maximum documented delay code; recent-three-month minus earlier-three-month delay count | Captures breadth, severity and a coarse recent trajectory of recorded repayment delay | Retain count and maximum severity only |
| Statement utilisation | mean, maximum and standard deviation of `BILL_AMT / LIMIT_BAL` across six months | Normalises statement balances by available credit; allows negative and above-limit values without clipping | Reject: no material standalone CV improvement |
| Payment activity | mean and standard deviation of signed `log1p(PAY_AMT)` across six months | Summarises payment amount scale and variability without assuming a specific bill settlement match | Do not retain: weaker than repayment summaries and increases complexity |

The recency contrast uses the verified month order: September–July versus June–April. It added almost no incremental training-fold performance after the retained two-feature summary. Payment coverage was deliberately excluded because the source's “previous payment” definition does not establish a unique bill pairing.

The comparison is intentionally restricted to Logistic Regression. Its regularization was fixed at `C=0.1`, the baseline configuration recorded in the frozen training provenance. The same estimator, regularization, rows, fold assignments and preprocessing design were used for baseline and candidate feature sets. This isolates the incremental effect of the transformations without retuning model families. It does not claim that the same gains would occur for Random Forest or XGBoost.

### Training-only cross-validation

The 18,000 training observations were evaluated using five folds of `StratifiedGroupKFold` with shuffle enabled and seed 42. Duplicate-feature groups never cross a fold boundary. Each fold fits its own StandardScaler and education one-hot encoder inside the scikit-learn pipeline. The 6,000 validation observations are not used for feature-family screening or feature retention.

| Feature set | Added columns | ROC-AUC mean (SD) | PR-AUC mean | Brier mean | Log loss mean |
|---|---:|---:|---:|---:|---:|
| Original baseline | 0 | 0.7248 (0.0115) | 0.5105 | 0.14443 | 0.46518 |
| Delay-month count only | 1 | 0.7546 (0.0126) | 0.5181 | 0.14067 | 0.44727 |
| Maximum delay severity only | 1 | 0.7474 (0.0113) | 0.5081 | 0.14184 | 0.45308 |
| Recency contrast only | 1 | 0.7232 (0.0107) | 0.5055 | 0.14463 | 0.46481 |
| **Count + maximum severity** | **2** | **0.7608 (0.0131)** | **0.5197** | **0.13966** | **0.44436** |
| Count + maximum + recency | 3 | 0.7612 (0.0131) | 0.5191 | 0.13972 | 0.44431 |
| Utilisation family | 3 | 0.7238 (0.0111) | 0.5104 | 0.14439 | 0.46493 |
| Payment-activity family | 2 | 0.7486 (0.0126) | 0.5145 | 0.14184 | 0.45306 |
| All eight candidates | 8 | 0.7660 (0.0136) | 0.5184 | 0.13970 | 0.44321 |

The full eight-feature set gives a modest ROC-AUC/log-loss change over the two-feature set, but has slightly lower PR-AUC and a slightly worse Brier score, adds six more columns and gives no clear simplicity-adjusted case for retention. The recency extension changes mean ROC-AUC by only about **0.0003** and offers no consistent improvement across the other metrics. The utilisation-only set is effectively indistinguishable from baseline. The two-feature set therefore provides the strongest compact and consistent balance.

The baseline-to-challenger mean training-minus-held-out ROC-AUC gap is **0.00234** versus **0.00263**; the corresponding held-out-minus-training log-loss gap is **0.00219** versus **0.00213**. The challenger does not show a material worsening of these average generalisation-gap diagnostics. The machine-readable summary in `feature_screening_cv_summary.csv` records each feature set’s fold mean, standard deviation and generalisation-gap diagnostics; the runner also writes detailed per-fold outputs when executed.

![Training-only CV screening](feature_engineering_challenge/figures/training_cv_roc_auc_screening.svg)

## Held-out validation comparison

After fixing the two-feature challenger from training-only screening, the same Logistic Regression specification was fit on all 18,000 training rows and scored on the 6,000 validation rows. No feature family was selected using validation results.

| Metric | Original 21-feature baseline | 23-feature challenger | Challenger minus baseline |
|---|---:|---:|---:|
| ROC-AUC | 0.71617 | 0.76159 | +0.04541 |
| PR-AUC | 0.49757 | 0.51157 | +0.01401 |
| Brier score | 0.14569 | 0.13932 | -0.00637 |
| Log loss | 0.46815 | 0.44298 | -0.02517 |

Paired uncertainty was estimated with **1,000 valid duplicate-group bootstrap resamples**, seed 42, sampling the 5,977 validation duplicate groups with replacement and retaining each selected group's rows through row weights. Intervals are percentile 95% intervals for the paired challenger-minus-baseline metric difference.

| Difference | Point estimate | Paired group-bootstrap 95% interval |
|---|---:|---:|
| ROC-AUC | +0.04541 | [+0.03493, +0.05596] |
| PR-AUC | +0.01401 | [+0.00242, +0.02468] |
| Brier score | -0.00637 | [-0.00808, -0.00470] |
| Log loss | -0.02517 | [-0.03037, -0.02000] |

All four intervals exclude zero in the favourable direction. This is stronger evidence than a small point-estimate change alone. The bootstrap addresses dependence represented by persisted duplicate-feature groups; it does not correct every possible source of sampling dependence or replace an out-of-time/external evaluation.

![Validation metric differences](feature_engineering_challenge/figures/final_validation_metric_deltas.svg)

## Feature-level interpretation and model-risk challenge

### Retained feature 1 — documented delay-month count

- **Economic rationale:** repeated delayed-status observations summarise the breadth/persistence of recorded repayment difficulty across six monthly observations.
- **Provenance and availability:** calculated only from the six source repayment-status fields, April–September 2005; no identifier, target, sensitive attribute or later-period data is used.
- **Stability:** standalone cross-validated ROC-AUC is 0.7546; in the two-feature challenger its standardized coefficient is positive in all five folds, mean **0.6255**, fold SD **0.0191**.
- **Redundancy and interpretability:** it compresses six raw status inputs into one understandable count, but overlaps with the source statuses. It is not an independent behavioural measurement.
- **Potential subgroup implications:** its training-set mean differs descriptively across SEX groups (0.899 for code 1; 0.787 for code 2) and age bands. This indicates distributional differences worth monitoring, not discrimination or disparate impact by itself.

### Retained feature 2 — maximum documented delay code

- **Economic rationale:** captures the largest source-documented positive delay category, complementing the count of months affected.
- **Provenance and availability:** same source variables and historical window as the delay count. Values 1–8 denote the source delay categories; 9 is the upper-coded 9-months-and-above category.
- **Stability:** standalone cross-validated ROC-AUC is 0.7474; in the two-feature challenger its standardized coefficient is positive in all five folds, mean **0.3455**, fold SD **0.0232**.
- **Redundancy and interpretability:** correlation with the delay count is **0.822**; the two features should be interpreted jointly as breadth and maximum observed severity, not as independent effects. Regularization remains important.
- **Potential subgroup implications:** descriptive distributions vary by SEX, MARRIAGE and AGE band. MARRIAGE code 3 has only 214 training observations and the 60+ age band has 201, so their summary statistics are especially uncertain.

### Rejected families and edge cases

- **Recency contrast:** the chronological recent-versus-older difference is easy to explain, but its standalone CV ROC-AUC is 0.7232 and adding it to the two retained features gives only a marginal ROC-AUC change with mixed PR-AUC/Brier movement. Excluded to avoid a redundant trend variable.
- **Utilisation summaries:** bill/limit ratios are economically interpretable, but the family alone did not improve cross-validated discrimination or loss in this model. Negative bill amounts remain negative ratios; values are not clipped at zero or at 100%. `LIMIT_BAL <= 0` fails closed.
- **Payment amount summaries:** signed `log1p` statistics preserve zeros and any negative edge values. The family has some standalone signal, but is weaker than the repayment family and its exact relationship to statement balances is not sufficiently specified to justify payment-coverage ratios.
- **Unusual repayment codes:** `-2` and `0` are left as raw values in the original predictors. Only positive 1–9 codes enter the documented-delay summaries. Inputs outside the schema's `-2` to `9` range are rejected rather than silently mapped.
- **Missingness:** the source workbook audit reports no missing data; the transformer nevertheless rejects missing and non-finite inputs. It performs no imputation.
- **Categories:** existing education preprocessing is retained; unknown one-hot categories are handled with the baseline's `handle_unknown="ignore"` behavior. SEX and MARRIAGE are loaded only for aggregate descriptive analysis and never passed into the estimator.

## Context against the existing candidate set

This extension tests feature engineering on Logistic Regression only. The frozen historical validation snapshot in the project reports ROC-AUC 0.7836 for Random Forest and 0.7884 for XGBoost, compared with 0.7162 for the original Logistic Regression. The 23-feature Logistic Regression challenger reaches 0.7616, improving the linear comparator but remaining below those frozen non-linear candidate results. This extension does not change the candidate ranking, modify candidate artifacts, or select a champion.

## Recommendation and restrictions

**Retain the two repayment summaries as an optional research challenger.** The improvement is meaningful in the fixed grouped cross-validation and is corroborated by paired validation intervals. The evidence does not justify retaining the larger eight-feature set: its marginal ROC-AUC/log-loss advantages are offset by mixed PR-AUC/Brier behaviour and unnecessary feature complexity.

This is not a production model decision. Do not promote the new features into the frozen 21-feature contract without a separate integration and validation review. No calibrator, threshold, champion or lending decision was selected. The final-test partition was not read, scored, summarized or used. The source is a historical 2005 Taiwanese dataset with no row-level observation date for out-of-time validation; transportability, present-day stability, subgroup performance and operational missing-value policy remain open limitations.

## Reproducibility and implementation

Install the development requirements and provide the existing row-keyed train/validation sidecars (features, labels, duplicate groups and sensitive attributes) plus `validation_sidecar_manifest.json`:

```bash
python -m pip install -r requirements-dev.txt
python scripts/run_feature_engineering_challenge.py --sidecar-dir /path/to/validation_sidecars --output-dir reports/feature_engineering_challenge --bootstrap-resamples 1000 --seed 42
```

The runner hash-checks each consumed sidecar against the manifest, requires the exact ordered 21-feature schema and 18,000/6,000 row counts, checks row-key and duplicate-group boundaries, and reads no test sidecars. It creates fold summaries, coefficient-stability outputs, validation deltas, group-bootstrap intervals, subgroup feature summaries, JSON provenance and figures. The frozen core training pipeline, DVC/Make integration, README, model card, independent-validation implementation and model artifacts are not modified.

### Implementation files

- `src/challenges/feature_engineering.py` — deterministic transformations and an isolated, fold-safe Logistic Regression pipeline.
- `scripts/run_feature_engineering_challenge.py` — sidecar integrity checks, grouped CV screening, final paired validation comparison, bootstrap and aggregate outputs.
- `tests/challenges/test_feature_engineering_challenge.py` — synthetic regression tests for transformations, unusual values, cloning, training-only preprocessing and group bootstrap.
- `reports/feature_engineering_challenge/` — machine-readable summaries, bootstrap results, coefficient stability, subgroup aggregates and figures.

### Source references

- UCI Machine Learning Repository, [Default of Credit Card Clients — dataset 350](https://archive.ics.uci.edu/dataset/350/default%2Bof%2Bcredit%2Bcard%2Bclients), especially “Additional Variable Information”.
- Yeh, I.-C. & Lien, C.-H. (2009), *The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients*, *Expert Systems with Applications*; UCI dataset DOI: [10.24432/C55S3H](https://doi.org/10.24432/C55S3H).

**Test evidence:** the focused challenge test suite passed **9 tests** in the local Python environment. A clean repository-wide CI run on the committed branch head is still required for release-level verification.
