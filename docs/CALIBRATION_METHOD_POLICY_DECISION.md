# Calibration method eligibility — owner decision required

**Status:** Open. No policy has been selected or implemented.

**Decision owner:** Project owner, with the project supervisor and model-development/calibration owners.

## Question

Should raw/no-calibration be eligible as a final probability method, or should a Platt/isotonic calibrator be eligible only when it strictly improves on raw probabilities on both registered probability-quality metrics?

The current implementation reports raw probabilities as a benchmark. Its automatic method selector compares Platt and isotonic and accepts only one unique common winner for log loss and Brier score. It does not currently make raw/no-calibration an eligible winner. The registered champion rule also requires the selected development candidate's validation calibration slope to be within 0.9–1.1. The criteria file does not define the raw-method exception or comparison rule.

## Interpretation A — raw/no-calibration is eligible

Treat three methods as candidates for each model: raw, Platt and isotonic.

- A method is eligible only if it is the unique best method on both log loss and Brier score on the approved, row-aligned validation evidence.
- A tie or disagreement remains review-required; there is no new tie-break.
- Raw may be the final method when it uniquely wins both metrics. In that case, no fitted calibration transform is required. The owner must decide whether to persist an explicit method "none" identity artifact or mark the raw model as having no calibrator.
- The existing champion calibration-slope requirement still applies to the probabilities of the method being considered. Allowing raw as a method must not silently waive the 0.9–1.1 rule.

**Consequence:** calibration is not forced when it does not improve the registered probability metrics. The workflow needs a clearly defined no-calibrator artifact/report representation and serving treatment.

## Interpretation B — calibration must beat raw on both metrics

Treat raw only as a benchmark. A Platt or isotonic method is eligible only when it has a unique common win over the alternative calibrator and is strictly better than raw on both log loss and Brier score.

- "Better" means lower log loss and lower Brier score than raw on the same canonical validation rows.
- A tie, metric disagreement, or failure to beat raw on either metric blocks the calibration method decision for that model.
- Raw cannot be promoted as the final method under this interpretation. A failure to calibrate successfully leaves the model without an approved final probability method.

**Consequence:** the rule is more conservative about shipping a transform that does not improve both probability metrics, but it can leave a candidate without an eligible method even when raw probabilities are usable.

## Comparability questions to resolve with the policy

The current diagnostic labels raw metrics as held-out validation and calibrated metrics as group out-of-fold validation. Both are computed over the same canonical validation row keys, but the fitted-calibrator predictions are cross-fitted by duplicate group. The owner should explicitly confirm that this comparison is acceptable, or require raw and calibrated metrics to be generated under one identical grouped out-of-fold evaluation frame before applying either interpretation.

The owner should also confirm whether the calibration-slope range remains a strict requirement for raw/no-calibration and how an identity mapping is represented in manifests and serving JSON. The existing serving contract supports method "none", but that does not itself settle selection eligibility.

## What is not being decided here

This note does not choose either interpretation, alter the Platt/isotonic selector, set an empirical threshold, choose a champion, approve serving, or authorize a calibration run. No final-test labels, outcomes or metrics are used.

## Required approval record

The owner should record one explicit interpretation, resolve the comparability and identity-artifact points above, and approve a corresponding code/config/documentation change through review before any real calibration run is authorized.
