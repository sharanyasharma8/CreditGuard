# CreditGuard — Model Risk Management Role Alignment

CreditGuard is an educational portfolio case study designed to demonstrate practical skills relevant to entry-level model-risk oversight of machine-learning models. It is not an American Express project, does not use American Express data and does not represent institutional or regulatory approval.

The project is intentionally centred on model assessment and governance rather than on the number of algorithms or deployment features.

## Role capability mapping

| Model Risk Management capability | CreditGuard evidence | Honest boundary |
|---|---|---|
| Independent oversight and effective challenge | Validation code separated from model-development code; train/validation integrity checks; raw performance review; grouped uncertainty; documented findings; the separately scoped training-only statsmodels challenger and extended effective-challenge diagnostics are integrated through PR #58; exact-head runs passed | A single-owner portfolio can demonstrate independent-methodology discipline, but it is not an external second-line review or an institutionally independent validation function. |
| Conceptual soundness | Repayment-direction probes, grouped permutation, partial dependence, training-only ablations and sensitivity analysis | Extended conceptual-challenge work is integrated through PR #58. Its statsmodels comparator is fitted on 18,000 training rows and scored on 6,000 validation rows only; it does not alter the frozen candidate artifacts or make a candidate-selection decision. These analyses are diagnostic, not causal evidence. |
| Quantitative model assessment | ROC-AUC, PR-AUC, Brier score, group-bootstrap intervals, train-versus-held-out-CV gaps and subgroup performance descriptions | The raw metric calculations are preserved historical results; a later refresh verified input lineage but did not recalculate those raw results. |
| Data and model controls | Source audit, 21-feature contract, duplicate-aware partitions, fold-local preprocessing, row-keyed sidecars, model manifests and SHA-256 checks | The source is a historical Taiwan 2005 cohort and cannot support out-of-time validation. |
| Fairness and subgroup risk | Separate sensitive-attribute sidecars, subgroup descriptions, small-sample flags and candidate/fairness diagnostics | Results are descriptive; threshold-dependent fairness has not been approved or certified. |
| Model governance and gap assessment | Model card, candidate inventory, findings register, risk register, approval gates and explicit use restrictions | The report-builder and fresh-checkout orchestration remain under review; the earlier `make train` integration failure still needs an observable subprocess diagnostic and a successful rerun. |
| Communicating risk | Consolidated validation report, evidence tables, model-use disposition and limitations | These are portfolio reports, not reports delivered to real business partners or model committees. |
| Reproducible execution | Controlled model artifact, clean-process loading, sidecar integrity and component CI | The full fresh-checkout data-to-report pipeline has not yet passed as one integrated run. |
| Cross-functional execution | Documented component contracts for data, development, validation, calibration, serving and monitoring | Do not claim actual cross-functional employment or stakeholder delivery; describe the engineering interfaces and coordination artefacts accurately. |

## What the evidence shows

The controlled development run produced Logistic Regression, Random Forest and XGBoost candidate pipelines. The frozen validation snapshot reports ROC-AUC values of 0.7162, 0.7836 and 0.7884 respectively. These are raw, uncalibrated estimates. Their confidence intervals overlap, and they do not establish a production ranking.

The Random Forest training-versus-held-out-CV ROC-AUC gap of 0.1422 is a material challenge signal. The evidence does not establish its cause. The data split also concentrates all 17 larger repeated-feature groups (55 rows) in training; the impact on generalisation is unmeasured.

The subgroup analysis is descriptive and includes a small MARRIAGE category with 91 validation records. Group-bootstrap intervals were not uniformly wider than row-bootstrap intervals. Missingness testing is blocked pending a defined serving policy.

These limitations show why a reviewer should not confuse a high AUC with a safe or approved model.

## What CreditGuard does not claim

- It is not affiliated with American Express and does not use American Express customer data.
- It is not a production credit decision system or a formal regulatory validation.
- It does not provide an external institutional second-line opinion.
- It does not claim a fairness certification, approved calibrator, operating threshold or production champion.
- No row-level final-test records or final-test performance metrics were used. Aggregate final-test outcome-summary metadata and test row identifiers were present in upstream split/data-quality exports and were redacted from the distributable evidence copy; the corrected exporters have passed a real-data release workflow and the uploaded artifact was inspected; strict untouched-test attestation remains withheld pending separate reviewer sign-off and historical-copy disposition.
- It does not demonstrate GenAI, LLM or agentic-model validation; the current scope is supervised tabular ML.

## Professional references

- [Federal Reserve, Revised Guidance on Model Risk Management (SR 26-2, 17 April 2026)](https://www.federalreserve.gov/supervisionreg/srletters/sr2602.htm)
- [Federal Reserve, Supervisory Guidance on Model Risk Management](https://www.federalreserve.gov/frrs/guidance/supervisory-guidance-on-model-risk-management.htm)
- [American Express, Analyst – Data Science, Gurugram](https://careers.americanexpress.com/en/sites/CX_1/job/26016185/)

The supervisory materials are reference points for model-risk principles, not a statement that this educational project is compliant with a bank's policies or applicable regulations.
