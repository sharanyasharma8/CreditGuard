# Account 5 validation fairness outputs

The specialist GitHub Actions workflow generates this directory from the pinned controlled model bundle and train/validation sidecars. These are run outputs, not manually curated values.

| File | Contents |
|---|---|
| `candidate_comparison.json`, `candidate_comparison.csv` | Registered CV negative log loss/AUC, validation ROC-AUC, raw calibration intercept/slope/convergence and final development disposition |
| `threshold_fairness_validation.json`, `threshold_fairness_validation.csv` | Fixed 17-threshold subgroup selection rate, TPR, FPR and precision with class counts, flags and duplicate-group bootstrap intervals |
| `threshold_fairness_gaps.csv` | Per-metric subgroup ranges plus demographic-parity and equalized-odds differences and cluster-bootstrap intervals |
| `subgroup_risk_profiles.json`, `subgroup_risk_profiles.csv` | SEX, all four AGE_BAND groups, and MARRIAGE supplemental profiles: n, defaults/non-defaults, AUC, Brier score, mean predicted default rate and observed default rate with cluster-bootstrap intervals |
| `age_ablation_comparison.json`, `age_ablation_comparison.csv` | Validation-only comparison of frozen AGE-included models and AGE-excluded refits trained on the training partition only |
| `age_ablation_gap_comparison.csv` | Per-threshold subgroup gap comparison between AGE-included and AGE-excluded model predictions |
| `bootstrap_metadata.json` | Resampling unit, duplicate-group counts, seed, confidence and fixed threshold grid |
| `provenance_manifest.json` | Upstream run/artifact IDs, archive and split hashes, runtime, candidate disposition and access restrictions |
| `findings.json` | Evidence-linked subgroup-risk, fairness-gap and AGE-ablation findings |
| `MODEL_DECISION_AND_FAIRNESS_REPORT.md` | Report generated from the CSV output tables |

## Method and restrictions

- Training-only CV negative log loss remains the primary tuning metric. Candidate selection uses the registered 0.005 validation ROC-AUC tolerance, converged raw validation calibration slope in [0.9, 1.1], and the registered Logistic Regression → Random Forest → XGBoost simplicity order.
- The threshold grid is diagnostic only. No operating threshold is selected or recommended.
- Bootstrap resampling samples duplicate-group IDs with replacement and carries all rows in each sampled group.
- AGE-excluded refits use training rows only, with original selected hyperparameters held fixed. Validation is used only to score.
- No final-test rows/outcomes are read, no calibrator is fit, no production champion is declared, and no fairness certification is made.

Artifact bundle: `creditguard-model-decision-diagnostics` from the Account 5 specialist workflow.
