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

## Execution modes

**Local clean-clone mode** (the default interface for Account 6 orchestration):

```bash
PYTHONPATH=src python scripts/run_model_decision_diagnostics.py \
  --project-root . \
  --output-dir reports/validation/fairness \
  --input-mode local
```

Local mode consumes `models/*.joblib` and their manifests, the local CV comparison, persisted validation predictions, registered criteria, split manifests and hash-verified train/validation sidecars. It checks model SHA256 and manifest identity, dependency/feature/split provenance, canonical row-key and validation-position order, target alignment, and prediction parity by re-scoring each local candidate. It writes `summary.json`, `provenance.json`, and `findings.csv` in addition to the detailed output tables. Its provenance is explicitly `execution_mode=local`, records input/output SHA256 hashes and does not assert frozen GitHub run IDs.

**Pinned frozen-evidence mode** remains available separately and is the specialist workflow's default:

```bash
PYTHONPATH=src python scripts/run_model_decision_diagnostics.py \
  --training-dir artifacts/training \
  --data-engineering-dir artifacts/data-engineering \
  --output-dir reports/validation/fairness
```

Pinned mode retains the immutable controlled upstream artifact IDs, archive SHA256 values, runtime pins and historical raw-performance comparison. Do not relabel local outputs as the pinned controlled run.

## Method and restrictions

- Training-only CV negative log loss remains the primary tuning metric. Candidate selection uses the registered 0.005 validation ROC-AUC tolerance, converged raw validation calibration slope in [0.9, 1.1], and the registered Logistic Regression → Random Forest → XGBoost simplicity order.
- The threshold grid is diagnostic only. No operating threshold is selected or recommended.
- Bootstrap resampling samples duplicate-group IDs with replacement and carries all rows in each sampled group.
- AGE-excluded refits use training rows only, with original selected hyperparameters held fixed. Validation is used only to score.
- No final-test rows/outcomes are read, no calibrator is fit, no production champion is declared, and no fairness certification is made.

Artifact bundle: `creditguard-model-decision-diagnostics` from the Account 5 specialist workflow.


| \`subgroup_calibration_assessment.csv\`, \`.json\` | Validation-only calibration by SEX, AGE_BAND, MARRIAGE and pairwise SEX×AGE_BAND / SEX×MARRIAGE intersections: observed/predicted event rates, Brier score, diagnostic GLM intercept/slope, subgroup-minus-overall paired duplicate-group-bootstrap intervals, support and instability flags |
| \`threshold_gap_sensitivity.csv\` | Minimum and maximum maximum-subgroup gap and range across the registered 17-threshold diagnostic grid, including unstable-threshold counts |

Calibration GLMs are diagnostic fits of observed outcomes on the logit of raw model probabilities. They do not transform probabilities or create a serving calibrator. Fits are withheld unless a cell contains at least 100 rows, 20 observations in each outcome class and 30 duplicate-group clusters. Paired subgroup-minus-overall confidence intervals reuse the same duplicate-group bootstrap draws. Intersections are pairwise only; a three-way intersection is not emitted. Interval exclusion of zero is descriptive and not adjusted for the number of comparisons. Small or unstable cells remain in the machine-readable output with explicit flags rather than being interpreted as reliable.
