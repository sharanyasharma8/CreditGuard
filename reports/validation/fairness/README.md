# Candidate and subgroup fairness evidence

This directory contains the implementation and evidence contract for CreditGuard's candidate comparison and validation-only subgroup diagnostics.

## Outputs

| File | Contents |
|---|---|
| `candidate_comparison.json`, `candidate_comparison.csv` | Registered CV/validation metrics, raw calibration diagnostics, eligibility flags and development-stage candidate disposition |
| `threshold_fairness_validation.json`, `threshold_fairness_validation.csv` | Fixed-grid subgroup selection rate, TPR, FPR and precision with support counts and duplicate-group bootstrap intervals |
| `threshold_fairness_gaps.csv` | Subgroup metric ranges, demographic-parity and equalized-odds differences with bootstrap intervals |
| `subgroup_risk_profiles.json`, `subgroup_risk_profiles.csv` | Group-level AUC, Brier score, predicted and observed event rates, support and uncertainty |
| `subgroup_calibration_assessment.json`, `subgroup_calibration_assessment.csv` | Validation-only diagnostic calibration by SEX, AGE_BAND, MARRIAGE and pairwise intersections |
| `threshold_gap_sensitivity.csv` | Descriptive sensitivity of subgroup gaps across the fixed diagnostic threshold grid |
| `age_ablation_comparison.json`, `age_ablation_comparison.csv` | Training-only AGE-excluded refits, validation metrics and deltas against frozen AGE-included candidates |
| `age_ablation_gap_comparison.csv` | Threshold-specific subgroup-gap comparison for AGE-included and AGE-excluded variants |
| `bootstrap_metadata.json` | Resampling unit, cluster counts, seed, confidence level and diagnostic threshold grid |
| `provenance_manifest.json` | Exact source/run/artifact lineage, hashes, split identity, runtime and execution-boundary flags |
| `findings.json` | Evidence-linked descriptive findings and diagnostic limitations |

The current verified full output package is attached to [workflow run 46260976509](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46260976509), artifact `15309414479`. Its ZIP SHA-256 is `4e7681a44b91b7276280017f7eaeebab22c74d1929c58b7cbb3788294fee9cfc`; the embedded manifest SHA-256 is `cb92b462b2cf0a459abac16ccf33da3bd5038316f48c51c6a70a62ada3b4e495`. See the [candidate assessment report](../../MODEL_DECISION_AND_FAIRNESS_DIAGNOSTICS.md) for the calibration interpretation and output-file hashes.

## Execution modes

**Local-input mode** is intended for a clean local checkout and reproducibility orchestration:

```bash
PYTHONPATH=src python scripts/run_model_decision_diagnostics.py \
  --project-root . \
  --output-dir reports/validation/fairness \
  --input-mode local
```

It consumes local candidate artifacts/manifests, CV comparison, persisted validation predictions, registered criteria, split manifests and hash-verified train/validation sidecars. It checks model digests, feature/split lineage, row-key alignment, target alignment and prediction parity. Local mode records local input/output hashes and must not be relabelled as a pinned historical run.

**Pinned frozen-evidence mode** is used by the specialist workflow:

```bash
PYTHONPATH=src python scripts/run_model_decision_diagnostics.py \
  --training-dir artifacts/training \
  --data-engineering-dir artifacts/data-engineering \
  --output-dir reports/validation/fairness
```

Pinned mode verifies the controlled training and data-engineering archive identifiers/digests and records their historical source revisions.

## Method and restrictions

- The registered comparison criteria and simplicity order are read from `config/validation_criteria.yaml`; this component does not change them.
- The 17-point threshold grid is diagnostic only. No operating threshold is selected or recommended.
- Duplicate-group bootstrap samples group IDs with replacement and carries all rows in each sampled group.
- AGE-excluded refits use training rows only and retain original selected hyperparameters. Validation is used for scoring only.
- Subgroup calibration GLMs are diagnostic regressions of observed outcomes on the logit of raw probabilities. They do not transform scores or fit a serving calibrator.
- Calibration diagnostics are withheld for groups below the declared support thresholds: 100 rows, 20 observations in each outcome class and 30 duplicate-group clusters.
- Pairwise intersections are produced; three-way intersections are not.
- Undefined denominators, small support and unstable estimates are retained as explicit limitations.

No final-test rows/outcomes are read. No calibrator is fitted, no production champion is declared, no fairness certification is made and no approval for real lending use is implied.


## Release integration evidence binding

The replacement release-based PR reruns both local-input reproducibility and frozen pinned-evidence diagnostics against its exact PR head. Do not reuse the historical source revision or historical ZIP digest above as evidence for the integrated code. For the integrated revision, use the specialist Actions run attached to the replacement PR and its `creditguard-model-decision-diagnostics` artifact. The artifact's `provenance_manifest.json` records the exact `source_commit`, upstream artifact identities, and SHA256 hashes for generated inputs and outputs.

The threshold grid remains 17 fixed diagnostic cutoffs from 0.10 through 0.90. Every threshold result is diagnostic only; no operating cutoff is approved or recommended. Subgroup calibration retains 138 profiles, 120 estimable diagnostic fits and 18 withheld for insufficient support in the historical controlled run. In particular, MARRIAGE=3 has 91 validation rows; its calibration fit remains withheld. DP and EO gaps are descriptive comparisons across model variants and grid cutoffs, not findings at an approved operating threshold. No fairness certification or production champion is declared.
