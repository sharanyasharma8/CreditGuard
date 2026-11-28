# Assumptions and Limitations

**Status:** Complete working register for model-risk review; not an approval record.  
**Evidence base:** release `5d4e37ac82b4b46651bd14ad5b9a340d0139b0f1`; see `reports/validation_evidence/manifest.json`.

## Evidence-backed facts

- Source dataset: UCI dataset 350, Taiwan credit-card clients, 30,000 observations and 23 source explanatory fields (including separately held SEX and MARRIAGE); ID is an identifier, leaving 21 model predictors after sensitive-field exclusion.
- The processed source table contains 25 columns including ID and target, 0 measured missing values and 0 invalid target values.
- The observed default proportion is 22.12%.
- The split has 18,000 train, 6,000 validation and 6,000 final-test rows, stratified with duplicate groups allocated to one partition.
- DQ-01 identifies 17 large duplicate-feature groups in training with 55 rows and 13 conflicting-target groups.
- The final test has not been used for candidate selection, calibration, threshold tuning or this validation report.
- The candidate comparison from the prior successful PR #38 head reports Random Forest as a provisional development candidate; PR #38 current head has uncompleted/failed validation and is not merged.
- Input contract is strict: 21 prepared features, invalid/missing input rejected; no imputation.
- Serving API and synthetic Docker tests were executed; no real deployment or approval was made.

## Assumptions used only for this case study

1. The historical one-month default-payment label is treated as the supervised target for comparative development purposes; it is not assumed to represent every lending product's legally or economically appropriate default definition.
2. The UCI source is treated as the authoritative source for the dataset description; local transformation hashes are used to establish artifact lineage.
3. Validation split membership and duplicate group IDs are trusted only to the extent of the signed/hashed workflow artifacts; the report builder checks the recorded hashes but does not independently recreate data preparation.
4. The prior candidate-selection output is retained as historical evidence; it is explicitly provisional because current PR #38 code changed and the latest diagnostics run failed before generating current outputs.
5. Monitoring limits in the current configuration are illustrative thresholds. They are not assumed to be approved risk tolerances or regulatory standards.

## Material limitations

### Population and time

The cohort is historical and Taiwan-specific. The processed analytical table does not contain an observation date that enables temporal partitioning. No out-of-time, external, contemporary, institution-specific or product-specific validation is evidenced.

### Duplicates and sample dependence

Feature-identical groups are present, and some have conflicting targets. Group-aware splitting and cluster bootstrap reduce one known leakage/dependence issue but do not establish independence from all shared borrowers, households, accounts, geography or institutional practices. DQ-01 is a representativeness/sample-composition limitation; the model-performance/fairness impact is not established.

### Prediction quality and calibration

All validation probabilities are raw. The calibration slope is a diagnostic regression, not a calibrated mapping. No approved calibration artifact, intercept/slope mapping, risk band or operating threshold exists. The Random Forest has a material in-fold to CV validation gap.

### Fairness and explainability

Threshold-free subgroup results are descriptive; threshold-based error/selection disparities are not available from a current-head validated workflow. The MARRIAGE=3 subgroup is small. Permutation and partial dependence are not causal explanations. Excluding sensitive columns from the feature set does not eliminate proxy effects.

### Input quality and serving

The input validation stress uses synthetic rows. Strict rejection is implemented, but performance effects under missingness, reject inference and coverage impacts have not been measured. Serving test metrics are synthetic; no production SLO, telemetry, security review or retention operation is evidenced.

### Governance and test boundary

Selection criteria are registered, but final-test acceptance thresholds remain null. No production champion, model/calibration owner approval, threshold approval, trusted signing key or one-time final-test authorization is present. Final-test outcomes remain unobserved.

## Explicitly not concluded

This report does not conclude that the model is fair, unbiased, calibrated, generalizable, statistically superior, legally compliant, secure for production, suitable for a U.S. or current Taiwan population, or approved for real lending. It does not infer a test-set result, a production champion, an owner approval or a regulatory compliance status.
