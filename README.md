# CreditGuard

**An evidence-led credit-model risk assessment portfolio project.**

CreditGuard is an educational case study exploring how a credit-risk model can be developed, independently challenged, assessed and governed. It uses the public UCI *Default of Credit Card Clients* dataset: 30,000 historical records from Taiwan covering repayment and billing behaviour in 2005.

The project is designed to demonstrate practical capabilities relevant to model-risk work: data quality and leakage controls, model development, independent validation, conceptual challenge, fairness diagnostics, explainability, robustness, monitoring, governance and reproducible evidence.

> **Use boundary:** CreditGuard is an independent educational portfolio project. It is not affiliated with, endorsed by or sponsored by American Express, uses no American Express customer data, and is not a production lending system or formal regulatory/model approval.

## Start here

- **[Project overview and current implementation status](https://github.com/sharanyasharma8/CreditGuard/tree/docs/portfolio-presentation-refresh)** — what the project assesses, what is verified and what remains under review.
- **[Architecture and integration status](https://github.com/sharanyasharma8/CreditGuard/blob/docs/portfolio-presentation-refresh/docs/PROJECT_ARCHITECTURE.md)** — component boundaries and the actual release/integration state.
- **[Integration register](https://github.com/sharanyasharma8/CreditGuard/blob/docs/portfolio-presentation-refresh/docs/INTEGRATION_REGISTER.md)** — exact revisions, workflow evidence, outstanding blockers and merge readiness.
- **[Canonical implementation branch](https://github.com/sharanyasharma8/CreditGuard/tree/release/creditguard-integrated)** — integrated code and supporting documentation.
- **[Model-risk assessment and governance work](https://github.com/sharanyasharma8/CreditGuard/pull/43)** — report-generation work currently under review; not yet an approved or current final report.

## What the project investigates

A useful credit-risk model assessment requires more than a predictive score. CreditGuard is structured around questions such as:

1. Are the source data, transformations, feature definitions and split controls reliable?
2. Are candidate models developed with appropriate leakage safeguards and traceable artifacts?
3. Can model performance and raw calibration behaviour be independently assessed?
4. Can the model be challenged through explainability, sensitivity and robustness analysis?
5. Do performance or error patterns differ across population subgroups, and how uncertain are those estimates?
6. Are findings, limitations, monitoring assumptions and evidence lineage documented clearly?

## Current status

The canonical implementation baseline is `release/creditguard-integrated` at `5d4e37ac82b4b46651bd14ad5b9a340d0139b0f1`.

The release contains the data-acquisition, preparation, candidate-development, guarded-calibration and simulated-monitoring foundation. Additional current-head component work is available for review:

| Component | Current evidence | Boundary |
|---|---|---|
| Candidate selection and fairness | [PR #38](https://github.com/sharanyasharma8/CreditGuard/pull/38): prior head `dd4b459` passed four workflows; latest head `4c2ebb9` adds subgroup calibration, age ablation and local-input mode | On current head, CI [46255658610](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46255658610), independent validation [46255658665](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46255658665) and specialist diagnostics [46255658684](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46255658684) failed at lint before tests/evidence; sidecar assessment [46255658659](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46255658659) remains in progress; report provenance is stale |
| Independent validation | [Validation implementation branch](https://github.com/sharanyasharma8/CreditGuard/tree/feature/core-independent-validation) | Exact-head workflow not yet verified; reusable local-input contract remains incomplete |
| Conceptual challenge and explainability | [Challenge implementation branch](https://github.com/sharanyasharma8/CreditGuard/tree/phase2/conceptual-challenge) | Exact-head tests/workflow and generated evidence remain to be verified |
| Governance/report generation | [PR #43](https://github.com/sharanyasharma8/CreditGuard/pull/43) | CI currently fails at lint; report and evidence manifest are stale |
| Reproducibility orchestration | [PR #42](https://github.com/sharanyasharma8/CreditGuard/pull/42) | latest CI is still running after an earlier head failed; validation and report targets remain explicitly blocked |
| Serving verification | [PR #44](https://github.com/sharanyasharma8/CreditGuard/pull/44) | Exact-head CI and synthetic serving checks passed; separate and unmerged |

These components must not be presented as one fully integrated end-to-end application. The integration register records their exact revisions and evidence.

## Data and assessment safeguards

- The predictive matrix contains 21 prepared features.
- `ID` is used for lineage, not prediction.
- `SEX` and `MARRIAGE` are retained separately for subgroup diagnostics, not included as predictive inputs.
- Duplicate feature groups are kept within a single partition.
- Preprocessing is fitted within training folds.
- Raw validation probabilities are not treated as approved calibrated probabilities.
- The source has no suitable observation timestamp for out-of-time validation.
- No final-test outcome evaluation is authorised or claimed.

## Important limitations

The dataset is historical and specific to Taiwan in 2005. It does not establish suitability for current applicants, another geography, product, institution or lending policy. No approved production champion, calibrator, operating threshold, live monitoring feed, production deployment or formal model-risk approval is claimed.

The current release does not yet provide a verified clean-checkout run covering the entire lifecycle from data acquisition through independent validation and governance report generation. A passing component workflow is not proof of end-to-end integration.

## Repository and evidence

- [Integrated release code](https://github.com/sharanyasharma8/CreditGuard/tree/release/creditguard-integrated)
- [Data-pipeline contract](https://github.com/sharanyasharma8/CreditGuard/blob/release/creditguard-integrated/docs/DATA_PIPELINE_HANDOFF.md)
- [Validation methodology](https://github.com/sharanyasharma8/CreditGuard/blob/release/creditguard-integrated/docs/VALIDATION_METHODOLOGY.md)
- [Validation artifact interface](https://github.com/sharanyasharma8/CreditGuard/blob/release/creditguard-integrated/docs/VALIDATION_ARTIFACT_INTERFACE.md)
- [Model card](https://github.com/sharanyasharma8/CreditGuard/blob/release/creditguard-integrated/docs/model_card.md)
- [Assumptions and limitations](https://github.com/sharanyasharma8/CreditGuard/blob/release/creditguard-integrated/docs/assumptions_and_limitations.md)
- [Monitoring plan](https://github.com/sharanyasharma8/CreditGuard/blob/release/creditguard-integrated/docs/monitoring_plan.md)

For the full current picture, begin with the project overview and integration register rather than interpreting individual pull requests as a completed release.
