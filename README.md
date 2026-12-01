# CreditGuard

**Evidence-led credit-risk modelling, independent challenge and model governance.**

[Integrated release implementation](https://github.com/sharanyasharma8/CreditGuard/tree/release/creditguard-integrated) · [Validation report](https://github.com/sharanyasharma8/CreditGuard/blob/8f42201b1eaac7c7b734a26043bdcffd9307691c/reports/validation_report.md) · [Release readiness](https://github.com/sharanyasharma8/CreditGuard/blob/8f42201b1eaac7c7b734a26043bdcffd9307691c/docs/RELEASE_READINESS_SCORECARD.md) · [Reviewer package](https://github.com/sharanyasharma8/CreditGuard/blob/8f42201b1eaac7c7b734a26043bdcffd9307691c/reports/model_risk_review_brief.md)

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-UCI%20%7C%2030%2C000%20observations-4B5563)
![Baseline](https://img.shields.io/badge/Baseline-21%20features-0F766E)
![Focus](https://img.shields.io/badge/Focus-Validation%20%26%20Governance-6D28D9)

CreditGuard is a single-maintainer educational research and engineering project using the UCI *Default of Credit Card Clients* dataset. It studies next-month credit-card default prediction, with emphasis on data quality, controlled model development, independent assessment methods, conceptual challenge, subgroup diagnostics, findings management and conservative model-use decisions.

The project is designed to make evidence, uncertainty and limitations inspectable. It is not a production lending system, a formal institutional validation function or a regulatory-compliance assessment. Separate validation code demonstrates methodological challenge; it does not create organizational independence in a single-maintainer project.

## At a glance

| Area | Integrated baseline |
|---|---|
| Source population | 30,000 historical observations from Taiwan (2005) |
| Scoring contract | 21 ordered predictors; ID is lineage-only; SEX and MARRIAGE are separate descriptive sidecars |
| Candidate family | Logistic Regression, Random Forest and XGBoost |
| Partition | 18,000 train / 6,000 validation / 6,000 reserved test |
| Development controls | Group-aware cross-validation, fold-local preprocessing and checksum-bound fitted artifacts |
| Validation | ROC-AUC, PR-AUC, Brier, log loss, bootstrap uncertainty and lineage/integrity checks |
| Challenge | Training-only ablation and sensitivity, grouped permutation, repayment-direction probes, partial dependence and a separate statsmodels comparator |
| Governance | Model card, inventory, findings/risk registers, lifecycle controls, change classification and use restrictions |
| Monitoring | Governed batch prototype with PSI, KS, Jensen–Shannon and simulated scenarios; no live production feed |

## Assessment workflow

The repository is organised around a traceable assessment lifecycle rather than a single training notebook.

~~~mermaid
flowchart TD
    A["UCI source data"] --> B["Data audit and quality controls"]
    B --> C["Canonical 21-feature contract"]
    C --> D["Duplicate-aware train / validation / reserved-test split"]
    D --> E["Candidate development"]
    E --> F["Frozen model artifacts and manifests"]
    D --> G["Train / validation sidecars"]
    F --> H["Separate validation implementation"]
    G --> H
    H --> I["Performance, uncertainty and conceptual challenge"]
    I --> J["Subgroup and stability diagnostics"]
    J --> K["Findings, risks and use restrictions"]
    K --> L["Approval-gated implementation and monitoring"]
~~~

This represents the integrated assessment design, not a claim that every stage runs end-to-end from one clean checkout. The current full DVC/Make clean-checkout integration is still under review in PR #63.

## Frozen validation snapshot — integrated 21-feature baseline

The following values are raw, uncalibrated predictions from the controlled three-candidate artifact on the 6,000-row validation partition. The 95% intervals use 1,000 duplicate-group bootstrap resamples with seed 42.

| Candidate | ROC-AUC | Group-bootstrap 95% CI | PR-AUC | Brier |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.7162 | 0.6979–0.7342 | 0.4976 | 0.1457 |
| Random Forest | 0.7836 | 0.7681–0.7982 | 0.5504 | 0.1345 |
| XGBoost | 0.7884 | 0.7732–0.8027 | 0.5567 | 0.1332 |

These are frozen historical metric calculations. A later corrected-artifact refresh verified prediction, label and split hashes; it did not recalculate the original metrics. The table is not a current-population performance claim or production ranking.

A registered comparison identifies Random Forest as a **development candidate**, because XGBoost's 0.00484 ROC-AUC advantage is within the 0.005 tolerance and the registered simplicity order favours Random Forest. This is not a production champion decision.

## Findings that materially limit interpretation

- **Generalisation:** Random Forest has a mean training-minus-held-out-CV ROC-AUC gap of 0.1422 over five folds; the cause is not established.
- **DQ-01:** 17 larger repeated-feature groups (55 rows) are concentrated in training; this is a representativeness concern, not observed cross-split duplicate leakage, and its metric impact is unmeasured.
- **Population:** the source is historical and geographically specific, with no suitable observation timestamp for out-of-time validation.
- **Subgroups:** analysis is descriptive; MARRIAGE category 3 has only 91 validation observations and subgroup uncertainty does not preserve duplicate clusters.
- **Missingness:** stress testing is blocked pending a defined and tested serving-side missing-value policy.
- **Final-test boundary:** no final-test outcomes or performance metrics have been used; historical metadata exposure means strict untouched-test attestation is still withheld pending reviewer sign-off and historical-copy disposition.
- **Reproducibility:** component workflows are not equivalent to a successful full clean-checkout data-to-report run.

## Model-use decision

**NOT APPROVED FOR REAL LENDING USE.**

The models are for education, method demonstrations and technical review only. There is no approved production champion, calibrator, operating threshold, risk band or lending-use decision. The final test remains reserved. A serving API or successful component workflow does not override this restriction.

## A separate research challenger — not part of the baseline

Draft PR #68 explores two engineered repayment-history summaries and compares a 23-input Logistic Regression challenger with the original 21-input Logistic Regression on the same validation partition. Its exact-head CI succeeded, but the PR remains a draft and is not integrated, independently approved or in the model inventory. Its results do not alter the frozen baseline table above. See the [review memorandum](https://github.com/sharanyasharma8/CreditGuard/blob/8f42201b1eaac7c7b734a26043bdcffd9307691c/reports/model_risk_review_brief.md#separate-experimental-23-feature-challenger-pr-68) for its separately labelled evidence and limitations.

## Documentation and evidence

| Start here | Contents |
|---|---|
| [Model-risk review memorandum](https://github.com/sharanyasharma8/CreditGuard/blob/8f42201b1eaac7c7b734a26043bdcffd9307691c/reports/model_risk_review_brief.md) | Executive conclusion, material findings, blockers and prioritized actions |
| [Technical defense](https://github.com/sharanyasharma8/CreditGuard/blob/8f42201b1eaac7c7b734a26043bdcffd9307691c/docs/CREDITGUARD_TECHNICAL_DEFENSE.md) | Reviewer questions and evidence-based answers |
| [Public guidance mapping](https://github.com/sharanyasharma8/CreditGuard/blob/8f42201b1eaac7c7b734a26043bdcffd9307691c/docs/PUBLIC_MODEL_RISK_GUIDANCE_MAPPING.md) | Current supervisory principles mapped to actual repository evidence |
| [Model-risk capability map](https://github.com/sharanyasharma8/CreditGuard/blob/8f42201b1eaac7c7b734a26043bdcffd9307691c/docs/MODEL_RISK_CAPABILITY_MAP.md) | Demonstrated capabilities and boundaries |
| [Model card](https://github.com/sharanyasharma8/CreditGuard/blob/8f42201b1eaac7c7b734a26043bdcffd9307691c/docs/model_card.md) · [Model inventory](https://github.com/sharanyasharma8/CreditGuard/blob/8f42201b1eaac7c7b734a26043bdcffd9307691c/docs/model_inventory.yaml) | Intended use, baseline inputs, artifacts and candidate status |
| [Findings register](https://github.com/sharanyasharma8/CreditGuard/blob/8f42201b1eaac7c7b734a26043bdcffd9307691c/docs/findings_register.csv) · [Risk register](https://github.com/sharanyasharma8/CreditGuard/blob/8f42201b1eaac7c7b734a26043bdcffd9307691c/docs/risk_register.csv) | Evidence-linked issues, controls and residual risks |
| [Validation report](reports/validation_report.md) · [Methodology](https://github.com/sharanyasharma8/CreditGuard/blob/8f42201b1eaac7c7b734a26043bdcffd9307691c/docs/VALIDATION_METHODOLOGY.md) | Frozen evidence and assessment design |
| [Lifecycle governance](https://github.com/sharanyasharma8/CreditGuard/blob/8f42201b1eaac7c7b734a26043bdcffd9307691c/docs/model_lifecycle_governance.md) · [Change control](https://github.com/sharanyasharma8/CreditGuard/blob/8f42201b1eaac7c7b734a26043bdcffd9307691c/docs/model_change_control.md) | Lifecycle gates, change classes and revalidation |
| [Monitoring standard](https://github.com/sharanyasharma8/CreditGuard/blob/8f42201b1eaac7c7b734a26043bdcffd9307691c/docs/monitoring_and_escalation_standard.md) · [Monitoring plan](https://github.com/sharanyasharma8/CreditGuard/blob/8f42201b1eaac7c7b734a26043bdcffd9307691c/docs/monitoring_plan.md) | Indicators, provisional limits and escalation |
| [Reusable governance templates](https://github.com/sharanyasharma8/CreditGuard/blob/8f42201b1eaac7c7b734a26043bdcffd9307691c/docs/governance_templates/README.md) | Change, review, validation, exception, restriction and retirement records |
| [Documentation QA report](https://github.com/sharanyasharma8/CreditGuard/blob/8f42201b1eaac7c7b734a26043bdcffd9307691c/docs/REVIEW_DOCUMENTATION_QA.md) | Link, evidence and consistency checks |
| [Research references](docs/RESEARCH_REFERENCES.md) | Selected papers and the exact methods they inform |

## Selected research informing the assessment

- [Yeh and Lien (2009)](https://doi.org/10.1016/j.eswa.2007.12.020) provides the original credit-default dataset and probability-of-default comparison context used to frame the source and target.
- [Niculescu-Mizil and Caruana (2005)](https://doi.org/10.1145/1102351.1102430) informs the distinction between ranking quality and probability calibration; CreditGuard's baseline outputs remain uncalibrated.
- [Kozodoi, Jacob and Lessmann (2022)](https://doi.org/10.1016/j.ejor.2021.06.023) informs the use of subgroup fairness diagnostics and the need to consider trade-offs in credit-scoring decisions.
- [Fuster et al. (2022)](https://doi.org/10.1111/jofi.13090) motivates scrutiny of distributional impacts when more flexible machine-learning models are used in credit markets.
- [Rabanser, Günnemann and Lipton (2019)](https://papers.neurips.cc/paper_files/paper/2019/file/846c260d715e5b854ffad5f70a516c88-Paper.pdf) informs the monitoring focus on dataset shift and complementary distribution diagnostics.

External papers provide methodological context only. Their results are not evidence of CreditGuard's own model performance, fairness, generalisation or suitability; the project implements only the methods explicitly listed in its code and reports.

## Reproducibility and branch status

The release/creditguard-integrated branch is the fuller implementation baseline. The default main branch and release branch are separate snapshots; use the release implementation and documentation links to inspect the current evidence.

As checked on **1 December 2026**:
- PR #67 carries this consolidated reviewer package for the release documentation branch.
- PR #66 mirrors the public README research section on the main-branch README.
- PR #65 has been closed as superseded after its lifecycle standards and six templates were ported into PR #67.
- PR #63 remains open at current head `fd14b75893bbeee2464accd37d616a95333d98a8` (repository snapshot: 1 December 2026, 16:10:45 UTC). At that exact head, model training [46688032287](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032287), monitoring simulations [46688032400](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032400), independent validation [46688032279](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032279), DQ/missingness [46688032425](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032425), candidate/fairness diagnostics [46688032679](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032679) and serving API validation [46688032307](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032307) passed. Sidecar/conceptual-challenge run [46688032384](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032384) remains in progress at its conceptual-soundness/explainability step. CreditGuard CI [46688032389](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032389) is also in progress: its reproducibility/tests/data-evidence job passed, while the separate clean-checkout data-to-report job is still running. Full end-to-end acceptance remains pending; component passes do not establish a successful clean-checkout run.
- PR #68 is a draft research branch. It must not be treated as integrated into the canonical 21-feature baseline.

For local development on Python 3.11:

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
make check
~~~

The make check target is a development check, not a substitute for the full data-to-report integration workflow.

---

CreditGuard makes its evidence inspectable and its limitations visible. A passing test, high validation score or completed report does not by itself establish that a model is suitable for lending use.
