# CreditGuard — System Architecture and Integration Boundaries

**Project:** Evidence-led credit-model risk assessment  
**Implementation baseline:** release/creditguard-integrated  
**Assessment snapshot:** 1 December 2026

## 1. Purpose

CreditGuard is an individually maintained educational portfolio project that demonstrates a controlled lifecycle for developing, challenging, assessing and governing credit-default prediction models.

Its emphasis is model-risk reasoning rather than deployment breadth: data integrity, model-development discipline, independent assessment, conceptual challenge, uncertainty, subgroup risk, traceable findings and conservative use decisions.

This is a single-maintainer case study, not an institutional second-line opinion, a formal regulatory validation or a production lending system. The architecture is designed to demonstrate independent challenge through separated responsibilities and evidence contracts; that separation should not be confused with external institutional independence.

## 2. End-to-end assessment architecture

The intended lifecycle is:

1. Acquire and audit the source dataset.
2. Prepare the canonical feature matrix and deterministic grouped partitions.
3. Develop candidate models using training-only fitting and group-aware cross-validation.
4. Export fitted model artifacts with manifests, environment information and source/split hashes.
5. Independently verify training/validation evidence and assess raw performance and uncertainty.
6. Challenge conceptual behaviour, feature dependence, subgroup patterns and bounded sensitivity.
7. Record findings, risks, limitations and model-use restrictions.
8. Apply approval-controlled calibration, threshold and final-test gates only when the required authority and evidence exist.
9. Serve only an approved, integrity-checked model bundle and monitor governed batches.

The diagram describes the target assessment lifecycle. It does not assert that every stage currently executes together from one clean checkout.

## 3. Component responsibilities

| Component | Main location | Responsibility |
|---|---|---|
| Shared contracts | src/common/ | Shared schemas, configuration, source-data checks and utilities |
| Data engineering | src/development/data.py, features.py, sidecars.py, dq01.py | Source acquisition/audit, documented transformation, feature contract, duplicate-aware splits and lineage |
| Model development | src/development/train.py and training scripts | Group-aware candidate training, fold-local preprocessing, model search and fitted artifact export |
| Independent validation | src/validation/ and validation scripts | Performance, calibration diagnostics, input/split integrity, uncertainty and independent evidence checks |
| Conceptual challenge | src/validation/challenge.py, explainability.py, sensitivity.py | Behavioural challenge, feature dependence, explanations and bounded robustness analysis |
| Candidate and fairness diagnostics | validation decision/fairness modules and associated reports | Registered development-candidate comparison and subgroup analysis |
| Calibration governance | src/development/calibrate.py and calibration contracts | Verifier-gated calibration, signed provenance, threshold policy and approval boundaries |
| Serving | src/serving/ and Docker/API files | Request validation, artifact integrity, fail-closed readiness and prediction metadata |
| Monitoring | src/monitoring/ and monitoring scripts | Governed reference/current batch checks and explicitly labelled simulations |
| Governance and reporting | model card, inventory, registers, reports and report-builder | Findings, risks, limitations, evidence traceability and model-use disposition |

## 4. Integrated implementation and open review

### Integrated into the release baseline

- Source acquisition, EDA, canonical 21-feature preparation, deterministic duplicate-aware partitions and train/validation sidecars.
- Three fitted candidate pipelines and portable model artifact contract.
- Core independent validation foundation and controlled train/validation evidence checks.
- Conceptual-soundness and effective-challenge diagnostics integrated through PR #58, including a separately scoped training-only statsmodels comparator and validation-only diagnostic analyses.
- Calibration authorization controls and fail-closed security boundaries.
- Serving API/Docker components and serving verification extensions.
- Governed monitoring input contract and simulated monitoring scenarios.
- Data-quality and missingness/input-quality assessment foundations.

### Under active review or integration

- **Candidate comparison and fairness diagnostics:** integrated through PR #48. Its registered comparison and validation-only subgroup diagnostics are development evidence; they do not declare a production champion, approve a threshold or certify fairness.
- **Conceptual challenge:** integrated through PR #58. Its evidence is exploratory and diagnostic, not causal, not a candidate-selection decision and not model approval. Exact-head artifact 15315963626 and workflow run 46275798494 document the challenge.
- **Clean-checkout orchestration and reporting:** PR #63 is open and carries the current DVC/Make integration proposal, including a validator self-scan repair and regression coverage described in its 1 December update. The exact-head CI and dedicated fresh-checkout data-to-report run must pass before these capabilities are described as integrated. The current release Makefile contains development checks; pipeline placeholder targets fail explicitly.
- **Earlier integration attempts:** PR #42 was closed unmerged after its clean-checkout attempt failed at `make train`; PR #63 is the current successor. PR #43's encoded report-builder payload was not adopted.

## 5. Evidence and data contracts

The model scoring matrix contains 21 ordered predictors. ID is retained for lineage only. SEX and MARRIAGE are retained in separate aligned sidecars for descriptive subgroup assessment and are excluded from predictive inputs.

The source is the UCI Default of Credit Card Clients dataset, comprising 30,000 historical Taiwan observations from 2005. The split is 60/20/20 (18,000/6,000/6,000) with configured seed 42. Processed-feature duplicate groups are kept within one partition, including groups with conflicting target labels.

Model manifests, split manifests and validation-sidecar manifests bind different evidence layers. Their hashes should retain their distinct meanings rather than being collapsed into an unexplained single provenance value.

The test partition remains reserved and was not evaluated. No row-level final-test records or performance metrics were used. A governance review found aggregate final-test outcome-summary metadata and test row identifiers in upstream split/data-quality exports; those fields were redacted from distributable evidence. The upstream exporter remediation is merged in PRs #51/#54. Release run 46275575811 regenerated the real-data split/EDA/sidecar outputs and passed JSON/CSV boundary scans; artifact 15316430427 was hash-verified and inspected. Strict untouched-test attestation remains withheld pending independent reviewer sign-off and disposition of historical downstream copies.

## 6. Independent validation boundary

The command scripts/run_validation.py is a read-only preflight. It checks available input lineage and artifact integrity; it is not the complete independent validation assessment.

The independent validation methods and reports provide broader train/validation diagnostics, but a reviewer should distinguish:
- integrity checks from model-performance assessment;
- historical raw metric calculations from later artifact-integrity refreshes;
- synthetic unit-test evidence from controlled real-data evidence;
- descriptive subgroup analysis from fairness certification;
- validation-only challenge from model approval.

The independent validation package uses separate validation code and does not import the development package. This supports methodological separation for the educational exercise; it does not create an actual institutional second line of defence.

## 7. Model-use controls and limitations

The current candidate predictions are raw and uncalibrated. The trusted approver key store is empty and no approved signed calibration handoff exists. No real calibrator, operating threshold, risk band or production champion has been approved.

Missingness stress is blocked pending the serving-owned missing-value policy. The final-test partition has not been evaluated. MR-11 remains open because aggregate final-test outcome-summary metadata and test row identifiers were present in upstream exports; the distributable copy is redacted, but the upstream exporters still require correction and independent verification. No serving approval, formal model-risk sign-off, regulatory approval or real-lending use is claimed.

The historical source does not support out-of-time validation. DQ-01 identifies concentration of larger repeated-feature groups in training; the practical metric impact has not been established. Random Forest has a material train/held-out-CV performance gap whose cause is unknown. Subgroup evidence is descriptive and small-sample/cluster uncertainty limitations remain.

## 8. Reproducibility status

Component workflows have demonstrated data acquisition, EDA, model training, clean-process artifact loading, independent train/validation assessment, serving and monitoring checks on their identified revisions.

The full clean-checkout lifecycle—acquisition, preparation, training, independent validation, conceptual challenge, candidate/fairness diagnostics and consolidated reporting—must pass in one fresh environment before the repository claims complete end-to-end reproducibility. Component-level successes do not establish this.

## 9. Primary documents

- README.md — portfolio overview and current evidence summary.
- docs/VALIDATION_METHODOLOGY.md — validation scope and methodology.
- docs/MODEL_ARTIFACT_PORTABILITY.md — fitted artifact and manifest contract.
- docs/DATA_PIPELINE_HANDOFF.md — data and split contract.
- docs/model_card.md — candidate model family, performance and limitations.
- docs/model_inventory.yaml — fitted candidate inventory.
- docs/findings_register.csv — evidence-linked findings and dispositions.
- docs/risk_register.csv — model-risk register.
- reports/validation_report.md — consolidated train/validation assessment.
- docs/RELEASE_READINESS_SCORECARD.md — current integration and verification status.

**Current disposition: NOT APPROVED FOR REAL LENDING USE.**


## 10. Documentation package and experiment boundaries (1 December 2026)

The reviewer-facing documentation workstream consolidates the lifecycle, change-control and monitoring standards with the model-risk review memorandum, technical defense, current public-guidance mapping, selected research references and reusable governance templates. The docs-only PR changes no model code or fitted artifacts.

The canonical integrated model interface remains **21 predictive features** across Logistic Regression, Random Forest and XGBoost. Draft PR #68 is a separate 23-feature Logistic Regression feature-engineering experiment. It retains the 21-feature comparator plus two engineered repayment summaries, has a successful exact-head CI run 46667291712 on commit a4a3598ce76ec7fa33d39ccddd64c6a4351795c9, but remains an open draft and is not integrated into the model inventory, canonical feature contract or candidate decision.

PR #63 remains open at current head `fd14b75893bbeee2464accd37d616a95333d98a8` (repository snapshot: 1 December 2026, 16:10:45 UTC). At that exact head, model training [46688032287](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032287), monitoring simulations [46688032400](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032400), independent validation [46688032279](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032279), DQ/missingness [46688032425](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032425), candidate/fairness diagnostics [46688032679](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032679) and serving API validation [46688032307](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032307) passed. Sidecar/conceptual-challenge run [46688032384](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032384) remains in progress at its conceptual-soundness/explainability step. CreditGuard CI [46688032389](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032389) is also in progress: its reproducibility/tests/data-evidence job passed, while the separate clean-checkout data-to-report job is still running. Full end-to-end acceptance remains pending; component passes do not establish a successful clean-checkout run. The full clean-checkout workflow remains **pending verification**.
