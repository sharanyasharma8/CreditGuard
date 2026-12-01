# Reviewer documentation QA report

**QA date:** 1 December 2026  
**Release documentation branch:** `docs/portfolio-documentation-refresh`  
**Main README branch:** `docs/portfolio-readme-refresh-main`  
**Reviewed implementation baseline:** `release/creditguard-integrated` at `148928a3e38ebf7b5ca73a3399b589fcf6f1effc`  
**Reviewer PRs:** #67 (release documentation) and #66 (main README mirror)

## 1. Scope and limits

This report records documentation, navigation, citation and evidence-boundary checks for the consolidated reviewer package. It is not a model validation opinion, regulatory-compliance assessment, certification, or approval decision.

## 2. Branch and pull-request state at QA

| Workstream | State | Interpretation |
|---|---|---|
| PR #65 — lifecycle governance | **Closed as superseded**, not merged | The three lifecycle standards and six reusable templates were ported into PR #67. The separate integration route is closed to avoid competing documentation branches. |
| PR #67 — release documentation | **Open**, base `release/creditguard-integrated`; current branch head recorded by PR #67 | Consolidated reviewer package; 25 changed files; no release integration until the PR is merged. |
| PR #66 — main README | **Open**, base `main`; head `f0b779b9c193d42ae702f2fdb35b2ccecd54bab8` | README and research-reference mirror; 2 changed files. Not yet merged. |
| PR #63 — clean-checkout pipeline | **Open**, current head `a5b23be8ab32bd584585bd61f5489f81a1139f10` (snapshot 1 December 2026, 15:42:48 UTC) | Model training and monitoring passed; independent validation, sidecar, candidate/fairness, DQ/missingness and serving checks are in progress. CreditGuard CI run 46682393838 is skipped; no combined commit status or full clean-checkout pass is present. |
| PR #68 — feature-engineering challenger | **Draft, open, unmerged**, head `a4a3598ce76ec7fa33d39ccddd64c6a4351795c9` | 23-feature Logistic Regression experiment only. Exact-head CI run 46667291712 succeeded, but the experiment is not integrated into the canonical baseline. |

### Follow-up pipeline status check (1 December 2026)

After the documentation QA snapshot, the current PR #63 head remained `a5b23be8ab32bd584585bd61f5489f81a1139f10`. On that exact head, model training (run 46682393596), monitoring simulations (46682393815), independent validation (46682393757), candidate/fairness diagnostics (46682393937), DQ/missingness (46682393783) and serving API validation (46682393663) completed successfully. The independent train-validation sidecar assessment (46682393751) remained in progress at the latest check. CreditGuard CI (46682393838) was skipped. No successful end-to-end clean-checkout data-to-report result or combined commit status is established; PR #63 remains unverified for full integration.

## 3. Baseline and experiment consistency

| Check | Verified interpretation |
|---|---|
| Canonical scoring contract | **21 predictive features** in the integrated baseline. |
| Integrated candidate set | Three fitted candidates: Logistic Regression, Random Forest and XGBoost. |
| Candidate disposition | Random Forest is only a **development candidate**, not a production champion. |
| 23-feature experiment | PR #68 adds two documented repayment-history summaries to a Logistic Regression challenger. It remains separate draft research, not a fourth integrated candidate or a changed model inventory baseline. |
| Statsmodels comparator | The earlier training-only statsmodels Logistic Regression comparator is a separate conceptual-challenge exercise; it is not the PR #68 23-feature experiment. |
| Frozen baseline metrics | Historical raw-validation calculations. The later artifact refresh checked prediction, label and split hashes but did not recalculate the original metrics. |
| Calibration and decisions | No approved calibrator, operating threshold, risk band or lending-use decision. |
| Final-test boundary | No final-test performance results are claimed. MR-11 strict untouched-test attestation remains withheld. |
| Monitoring | Local/CI monitoring prototype and deterministic simulations only; no live telemetry or empirically supported production alert limits. |

The PR #68 result deltas are reported only in the separate experimental subsection of the reviewer memorandum and in clearly labelled notes in the technical defense, capability map, model card and inventory. They are not substituted into the frozen 21-feature baseline table.

## 4. Relative-link checks

- **Release branch:** 103 relative Markdown link targets across the README, reviewer materials, lifecycle/change/monitoring standards and templates resolved against the branch tree; no missing target was found.
- **Main README branch:** 2 branch-local relative references resolved; 19 links to the release documentation branch resolved against that branch tree. The README points its reviewer-memorandum link to the release documentation branch rather than to a file absent from `main`.
- Directory links were checked against their README index where applicable.
- Link checks are branch-sensitive while PRs #66 and #67 remain open. Re-run after any file rename or branch integration.

## 5. YAML and CSV checks

- `docs/model_inventory.yaml`: structural inspection confirmed 12 top-level keys, consistent two-space indentation, three model IDs, the 21-feature canonical contract, explicit no-lending-approval flags on all three candidates, and a separate 23-feature research-experiment record with `production_candidate: false`.
- `docs/findings_register.csv`: 14 data rows plus header; 8 columns consistently; quoted fields closed.
- `docs/risk_register.csv`: 10 data rows plus header; 11 columns consistently; quoted fields closed.

The YAML was reviewed structurally from the committed text; a separate parser execution is not claimed. No inventory values or model records were changed.

## 6. Public sources and bibliography

The 17 April 2026 Federal Reserve letter, interagency guidance and OCC Bulletin 2026-13 were checked against their original regulator pages. The package correctly records that SR 26-2 supersedes SR 11-7 and SR 21-8, that the revised guidance is risk-based and non-prescriptive, and that generative and agentic AI models are outside its scope. The OCC page also records the rescissions and scope qualifications described in the mapping.

The five requested research entries were cross-checked against publisher or proceedings metadata for author names, titles, venue, year and page range:
- Yeh and Lien (2009), *Expert Systems with Applications* 36(2), 2473–2480, DOI 10.1016/j.eswa.2007.12.020.
- Niculescu-Mizil and Caruana (2005), ICML 2005, 625–632, DOI 10.1145/1102351.1102430.
- Kozodoi, Jacob and Lessmann (2022), *European Journal of Operational Research* 297(3), 1083–1094, DOI 10.1016/j.ejor.2021.06.023.
- Fuster et al. (2022), *The Journal of Finance* 77(1), 5–47, DOI 10.1111/jofi.13090.
- Rabanser, Günnemann and Lipton (2019), NeurIPS 32.

The Rabanser PDF, Fuster publisher page, Federal Reserve SR 26-2 page, revised interagency guidance, OCC Bulletin 2026-13, OCC Bulletin 2025-26, CFPB Regulation B sections and Federal Reserve supervisory manual PDF opened directly. The DOI resolver requests for the Yeh/Lien and Kozodoi papers redirected to publisher pages that the browser could not retrieve; the Niculescu-Mizil/Caruana DOI page returned access denied. Their metadata were nevertheless confirmed against publisher-indexed or proceedings records. The FDIC announcement page returned 403 to direct browsing; its issuance date and title were cross-checked in the regulator-indexed result. The DOI strings are retained exactly as requested.

Each paper's project connection is explicitly bounded. External papers are methodological context, not evidence of CreditGuard performance, fairness, calibration, shift robustness or suitability. The bibliography does not attribute unimplemented methods to the project.

## 7. Public-language and evidence-boundary checks

The 16 core reviewer Markdown documents and 7 governance-template Markdown files were scanned for organization-specific, recruitment-oriented, account-specific and unauthorised attribution language. No such prohibited wording was found after the QA wording was corrected.

The public narrative does not claim external collaboration, organizationally independent validation, regulatory compliance, committee approval or approval signatures. It preserves the single-maintainer separation-of-duties limitation and the model-use restriction.

No model code, training metrics, validation outputs, artifacts, reserved-test data or model-use decisions were changed by these documentation commits.

### 6.1 Repository and workflow references

The linked GitHub PR references #11, #48 and #58 were confirmed as merged into `release/creditguard-integrated`; PR #63 was confirmed open and PR #68 open as a draft. Referenced GitHub Actions run URLs were resolved through the repository API. The previous PR #63 predecessor runs at commit `f41e695695cd13a1fde58aaa748cd010011b6939` were checked: model-training run 46281094702, independent-validation run 46281094557 and sidecar run 46281094493 completed successfully; CreditGuard CI run 46281094581 failed in the Ruff/scoped-typing/full-unit-suite step, and its clean-checkout data-to-report job was skipped. All four belonged to that predecessor revision, not the current PR #63 head. At the earlier QA point, PR #63 was at head `d1c265bad72ddbda229c24f9676abbe1863e2f1b`; the checks in the preceding sentence are historical evidence for that earlier revision only. The branch subsequently advanced to `a5b23be8ab32bd584585bd61f5489f81a1139f10`; the follow-up exact-head status is recorded in Section 2.1 above.

## 8. Runtime and test scope

No model, data, or runtime test suite was run for PRs #66/#67 because the changes are documentation-only. The successful PR #68 workflow is cited only as evidence for that separate experimental branch; it is not a release-baseline test result. PR #63 has no exact-current-head workflow result in the inspected record, so no full clean-checkout pass is claimed.

## 9. Remaining limitations

- PRs #66 and #67 remain open and unmerged.
- PR #63 still requires exact-head CI and a successful fresh-checkout data-to-report run before full reproducibility can be claimed. The earlier predecessor head `f41e695695cd13a1fde58aaa748cd010011b6939` had a failed CreditGuard CI run (46281094581) at the Ruff/scoped-typing/full-unit-suite step; its clean-checkout job was skipped. Training, independent-validation and sidecar jobs succeeded on that predecessor revision only. Those runs do not verify the current head.
- PR #68 requires review and a separate change/revalidation decision before its features could enter the canonical baseline.
- Historical MR-11 copies and independent untouched-test sign-off remain unresolved.
- Missing-value behavior, DQ-01 impact, the Random Forest generalisation gap, historical-population limitations, subgroup uncertainty and approval gates remain open as described in the review memorandum and registers.

**QA disposition:** reviewer documentation is internally prepared for review on its feature branches. Release integration, full-pipeline reproducibility and any change in model-use status remain separate, outstanding decisions.
