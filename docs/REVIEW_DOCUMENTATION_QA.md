# Reviewer documentation QA report

**QA date:** 1 December 2026  
**Release documentation branch:** `docs/portfolio-documentation-refresh`  
**Main README branch:** `docs/portfolio-readme-refresh-main`  
**Reviewed implementation baseline:** `release/creditguard-integrated` at `148928a3e38ebf7b5ca73a3399b589fcf6f1effc`  
**Reviewer PRs:** #67 (release documentation) and #66 (main README mirror)  
**Repository-state snapshot:** 1 December 2026, 16:25 UTC. PR state rows record the immediately reviewed heads and checks; later QA-only/permalink commits are tracked by the live PRs and the final integration report.

## 1. Scope and limits

This report records documentation, navigation, citation and evidence-boundary checks for the consolidated reviewer package. It is not a model validation opinion, regulatory-compliance assessment, certification, or approval decision.

## 2. Branch and pull-request state at QA

| Workstream | State | Interpretation |
|---|---|---|
| PR #65 — lifecycle governance | **Closed as superseded**, not merged | The three lifecycle standards and six reusable templates were ported into PR #67. The separate integration route is closed to avoid competing documentation branches. |
| PR #67 — release documentation | **Open**, base `release/creditguard-integrated`; reviewed snapshot head `c872c912ac44332520ec53b798916b7d16af2599` | Consolidated reviewer package; 25 changed files. The most recently fully checked content head `07cafa03fb7c31a68b68e0ad4a4282a94814f975` passed CI 46687849613 and independent validation 46687849589. The subsequent QA-only refresh was checked by CI 46691075239 and independent-validation 46691075309 (both in progress at this snapshot). |
| PR #66 — main README | **Open**, base `main`; reviewed snapshot head `e77f0310aada6c47451ba29f52ac751d833c6f38` | README and research-reference mirror; 2 changed files. CI 46690237321 passed on that snapshot; the later immutable-permalink refresh triggered CI 46691079812 (in progress at this snapshot). |
| PR #63 — clean-checkout pipeline | **Open**, current head `fd14b75893bbeee2464accd37d616a95333d98a8` (snapshot 1 December 2026, 16:10:45 UTC) | Six component workflows passed: training, monitoring, independent validation, DQ/missingness, candidate/fairness and serving. Sidecar/conceptual challenge run 46688032384 is in progress. CI run 46688032389 passed its reproducibility/tests/data-evidence job; its separate clean-checkout data-to-report job is still running. End-to-end acceptance remains pending. |
| PR #68 — feature-engineering challenger | **Draft, open, unmerged**, head `a4a3598ce76ec7fa33d39ccddd64c6a4351795c9` | 23-feature Logistic Regression experiment only. Exact-head CI run 46667291712 succeeded, but the experiment is not integrated into the canonical baseline. |

### Follow-up pipeline status check (1 December 2026)

Latest PR #63 status after the 1 December 2026 update: PR #63 remains open at current head `fd14b75893bbeee2464accd37d616a95333d98a8` (repository snapshot: 1 December 2026, 16:10:45 UTC). At that exact head, model training [46688032287](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032287), monitoring simulations [46688032400](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032400), independent validation [46688032279](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032279), DQ/missingness [46688032425](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032425), candidate/fairness diagnostics [46688032679](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032679) and serving API validation [46688032307](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032307) passed. Sidecar/conceptual-challenge run [46688032384](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032384) remains in progress at its conceptual-soundness/explainability step. CreditGuard CI [46688032389](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46688032389) is also in progress: its reproducibility/tests/data-evidence job passed, while the separate clean-checkout data-to-report job is still running. Full end-to-end acceptance remains pending; component passes do not establish a successful clean-checkout run.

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
- **Main README branch:** 2 branch-local relative references resolved; 19 cross-branch links (18 unique documentation paths) are pinned to one immutable commit permalink, and all 18 targets were fetched successfully from that same revision. The reviewer-memorandum link therefore does not depend on the documentation branch name remaining available.
- Directory links were checked against their README index where applicable.
- The README's local relative references remain branch-sensitive. Cross-branch documentation permalinks are immutable; recheck them if their source paths or pinned revision are intentionally changed.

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

The linked GitHub PR references #11, #48 and #58 were confirmed as merged into `release/creditguard-integrated`; PR #63 remains open, PR #65 was closed as superseded, and PR #68 remains a draft. The predecessor PR #63 failures at older commits are retained as historical context only. At the latest check, PRs #66 and #67 remained open and unmerged. Current PR #63 component and exact-head CI results are recorded in Section 2.1 above.

## 8. Runtime and test scope

The documentation changes did not modify model code, metrics, validation outputs or model-use decisions. PR #66 CI run [46690237321](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46690237321) passed on the reviewed README snapshot `e77f0310aada6c47451ba29f52ac751d833c6f38`; its later immutable-permalink refresh CI [46691079812](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46691079812) was in progress. For PR #67, the previously fully checked documentation head `07cafa03fb7c31a68b68e0ad4a4282a94814f975` passed CI run [46687849613](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46687849613) and independent-validation run [46687849589](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46687849589). The subsequent QA refresh CI [46691075239](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46691075239) and independent-validation run [46691075309](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46691075309) were in progress. PR #63's current exact-head CI 46688032389 passed its first job while the clean-checkout job remained in progress; sidecar/conceptual-challenge run 46688032384 was also in progress. PR #68's successful workflow remains evidence for that separate experimental branch only.

## 9. Remaining limitations

- PRs #66 and #67 remain open and unmerged.
- PR #63's latest exact-head checks are not all complete: six component workflows passed; the sidecar/conceptual-challenge workflow and clean-checkout data-to-report job remain in progress. Verify exact-head completion and inspect provenance/report artifacts and hashes before claiming full reproducibility.
- PR #68 requires review and a separate change/revalidation decision before its features could enter the canonical baseline.
- Historical MR-11 copies and independent untouched-test sign-off remain unresolved.
- Missing-value behavior, DQ-01 impact, the Random Forest generalisation gap, historical-population limitations, subgroup uncertainty and approval gates remain open as described in the review memorandum and registers.

**QA disposition:** reviewer documentation is internally prepared for review on its feature branches. Release integration, full-pipeline reproducibility and any change in model-use status remain separate, outstanding decisions.
