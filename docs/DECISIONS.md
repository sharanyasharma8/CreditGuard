# CreditGuard Architecture and Method Decisions

| ID | Decision | Status | Rationale | Review trigger |
|---|---|---|---|---|
| D-001 | Python 3.11 target | Confirmed | Production specification | Dependency incompatibility |
| D-002 | Logistic Regression, Random Forest and XGBoost candidates | Confirmed | Production specification | Scope change |
| D-003 | Validation package must not import development package | Confirmed | Independence requirement | Architecture review |
| D-004 | Stratified 60/20/20 split, seed 42 | Confirmed | Data specification | Data feasibility |
| D-005 | Fit preprocessing on training data only | Confirmed | Leakage prevention | Pipeline change |
| D-006 | Exclude ID, SEX and MARRIAGE from features; retain SEX/MARRIAGE separately for subgroup analysis | Confirmed | Dataset specification | Feature-policy change |
| D-007 | Retain AGE and EDUCATION and perform the specified ablation | Confirmed | Dataset specification | Feature-policy change |
| D-008 | Use train/validation for development; test once for final assessment | Confirmed | Model-development specification | Evaluation design change |
| D-009 | Pin dependencies only after clean install and successful checks | Confirmed | Reproducibility | First successful environment build |
| D-010 | Hosting provider not fixed | Open | Cloud Run preferred; Render fallback; check current account/pricing | Before deployment |
| D-011 | Regulatory citations require primary-source verification | Open | Avoid incorrect/outdated citations | Before report publication |
| D-012 | Prefer simplest model within 0.005 validation ROC-AUC of best, subject to validation calibration slope 0.9–1.1; simplicity order LR, RF, XGBoost | Confirmed | Pre-registered selection rule from production specification; recorded before any model comparison or test evaluation | Model-development methodology change; never change after test results are viewed |
| D-013 | Retain every row and keep each identical processed model-feature group within one outer split, including groups with conflicting target labels | Confirmed | Group identity uses the final 21 processed model features only; ID, target, SEX and MARRIAGE are excluded. Conflicting outcomes are retained and counted, never collapsed or dropped. | A group makes class representation impossible or materially compromises split balance; report the measured deviation |
| D-014 | Preserve PAY status values -2, -1 and 0 unchanged as ordinal status codes; do not infer month counts or assign unsupported semantics | Confirmed | The specification requires explicit handling and records undocumented status meanings as assumptions; original values remain observable for later challenge | Authoritative source clarification or documented change to modelling treatment |
| D-015 | Allocate repeated processed-feature groups as a stratified subset, then use singleton rows to fill the full-dataset class targets | Confirmed | Mixed-label groups and repeated single-label groups are assigned intact against the repeated subset's own per-class 60/20/20 targets. Singleton rows then fill overall per-class targets. No duplicate-count target or named-split placement rule is imposed. Seven-seed diagnostics record allocation counts and membership hashes. | Material split-rate deviation, group-integrity failure or material instability across seeds |


| D-016 | Real calibration requires a verifier-issued capability bound to a signed training handoff, trusted Ed25519 key and source-pinned trust-store digest; public raw-data and persistence APIs must fail closed | Confirmed | Prevents direct calls, caller-supplied approval flags and unsigned artifacts from authorizing real calibration. The checked-in trust store remains empty; this is an implementation invariant, not a real calibration approval. | Any change to the verifier, trust root, handoff schema, protected workflow or calibration data boundary |

Record previous decision, new decision, reason, evidence, affected files and date for each decision change. Never change registered evaluation criteria after viewing test results.
