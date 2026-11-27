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
| D-013 | Retain exact duplicate rows but assign each duplicate group to one split; do not automatically drop rows | Confirmed | Preserves source observations while preventing identical records from appearing across train/validation/test; duplicate definition matches the source audit (all columns except ID, including target) | A duplicate group prevents class representation in every split or materially distorts split shares; halt and request owner review |
| D-014 | Preserve PAY status values -2, -1 and 0 unchanged as ordinal status codes; do not infer month counts or assign unsupported semantics | Confirmed | The specification requires explicit handling and records undocumented status meanings as assumptions; original values remain observable for later challenge | Authoritative source clarification or documented change to modelling treatment |

Record previous decision, new decision, reason, evidence, affected files and date for each decision change. Never change registered evaluation criteria after viewing test results.
