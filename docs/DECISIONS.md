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
| D-012 | Prefer simplest model within 0.005 validation ROC-AUC of best, subject to calibration slope 0.9–1.1 | Draft | Specification champion rule | Register before comparison |

| D-013 | XGBoost search requires an approved fold-local early-stopping design and explicit search distributions | Open | params.yaml only sets five folds, 40 iterations, scale_pos_weight: 1.0 and early_stopping: true; PDF page 9 names learning_rate, max_depth, n_estimators, subsample, colsample_bytree, min_child_weight and reg_lambda but supplies no candidate values or patience. The Account 3 assignment forbids passing the shared validation split to every CV fold. | Project owner specifies the seven search distributions, early-stopping patience and how each outer training fold is divided into fit/early-stop subsets. |
| D-014 | Duplicate-record handling and fold-level leakage must be resolved before final model metrics are accepted | Open | Account 1's merged handoff reports 35 extra rows (70 rows in duplicate groups) when comparing all fields except ID. Its handoff requires equivalent feature/target duplicates not to leak across outer splits. The required StratifiedKFold CV design may also place duplicates in separate folds. | Account 2 records an approved duplicate policy and split grouping; project owner confirms whether deduplication or group-aware CV is required while preserving the assignment's stratification requirement. |

Record previous decision, new decision, reason, evidence, affected files and date for each change. Never change registered evaluation criteria after viewing test results.
