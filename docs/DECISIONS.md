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
| D-013 | Platt scaling operates on logits of clipped raw probabilities; isotonic regression operates on clipped raw probabilities | Confirmed for Account 4 implementation | Both methods use the same probability source with explicit score representations | If Account 3 supplies decision scores rather than probabilities |
| D-014 | Compare calibration methods using stratified out-of-fold validation predictions; select automatically only when log loss and Brier have the same unique winner | Confirmed for Account 4 implementation | Avoid in-sample optimism and do not invent a metric tie-break | Owner-approved policy change |
| D-015 | Equal minimum expected threshold cost is resolved by selecting the threshold closest to 0.5, then the higher threshold | Confirmed for Account 4 implementation | Deterministic tie handling while preserving the configured 5:1 FN/FP ratio | Owner changes cost policy |

Do not change registered evaluation criteria after viewing test results.
| D-016 | Raw/no-calibration eligibility versus mandatory improvement over raw on both log loss and Brier | Open — owner decision required | The registered selection rules do not state whether raw is an eligible final method or merely a benchmark. The two interpretations have different release consequences; see docs/CALIBRATION_METHOD_POLICY_DECISION.md. | Before any real calibration run |
