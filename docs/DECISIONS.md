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

Record previous decision, new decision, reason, evidence, affected files and date for each decision change. Never change registered evaluation criteria after viewing test results.

| D-016 | Platt scaling operates on logits of clipped raw probabilities; isotonic regression operates on clipped raw probabilities | Confirmed for Account 2 calibration implementation | Both methods use the same probability source with explicit score representations | If the training producer supplies decision scores rather than probabilities |
| D-017 | Compare calibration methods using group-aware out-of-fold validation predictions; automatic selection requires log loss and Brier score to share the same unique winner | Confirmed for Account 2 calibration implementation | Avoid in-sample optimism and do not invent a metric tie-break | Owner-approved policy change |
| D-018 | Equal minimum expected threshold cost is resolved by selecting the threshold closest to 0.5, then the higher threshold | Confirmed for Account 2 calibration implementation | Deterministic tie handling while preserving the configured FN=5, FP=1 ratio | Owner changes the registered cost policy |
| D-019 | Raw/no-calibration eligibility versus mandatory improvement over raw on both log loss and Brier | Open — owner decision required | The registered rules do not state whether raw is an eligible final method or merely a benchmark; the interpretations have different release consequences. See `docs/CALIBRATION_METHOD_POLICY_DECISION.md`. | Before any real calibration run |

Do not change registered evaluation criteria after viewing test results.
