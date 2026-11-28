# CreditGuard — Real-Data Training and Integration Supervisory Review

**Review date:** 28 November 2026  
**Repository:** `sharanyasharma8/CreditGuard`  
**Review branch:** `review/training-artifact-assessment`  
**Training PR:** [#5](https://github.com/sharanyasharma8/CreditGuard/pull/5)  
**Data preparation PR:** [#7](https://github.com/sharanyasharma8/CreditGuard/pull/7)  
**Calibration PR:** [#4](https://github.com/sharanyasharma8/CreditGuard/pull/4)  
**Independent validation PR:** [#11](https://github.com/sharanyasharma8/CreditGuard/pull/11)  
**Serving PR:** [#10](https://github.com/sharanyasharma8/CreditGuard/pull/10)  
**Monitoring PR:** [#12](https://github.com/sharanyasharma8/CreditGuard/pull/12)  
**Release engineering PR:** [#16](https://github.com/sharanyasharma8/CreditGuard/pull/16)

## Supervisory disposition

**HOLD** for real calibration, champion selection, final-test evaluation, real serving and release approval.

The corrected standalone model artifacts are verified for clean-process scoring and validation-prediction reproduction. The release branch is only partially integrated: data preparation and monitoring are present, while training, independent validation, calibration and serving remain placeholders or separate workstream implementations. The evidence below must not be interpreted as an integrated release.

The corrected controlled training run and its paired clean-environment verification are complete. The current model-development branch's core training implementation matches the exact source used by that training run. The frozen model bundle is suitable as evidence input for the documented independent train/validation assessment; this does not authorize calibration, model selection, final-test evaluation or serving.

All implementation workstreams remain separate open pull requests. Their successful specialist workflows do not establish that the full application is integrated or passes one release-level test suite.


## Integrated release branch status

The repository now has a partial branch, `release/creditguard-integrated`, at `718f91ac3dbbe47ed037655b33c904cd3e8485da`. PR #7 (data preparation), PR #12 (monitoring) and PR #13 (data-quality assessment) are merged into this branch. This is not a complete end-to-end product branch:

- `src/development/train.py` is still a placeholder; the current model training implementation and the controlled model-artifact evidence remain on open PR #5.
- `src/validation/performance.py` is still a placeholder; the independent-validation implementation remains on open PR #11.
- `src/development/calibrate.py` is still a placeholder; security-gated calibration code remains on open PR #4, with real calibration blocked.
- `src/serving/app.py` is still a placeholder; the API, Docker implementation and serving-to-monitoring integration tests remain on open PR #10. The latest serving validation run [46151334251](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46151334251) failed at Ruff before API/integration tests or Docker smoke could run. It reports duplicate definitions/imports in `src/serving/calibration.py` and an import-order issue in a test module.
- PR #16 now targets this release branch and contains the merged release CI plus environment/dependency reproducibility changes; its current run is addressed separately in the release scorecard.

The default `main` branch remains a scaffold/acquisition baseline. The existence of a partial integration branch does not mean the full application is integrated or release-verified.

## 1. Corrected controlled training artifact

The designated controlled run is **46134589735**:

| Identity | Verified value |
|---|---|
| Workflow | [Real-data model training — run 46134589735](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46134589735) |
| Result | Success |
| Artifact name | `creditguard-real-data-model-training` |
| Artifact ID | `15260620104` |
| GitHub artifact SHA256 | `8c55a6120edb20ba06135f20638a72c38d00097556d7d33601daa3e2d4074449` |
| Model-development source revision | `db0e12a2dc0d18d7a3befe2028992bbcc001ecd5` |
| Data-preparation source revision | `28c066294de346c32a53f8ac425fa7f2159f3d7d` |
| Local integration commit in candidate manifests | `c79791388979f8f40d2722ea1ceb697cca012278` |
| Dataset | UCI Default of Credit Card Clients; 30,000 rows |
| Split | 18,000 train / 6,000 validation / 6,000 test |
| Seed / CV | 42 / five group-aware folds |

The downloaded artifact archive's SHA256 was independently recomputed and matched the GitHub artifact digest. Candidate model and manifest hashes, training provenance, source dataset/split hashes, validation labels, predictions and data manifests were checked against the archive. The validation prediction Parquet contains 6,000 raw, uncalibrated probabilities per candidate.

### Source revision reconciliation

The three hashes represent different roles and must not be conflated:

- `c79791388979f8f40d2722ea1ceb697cca012278` is the **local integration commit** written to each model manifest's `source_git_commit`.
- `db0e12a2dc0d18d7a3befe2028992bbcc001ecd5` is the **model-development branch source revision** used for the controlled run.
- `28c066294de346c32a53f8ac425fa7f2159f3d7d` is the **data-engineering branch revision** used in that local integration.

The calibration handoff contract maps `training_commit_sha` to the local integration commit and retains `training_source_revision` separately. The project owner confirmed this three-way mapping in PR #5 comment [7238756487](https://github.com/sharanyasharma8/CreditGuard/pull/5#issuecomment-7238756487). The data revision remains a separate provenance field.

For current-branch continuity, the core model files on current PR #5 head `1c7a62aa23eab9ecf7390b6743eb0f9707f0d7a1` were compared with the pinned training source `db0e12a...`. Blob identities match for:

- `src/development/train.py`
- `scripts/train_models.py`
- `params.yaml`

This establishes no model-training implementation drift in those files between the controlled run and current PR #5 head. It is not a statement that all repository files or workstreams are integrated.

## 2. Clean-environment artifact verification

The paired verifier is **46135028121**:

| Identity | Verified value |
|---|---|
| Workflow | [Clean-load verification — run 46135028121](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46135028121) |
| Result | Success; report status `verified` |
| Artifact name | `creditguard-clean-load-verification` |
| Artifact ID | `15260038480` |
| GitHub artifact SHA256 | `0a85e55c22e656149c997f83fb572b0d88a5d3ec374316d1b7704cebe9c5d52e` |

The verification report records:

- All three saved artifacts loaded in clean isolated scoring processes.
- All 6,000 saved validation predictions per candidate were reproduced.
- The saved artifact format is a fitted `sklearn.pipeline.Pipeline` with preprocessing and model steps.
- The canonical 21-feature order and input shape were checked.
- Scoring output shape, finite probabilities and probability bounds were checked.
- The isolated scoring subprocess blocked imports from `development` / `src.development`.
- No calibration, champion selection, or test-label/test-metric access occurred in this verifier.

**Scope nuance:** the parent verifier reconstructs the split using the development data package. The no-development-import result applies to the isolated model-scoring subprocess, not to the complete parent verifier process.

### Candidate artifact identities

| Candidate | Model SHA256 | Manifest SHA256 |
|---|---|---|
| Logistic Regression | `aeed79ba3d1c6683494fcab68e4b83781b1669d13f194eaed6000205c0b6d9cd` | `f08e8af804b1b5b7750f69dabe8a81eaa645c99f71e49a9332d4526affbf2538` |
| Random Forest | `cc480384984b7ae739e1763260eeea3056bbdcf7a61a7dac45ff97eaff0eff82` | `38f465197395fd74ea65bc96fc11062eda90175a9ca1c1efff92c35f961912f8` |
| XGBoost | `448033486bc968cd60498acad9002e3db6be9ba30c6efa771734fed65f3e0b7e` | `79437d2c3be214879b28454f599b2a142c109aec02dd539cde38fa24d533d0dc` |

The manifests identify a fitted scikit-learn pipeline with steps `preprocessor` and `model`, and the same canonical 21-feature contract. These results resolve the earlier XGBoost export concern for this exact controlled bundle: its isolated scoring process did not require importing the development package. They do not yet prove the real artifact bundle can pass the separate serving loader plus approved calibration contract.

## 3. MLflow portability: database versus artifact store

The training archive includes `mlflow.db` (SHA256 `1cd6df2d58fa6f7dd95c6ffcc1f6c3a3a5c3f7b4b0dbd0ca27d4dfc1f7fbe892`). The archive also includes standalone model joblibs, manifests, CV results, logs, provenance and validation sidecars.

However, the database's MLflow run records refer to runner-local artifact URIs under paths such as:

`/home/runner/work/CreditGuard/CreditGuard/mlruns/.../artifacts`

The submitted bundle does not contain the referenced `mlruns/` or `mlartifacts/` directories. The training provenance records `artifact_directory: "mlartifacts/"`, which does not match the artifact paths stored in the SQLite run records.

Therefore:

- **Verified:** standalone candidate `.joblib` files can be deserialized and scored in clean isolated processes, and reproduce the saved validation probabilities.
- **Included:** the MLflow SQLite tracking database is present and hash-verified.
- **Not verified:** full MLflow run replay, model registry reconstruction or artifact-store portability from the database alone. The database references artifact directories that are not packaged at those referenced locations.

This is a reproducibility/packaging limitation, not evidence that the standalone joblib artifacts are corrupt. A future packaging correction should either include the complete referenced artifact-store tree with portable relative URIs, or document a self-contained export without representing the SQLite database as a replayable tracking bundle.

## 4. Latest data-sidecar evidence

Data-engineering artifact:

- Workflow: [run 46137103698](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46137103698)
- Artifact: `creditguard-data-eda`, ID `15260436543`
- Source revision: `59030e946ec74b5ddda1934f07c44ea5c15f1b41`
- Archive SHA256: `88418c12ac615f6e4b5a24ec8bb4c6f6d94beb63696322c1b9894641eeebf2f3`

The artifact includes a manifest-backed set of eight train/validation sidecar files: model features, labels, SEX/MARRIAGE attributes and duplicate-group IDs for the training and validation partitions. The independent reader verifies file hashes, row counts, unique row keys, exact feature order, split membership and group alignment. The export contains 18,000 training and 6,000 validation records and does not include test sidecar files.

The current data-engineering PR #7 head `43f4895873ca1b6ca95ab47284f4bdd6e82267a7` has a successful CI run [46147611839](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46147611839), including split preparation and sidecar/DQ-01 export. The independently reviewed sidecar bundle above retains its own exact source revision and digest; it must not be relabelled as if it was produced by the later head.

**Test-boundary qualification:** the preparation code uses the complete target series to stratify partitions; test features and sensitive attributes are materialised in memory; aggregate test class counts remain in the split manifest. No test outcomes were used for model fitting, hyperparameter search, calibration, candidate selection or performance evaluation, and no row-level test-label sidecar or test predictions were produced. Do not claim literal zero-touch of the test partition.

**DQ-01 limitation:** all 17 size-three/four repeated-feature groups (55 rows) landed in training under the deterministic allocator; validation and test contain repeated pairs. There is no cross-split group leakage, but this allocation asymmetry has not been shown to be performance-neutral. The data review recommends documenting and investigating its profile rather than arbitrarily changing the allocator.

## 5. Latest independent validation evidence

The current independent-validation branch head is `f6298c06ad3e9611f61c86b143d4686cec529110`. Its latest general CI [46148097026](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46148097026) and independent synthetic-validation test suite [46148097078](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46148097078) succeeded.

The detailed [independent validation addendum](https://github.com/sharanyasharma8/CreditGuard/blob/phase2/validation-foundation/reports/INDEPENDENT_VALIDATION_ADDENDUM.md) is backed by the designated training, verifier and data-sidecar artifacts. It records:

- Group-aware cluster-bootstrap sensitivity review (1,000 resamples); grouped-to-row interval-width ratios ranged from 0.913 to 1.052 across the reported candidate/metric intervals. This is limited to the duplicate-feature groups and does not establish general independence.
- Descriptive, threshold-free subgroup performance diagnostics for SEX, MARRIAGE and AGE. Small subgroup sizes and non-cluster-adjusted subgroup intervals are explicitly disclosed. No threshold-dependent fairness metrics or fairness certification were produced.
- An independent fixed Logistic Regression challenger, fit on training data only: group-aware CV ROC-AUC 0.7251 ± 0.0116; frozen-validation ROC-AUC 0.7161. It is a challenge baseline, not a selection decision.
- Grouped permutation importance, partial-dependence tables, repayment-code probes and a narrow ±5%/±10% monetary-input perturbation check. These are descriptive sensitivity diagnostics, not causal explanations or broad robustness evidence.

The addendum explicitly says the original raw validation performance calculations were **not repeated** on the corrected bundle; they are linked to it through the unchanged frozen predictions, labels and split evidence. It also marks missingness stress as blocked pending a serving missing-value policy.

Not run: calibration fitting or calibration assessment, threshold sweep/selection, champion selection, final-test evaluation and serving approval. The validation package is not a comprehensive validation opinion or fairness certification.

## 6. Calibration security status

Calibration PR #4's latest reported CI [46141737851](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46141737851) succeeded. The exact real-data preflight file `reports/training_handoff_preflight_run_46134589735.json` reports:

- `status = preflight_blocked`
- `preflight_unsigned = true`
- no signature present
- `real_calibration_authorized = false`
- `serving_approved = false`
- trusted Ed25519 key list is empty in `config/trusted_supervisor_keys.json`

The code requires a supervisor-signed handoff, trusted public key, and protected `CREDITGUARD_TRUST_STORE_SHA256` matching the approved trust-store file. The current protected secret value is not exposed by the repository API and has not been independently confirmed in this review. The empty trust store is not approval.

No real calibration has run, no calibrator/method has been selected, no operating threshold has been selected and no champion has been declared. The owner must also resolve the documented raw/no-calibration eligibility methodology question and establish non-null final-test acceptance criteria before those later gates can open.

Do not add a key, sign a handoff, change protected secrets, populate acceptance criteria or change approval markers on behalf of the project owner.

## 7. Serving and monitoring readiness

### Serving

Current serving PR #10 head `5ac74de62bce9670b2c1c4e23fcb4d1827ed8f2f` passed [Serving API validation run 46147158469](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46147158469). Both the API/artifact-integrity test job and the Docker build/image-size/runtime-smoke job succeeded. The container smoke verified liveness and the expected fail-closed HTTP 503 readiness response without approved model artifacts.

PR #15's [portable calibration compatibility workflow 46146962563](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46146962563) also passed using a disposable synthetic sklearn pipeline and portable calibration JSON; API/offline probability parity was checked to a maximum absolute tolerance of (10^{-9}). Its success fixture's approval marker is temporary and synthetic.

No real UCI-trained artifact has been served through the complete API plus approved calibration gate. The service requires an explicitly selected model, matching model/calibrator manifests and hashes, portable calibration JSON with `serving_approved: true`, approved risk-band cut-offs and configured API security. The real calibration output remains unapproved, so readiness must remain closed.

### Monitoring

Current monitoring PR #12 head `8c0b8840ef0b4bd70d49d2e2e527d4c8046fbe61` passed [six-scenario workflow 46147289807](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46147289807). It ran focused tests, generated deterministic batches, executed stable, mild-shift, strong-shift, prior-shift, pipeline-break and delayed-label scenarios, verified reports/alerts, and uploaded outputs.

All six are simulated. Synthetic fallback features and proxy probabilities are not produced by the trained CreditGuard model. The monitor consumes a separately governed feature-and-score batch contract; it deliberately does not ingest the API's metadata-only SQLite log. Thresholds remain provisional. No live traffic, production alert routing or automated response is present.

## 8. Historical records and current engineering evidence

The earlier training run **46069817208**, artifact **15234114129**, remains valid historical evidence for its recorded older source revision and artifact digest `395380f430ec865c05d88d0f3a9c164dbfe6f255ba71f308883378dce72be8b0`. Its raw validation review and metrics are historical and must not be described as a fresh review of the corrected run.

Likewise, clean-load run **46069812197** verified the earlier training run **46064526878**, not run 46069817208 or the corrected run 46134589735. The corrected artifact's own paired verifier is 46135028121. The duplicate workflow run **46135031900** is not used as a substitute for the designated corrected run.

Current specialist workflow evidence:

| Area | Workflow evidence | What it establishes |
|---|---|---|
| Data | [46147611839](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46147611839) | Current PR #7 lint, tests, acquisition, split/sidecar export and notebook |
| Model | [46147725884](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46147725884), [46147725929](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46147725929) | Current PR #5 model tests and general CI; not a new real-data training run |
| Independent validation | [46148097026](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46148097026), [46148097078](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46148097078) | Current PR #11 general CI and synthetic-validation suite |
| Serving / Docker | [46147158469](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46147158469) | API tests, Docker build, image measurement, liveness and blocked-readiness smoke |
| Calibration compatibility | [46146962563](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46146962563) | Synthetic portable JSON compatibility only |
| Monitoring | [46147289807](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46147289807) | Six deterministic simulated scenarios |
| Artifact review | [46147661079](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46147661079) | Report encoding, structure and scope checks only |

These are branch-scoped checks. There is no merged integration branch, no one-checkout end-to-end test, and no independently verified serving-to-monitoring system test at the time of this review.

## 9. Remaining requirements and dependencies

| Requirement | Current evidence / blocker | Dependency |
|---|---|---|
| Full MLflow replay | SQLite DB included; referenced artifact-store paths are absent | Training/release packaging decision |
| Integrated release branch | Component PRs remain open/unmerged | Project owner review and dependency-ordered integration |
| Real calibration | Unsigned handoff; trusted key list empty; protected trust-store digest requires owner confirmation | Owner-controlled key/secret/signature process |
| Final-test evaluation | No registered non-null acceptance thresholds or consumed one-time authorization | Owner-approved criteria and explicit authorization |
| Champion selection | Not performed | Approved calibration/validation evidence and registered rule |
| Real serving readiness | Docker smoke and synthetic compatibility pass; approved real bundle unavailable | Signed calibration and explicit model/risk-band approval |
| Serving-to-monitoring integration | No single integration test connecting real scoring output to governed monitoring input | Integrated branch and approved artifact/data contract |
| Live monitoring | Simulations only; no production feature/score export or outcome join | Governed operational data feed and monitoring policy |
| Out-of-time validation | Source dataset has no suitable observation timestamp | Data limitation; alternative external/time-indexed data required for temporal claim |

## 10. Review conclusion

The corrected standalone model artifacts are hash-verified, clean-process loadable and validation-prediction reproducible. Latest data sidecar and independent-validation evidence is linked above. CI checks for the current specialist branches also pass.

That is meaningful engineering evidence, but it is not a finished release. MLflow artifact-store replay remains incomplete; calibration authorization is blocked; the final test set has not been evaluated; the real serving bundle is not approved; monitoring is simulated; and no integrated release checkout or serving-to-monitoring integration test has passed.

**Release recommendation: retain HOLD for calibration, champion, final-test evaluation and real serving. Do not describe CreditGuard as 90% complete or production-ready on the basis of this report.**
