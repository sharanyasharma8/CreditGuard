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


---

## Release engineer update — 28 November 2026

This addendum supersedes older branch-status and “latest run” statements above where the repository has since moved. The detailed artifact evidence and hashes earlier in the report remain pinned to the controlled training run 46134589735 and paired verifier 46135028121.

### Partial release branch

`release/creditguard-integrated` now exists. PR #7 (data preparation/sidecars), PR #12 (monitoring), and PR #13 (data-quality assessment) have been merged into that branch. This is only a partial integration: the release branch still has placeholders for model training, calibration, independent validation and the serving API. The current default `main` branch remains the acquisition/EDA baseline and original scaffold.

PR #16 targets the partial release branch. Its updated head `8931d8ec9d787c1335eaa8dbb19224d7e1364f41` passed [CI 46151521047](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46151521047). The workflow installed the shared development manifest, ran `pip check`, captured the resolved dependency/environment evidence, ran Ruff and the full applicable pytest suite, acquired UCI data, generated EDA, exported split/sidecar/DQ evidence, executed the notebook and uploaded required outputs with 30-day retention. PR #16 remains open; its successful PR workflow does not constitute a post-merge release run.

### Current independent-validation evidence

Current PR #11 head is `3965c703c9c159bdcff565188226a73e4cd59050`.

- General CI [46151678794](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46151678794) failed.
- Independent validation test workflow [46151678783](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46151678783) succeeded.
- Group-aware bootstrap [46151674503](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46151674503) succeeded.
- Sidecar workflow [46151674514](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46151674514) completed successfully but downloaded **duplicate training run 46135031900**, artifact **15260665457**, archive SHA256 `358aa4c578b22bff927a1ffdc7ed857775fca7f53d9d59f19dea8e2e954a8729`. This is specifically not the approved corrected training bundle and cannot be used as evidence for it.

The designated corrected run remains **46134589735**, artifact **15260620104**, archive SHA256 `8c55a6120edb20ba06135f20638a72c38d00097556d7d33601daa3e2d4074449`. The paired clean-load verifier remains **46135028121**, artifact **15260038480**. PR #11 must update its workflow pins and verify the data-sidecar split hashes against that exact bundle before this handoff is considered validated.

The validation addendum also contains an overbroad statement that no test features were loaded. Preparation materialises test features/sensitive attributes and uses targets for stratification. The defensible boundary is that test outcomes were not used for model fitting, search, calibration, selection or performance evaluation, and no test predictions or test performance metrics were generated. The validation owner should reconcile that wording.

### Current calibration evidence

Current PR #4 head `ae83a50c281dd4ce42d1c82ac56c94771994817d` failed [CI 46151789589](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46151789589). Ruff reported duplicate definitions/imports of `InvalidSignature` and `Ed25519PublicKey` in the calibration security module and import-order findings in `tests/unit/test_calibration_portable.py` and `tests/unit/test_training_producer_consumer_integration.py`.

The real-data preflight still reports `preflight_blocked`, unsigned, no trusted Ed25519 key, `real_calibration_authorized=false` and `serving_approved=false`. These are separate engineering and owner-approval gates; fixing lint must not change the real-data authorization state.

### Current serving and Docker evidence

Current PR #10 head at review is `27df22f7b9a0c330589087d2ebc986bdd280c38e`; no completed green workflow was recorded on that exact head.

An earlier PR #10 revision `64f81acd727c1ebf41163815ddee32856f819a5d` ran [workflow 46151657274](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46151657274):

- Serving lint/API job passed: **66 passed, 3 skipped**. This includes the synthetic serving-to-monitoring test on that older SHA; it is not a real operational feed or a current-head release test.
- The separate model-artifact compatibility job passed 3 tests but downloaded artifact **15260665457** / digest `358aa4...`, which is the excluded duplicate run 46135031900. Do not cite this as corrected-artifact compatibility.
- Docker build/Compose smoke job failed before Compose runtime smoke. `tests/api/prepare_docker_demo.py` imported `pytest` inside the serving image, but `pytest` is not part of the serving/runtime requirements, causing `ModuleNotFoundError: No module named 'pytest'`.

An earlier run 46147158469 passed liveness and the intentionally blocked HTTP 503 readiness check on an older serving revision only. It is historical evidence and does not cure the current Docker failure. PR #10 needs its Docker helper corrected, the approved model artifact pinned, and API/integration/real-artifact/Docker checks rerun on the final current head.

### CI and documentation checks

- PR #16 current head CI [46151521047](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46151521047): success.
- PR #14 report integrity [46151526236](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46151526236): success on this report head.
- PR #17 documentation/general CI [46151699873](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46151699873): success on its earlier README/docs head. Subsequent architecture, runbook, scorecard and README changes require a fresh current-head run.
- PR #18 remains closed without merge; its neutral project-standards approach was incorporated into PR #17. Its stale README was not adopted.

### Weighted completion status

The linked [release scorecard](https://github.com/sharanyasharma8/CreditGuard/blob/docs/reproducible-project-guide/docs/RELEASE_READINESS_SCORECARD.md) records **44/100**, below the hard 90% gate. This recognizes partial integration of data/monitoring, the corrected standalone model artifact evidence, passing PR #16 CI and branch-level diagnostics, while withholding credit for wrong-run validation evidence, blocked calibration, non-current serving checks, Docker failure, incomplete MLflow replay and missing full release integration.

**Final status remains HOLD.** There is no champion, real calibration, final-test result, real serving approval or live monitoring. Do not treat the partial release branch or any successful specialist workflow as proof of a completed end-to-end release.


---

## Release engineer status refresh — 28 November 2026 (latest workflow heads)

This refresh supersedes the earlier status addendum where newer branch heads/runs are listed. The corrected training artifact identity and hash evidence remain unchanged.

### PR #11 — independent validation

Current PR #11 head: `21091f807c27ca218ef6cca04c95f32d846c4bb6`.

- [General CI 46152309313](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46152309313): passed.
- [Independent validation checks 46152309302](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46152309302): passed.
- The current workflow definition still explicitly checks/downloads training run **46135031900** and artifact **15260665457**. This is the excluded duplicate run, not the corrected controlled training evidence. Therefore the current passing synthetic suite does not certify corrected-artifact validation or the producer/consumer handoff.

Designated evidence remains training run **46134589735**, artifact **15260620104**, archive SHA256 `8c55a6120edb20ba06135f20638a72c38d00097556d7d33601daa3e2d4074449`, plus clean-load verifier **46135028121**, artifact **15260038480**. PR #11 must replace the duplicate run pin and verify sidecar split/source hashes before its real-artifact assessment can receive credit.

### PR #4 — calibration

Current PR #4 head `1decca6b4c94a28f241a3b5dcb9619ac2cae018c` failed [CI 46151863621](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46151863621). Ruff reports duplicate imports/redefinitions for `InvalidSignature` and `Ed25519PublicKey`, plus import-order errors in two test modules. The real-data preflight remains unsigned and blocked with an empty trusted-key list, `real_calibration_authorized=false` and `serving_approved=false`. Fixing code quality must not alter the owner-controlled authorization requirements.

### PR #10 — API, artifact compatibility and Docker

Current PR #10 head is `5ff8e62b66af876454c136e037d316992f0f1d34`.

- General CI [46152637136](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46152637136): in progress at this refresh.
- Serving validation [46152637186](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46152637186): API lint/unit job passed; real-artifact compatibility job passed, but its configured artifact ID remains **15260665457** from duplicate run 46135031900. It is not corrected-run compatibility.
- Docker build/Compose job was still running at this refresh. The prior serving head `f3fce7553196e2e7d3d5884719813ad41b678a97` built a 616 MiB image and started the container, but the `/health` probe received `ConnectionResetError`; container logs were not captured on that run, so the startup cause was unknown.
- The current workflow has been improved to catch `OSError`, print Compose status and capture `docker compose logs api` on health failure. The Docker job must complete successfully on the current head before a local/runtime demo is described as verified.

An earlier serving API suite passed 66 tests with 3 skipped on SHA `64f81acd...`; the API suite contains the synthetic serving-to-monitoring contract test. This is synthetic, older-SHA evidence, not a real governed feed or integrated release test.

### PR #16 — reproducibility CI

Current PR #16 head `8931d8ec9d787c1335eaa8dbb19224d7e1364f41`; [CI 46151521047](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46151521047) passed. This workflow ran the manifest install, `pip check`, resolved environment capture, Ruff, applicable pytest suite, UCI acquisition, EDA, split/sidecar/DQ export, notebook and required evidence uploads. PR #16 remains open and has not been merged into the partial release branch; a post-merge branch run remains required.

### PR #14 and #17 — documentation evidence

- PR #14 current report head `274d9c1b665191f3e13c75fb966852fb27a73a6b`; [report integrity 46152331305](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46152331305) passed.
- PR #17 latest docs head after scorecard/architecture/runbook updates: `8beb827e34d0d687fd4923779c93eb044d2c507c`; docs CI [46152726473](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46152726473) was in progress at this refresh. Earlier head `ce47a294...` had passed [46152299993](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46152299993); this does not substitute for the newest commit's result.

### Weighted completion score

The latest scorecard reports **44/100**, below the 90% threshold. Credit is partial for the model evidence, independent-validation code, gated calibration implementation, serving code and Docker definition; withheld for the wrong training artifact pin, blocked real calibration, current Docker runtime uncertainty, placeholder release modules and lack of a one-checkout full-path test.

**Release remains HOLD.** No champion, real calibration, final-test result, approved real serving bundle or live monitoring is claimed.


---

## Final release evidence refresh — 28 November 2026

This update supersedes interim status rows above.

- **PR #14:** the current report head is `5d570e98b208cd0fa1189b94830b9f5112a39a5e`; report-integrity workflow [46152815229](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46152815229) passed.
- **PR #16:** head `8931d8ec9d787c1335eaa8dbb19224d7e1364f41`; shared reproducibility/data CI [46151521047](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46151521047) passed. This covers the partial release merge context, not the model/validation/calibration/serving placeholders.
- **PR #17:** docs head `8beb827e34d0d687fd4923779c93eb044d2c507c` passed [CI 46152726473](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46152726473). Additional README/architecture/runbook/scorecard status text was subsequently committed; a fresh docs check is required for that later tip.
- **PR #11:** head `21091f807c27ca218ef6cca04c95f32d846c4bb6`; general CI [46152309313](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46152309313) and independent-validation suite [46152309302](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46152309302) passed. The workflow definition still pins duplicate training run 46135031900/artifact 15260665457; therefore the corrected controlled artifact remains unverified by the current sidecar consumer workflow.
- **PR #4:** head `1decca6b4c94a28f241a3b5dcb9619ac2cae018c`; [CI 46151863621](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46151863621) failed Ruff (duplicate Ed25519 imports and test import-order errors). The preflight remains unsigned/blocked.
- **PR #10:** head `5ff8e62b66af876454c136e037d316992f0f1d34`; [serving validation 46152637186](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46152637186) passed the API lint/unit job and the real-artifact compatibility job. The latter still uses excluded duplicate artifact 15260665457, so this does not verify corrected artifact 15260620104. The Docker job was still running at the time of this update. Its previous head's health probe failed with a connection reset; the new workflow now preserves Compose logs on a failed health check. The PR #10 general CI run 46152637136 was also still running.
- **PR #16** keeps full real-data training opt-in via `workflow_dispatch` and serialized; light model checks remain a specialist workflow. Specialist workflows are still present in the repository. The CI manifests declare direct test dependencies; resolved environments are uploaded. Artifact uploads fail closed with `if-no-files-found: error` and 30-day retention.

The documentation refresh revised the [weighted scorecard](https://github.com/sharanyasharma8/CreditGuard/blob/docs/reproducible-project-guide/docs/RELEASE_READINESS_SCORECARD.md) to **44/100**. PR #17's later documentation edits need a new current-head check before claiming CI-green for that tip.

**Gate result:** 44/100, below 90%. The partial release branch remains incomplete. Owner-controlled key provisioning, trust-store pin, signed supervisor handoff, calibration and final-test authorization are not approved and do not count as engineering-completion credit.


---

## Final status — 28 November 2026

This is the final release-engineering status for the reviewed PR heads:

- PR #14 report head `65459513b58f769d41ba03d9446629fd1ac54fd5` passed report-integrity workflow [46152914938](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46152914938).
- PR #16 CI head `8931d8ec9d787c1335eaa8dbb19224d7e1364f41` passed [46151521047](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46151521047), including shared dependencies, `pip check`, resolved environment, Ruff, applicable pytest, data acquisition, EDA, sidecar/DQ export, notebook execution and required uploads.
- PR #17 documentation head `fa6b356be0bb4644d6c7083068aa45c66920f9d7` passed [46153776632](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46153776632).
- PR #10 serving head `c1e49e6ce6856e86a35a4b72b40efd01c14137a8` passed all three jobs in [46153102387](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46153102387): API/unit (66 passed, 3 skipped); artifact compatibility (3 passed, but using excluded duplicate run 46135031900/artifact 15260665457); and Docker Compose smoke on a disposable synthetic model. The Docker smoke verifies health/readiness, authenticated prediction, repeated requests, non-root operation, metadata-only logging and HTTP 503 after synthetic approval withdrawal.
- PR #11 general CI and independent test suite [46152309313](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46152309313) / [46152309302](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46152309302) passed, but its real-data sidecar consumer workflow still pins excluded duplicate artifact 15260665457 instead of corrected artifact 15260620104.
- PR #4's latest reviewed calibration CI [46151863621](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46151863621) failed Ruff; real-data preflight remains unsigned and blocked.
- The [weighted scorecard](https://github.com/sharanyasharma8/CreditGuard/blob/docs/reproducible-project-guide/docs/RELEASE_READINESS_SCORECARD.md) is **45/100**. This includes verified synthetic Docker behavior but does not count it as real-artifact serving.

The partial release branch still contains placeholders for model training, calibration, independent validation and serving. PRs #14/#16/#17 remain open; PR #18 is closed without merge, with neutral standards incorporated into PR #17. Owner-controlled signing, trust-store setup, real calibration and final-test authorization remain outstanding.

**The 90% gate is not met. Release recommendation: HOLD.**


---

## Release engineer final refresh — 28 November 2026

This is the final release-engineering refresh after merging the owned PRs. It supersedes earlier open/pending statements where the newer exact result below is available.

### Owned PR disposition

- **PR #14 — merged.** Artifact review merged into `phase1/model-development` at `e78a626915d3801b414eaef6b213e644cf31a0ad`. The last report-integrity check on the reviewed report head passed: [46153932784](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46153932784).
- **PR #16 — merged.** Shared CI/dependency and reproducibility implementation merged into `release/creditguard-integrated` at `63e7809d6ddf39ce9e9b688299c1447e01520955`. The PR check [46151521047](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46151521047) passed; the **post-merge release push** [46154017681](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46154017681) also passed on the exact merge SHA. It uploaded the resolved dependency/environment bundle (artifact 15266498713) and required data/EDA/sidecar evidence bundle (artifact 15266403833). The job included manifest install, `pip check`, `pip freeze --all`, Python/platform capture, Ruff, applicable pytest, UCI download, EDA, sidecar/DQ export, notebook execution and fail-closed required artifact uploads.
- **PR #17 — open, pending final check and merge.** Current head `1670ff9995c3af5d59e917da78f8b74917595276`, targeting `main`; [CI 46154688956](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46154688956) was in progress at this review. The two internal documentation files are removed from the PR tree, but remain on default `main` until #17 merges. Do not describe the default branch as already cleaned.
- **PR #18 — closed without merge.** Its neutral standards approach is included in #17; its stale README content was not adopted.

### Current downstream dependencies

- **PR #11 independent validation:** general CI [46152309313](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46152309313) and synthetic suite [46152309302](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46152309302) passed on head `21091f807c27ca218ef6cca04c95f32d846c4bb6`. Its sidecar workflow remains pinned to excluded duplicate training run **46135031900** / artifact **15260665457**; this is not a corrected-artifact assessment. The designated bundle remains run **46134589735** / artifact **15260620104**.
- **PR #4 calibration:** latest completed reviewed CI [46154546351](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46154546351) failed on an earlier head. A newer branch head `6ca4f6542661462a25b570d0af86817d10ec1b3b` had no completed check at the time of this refresh. The real preflight remains unsigned and blocked; there is no trusted key, real calibration, threshold or champion.
- **PR #10 serving:** the last fully green API/Docker revision was `c1e49e6ce6856e86a35a4b72b40efd01c14137a8`, [run 46153102387](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46153102387). It passed 66 API tests (3 skipped), 3 compatibility tests against the **excluded duplicate artifact**, and a disposable synthetic Docker smoke. On later head `1ded23b5f05063dcfb94a0fee802df9a5258dce5`, general CI [46154366190](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46154366190) failed because the development manifest requires pandas 2.2.3 while serving runtime pins pandas 3.1.1; serving tests [46154366206](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46154366206) had 67 passed, 3 failed and 3 skipped due test/helper assumptions about staging-directory creation. The newest PR #10 branch head had advanced again without completed checks at review. Its serving workflow still pins artifact 15260665457 rather than corrected artifact 15260620104.
- **PR #5 model development:** open and non-mergeable against release; head includes the merged #14 report commit `e78a626...`. Release `src/development/train.py` remains a placeholder, so model training is not integrated into the partial release.

### Updated completion score

The [weighted scorecard](https://github.com/sharanyasharma8/CreditGuard/blob/docs/reproducible-project-guide/docs/RELEASE_READINESS_SCORECARD.md) records **45/100**. The CI category has 8/10 because PR #16 is merged and its actual release-commit CI passed. Serving credit is held to 3/15 because the latest tested serving head failed despite the prior successful synthetic Docker commit.

**The 90% gate is not met.** The release branch is partial; real corrected-artifact validation, calibration authorization, champion selection, final-test evaluation, real serving and live monitoring remain incomplete. The project remains on HOLD.


---

## Account 6 final release reconciliation — 28 November 2026

This addendum records the final state after the release-engineering PRs were merged. Earlier dated assessments above remain historical snapshots and should not be re-labelled as if they used later runs.

### Owned PR disposition and post-merge verification

- **PR #14 — merged** into `phase1/model-development` at `e78a626915d3801b414eaef6b213e644cf31a0ad`. The final reviewed report-integrity check [46153932784](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46153932784) passed.
- **PR #16 — merged** into `release/creditguard-integrated` at `63e7809d6ddf39ce9e9b688299c1447e01520955`. PR CI [46151521047](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46151521047) and the post-merge release CI [46154681904](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46154681904) passed. The latter ran on release head `290a6406194f43eac1d1a21b7d47bc7ed9a0a628`.
- **PR #17 — merged** into `main` at `d37378522c2fde4850bf343568888c00ca3ef9af`. Post-merge main CI [46154822420](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46154822420) passed.
- **PR #18 — closed without merge.** Its neutral project standards and documentation-presence test were incorporated into PR #17; its stale README text was not adopted.

### Current serving and Docker evidence

PR #10 head `7d459638b28521ddaf9f6d7cd888a82be6ca5802` passed general CI [46154900844](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46154900844) and all three jobs in serving validation [46154900748](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46154900748):

- API lint/unit job: **71 passed, 3 skipped**.
- Real-artifact compatibility job: **3 passed**, but the logs show it downloaded excluded duplicate training run **46135031900**, artifact **15260665457**, archive SHA256 `358aa4c578b22bff927a1ffdc7ed857775fca7f53d9d59f19dea8e2e954a8729`. This is not the corrected controlled artifact.
- Docker build and Compose runtime job: **passed** using the disposable synthetic pipeline. The image measured 616 MiB; API health/readiness, authenticated synthetic prediction, repeated requests, container UID 10001, metadata-only SQLite logging (46 rows, no feature payload), and readiness HTTP 503 after withdrawing synthetic approval all passed. The synthetic latency run reported mean 3.34 ms, p50 3.25 ms and p95 4.11 ms in that CI environment.

The corrected training evidence remains run **46134589735**, artifact **15260620104**, archive SHA256 `8c55a6120edb20ba06135f20638a72c38d00097556d7d33601daa3e2d4074449`, plus clean-load verifier **46135028121**, artifact **15260038480**. PR #10 must replace its artifact pin with this exact run/artifact/hash and pass the compatibility job again before the corrected model is described as API-compatible. The synthetic Docker success does not imply real model compatibility, real calibration or serving approval.

### Remaining component dependencies

- **PR #5 model development:** current head `02044fe96e678391e51f764f499c3ddb722ab65d` remains open and non-mergeable against the partial release. No current-head workflow result is recorded. The real-data model artifact is verified as a standalone portable pipeline, but release `src/development/train.py` remains a placeholder.
- **PR #11 independent validation:** current head `21091f807c27ca218ef6cca04c95f32d846c4bb6` passed general CI [46152309313](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46152309313) and its independent validation suite [46152309302](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46152309302). Its current real-data sidecar workflow still pins excluded run 46135031900/artifact 15260665457 rather than corrected run 46134589735/artifact 15260620104. Corrected-artifact validation remains unverified.
- **PR #4 calibration:** latest head `106a504d6dbabb64e571bcdb9c6639de19e85e86` has no completed green check in the available workflow evidence. The latest known Ruff failure, [46151863621](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46151863621), was on an earlier head. Real-data preflight remains unsigned and blocked: no trusted supervisor key, no signature, `real_calibration_authorized=false`, and `serving_approved=false`.

### Current weighted score and release decision

The updated [release scorecard](https://github.com/sharanyasharma8/CreditGuard/blob/main/docs/RELEASE_READINESS_SCORECARD.md) records **47/100**. This awards partial credit for standalone real model portability, data/monitoring integration, passing post-merge CI, full synthetic serving/Docker smoke and merged release documentation. It withholds credit for the wrong artifact pins, placeholder release modules, unsigned calibration, missing integrated release tests and absent real operational monitoring.

The release branch remains partial. There is no champion, real calibration, final-test result, corrected-artifact serving approval, production deployment or live monitoring. Owner-controlled trust-key provisioning, protected secret pin, signed handoff and final-test authorization remain separate approval gates.

**Release recommendation: HOLD. The 90% completion gate is not met.**


### Final release documentation verification — 28 November 2026

The Account 6 follow-up documentation was merged into `main` by PR #23 at `fc52b6aad7c3c95ae27b94f3f6c983f804246e1b`. Its post-merge main CI [46155860027](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46155860027) passed Ruff and 12 scaffold/documentation tests and uploaded the required CI artifact. The final scorecard remains **47/100**; this successful documentation CI does not change the model, validation, calibration, serving or monitoring evidence and does not meet the 90% gate.


---

## Final corrected-artifact serving verification — 28 November 2026

This update supersedes the earlier PR #10 status in this report. The controlled training evidence remains unchanged:

- Training workflow: [46134589735](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46134589735), artifact **15260620104**, archive SHA256 `8c55a6120edb20ba06135f20638a72c38d00097556d7d33601daa3e2d4074449`.
- Paired clean-process verifier: [46135028121](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46135028121), artifact **15260038480**.

The current PR #10 head `ebcacb998f437b54d093a2f120958e077f91be2a` has passed:

- General CI [46155570850](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46155570850).
- Serving validation [46155570691](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46155570691), all three jobs:
  - API lint/unit: **71 passed, 3 skipped**.
  - Corrected real-artifact load/API parity: **3 passed**. Workflow logs show artifact ID 15260620104 and the exact designated archive SHA above. The test loads each of the three fitted model pipelines, generates six new synthetic feature records per candidate, calls the batch API, and compares API output probabilities with offline pipeline output (maximum absolute difference (le 10^{-9})). It does not open validation/test feature rows, labels or predictions.
  - Docker build/Compose runtime smoke: passed using a separate disposable synthetic model fixture. It verified health/readiness, authenticated synthetic prediction, 40 measured requests, non-root UID 10001, metadata-only SQLite logging and readiness HTTP 503 after synthetic approval withdrawal.

**Important boundaries:** the corrected-artifact compatibility test creates an ephemeral identity calibration artifact/manifest with `serving_approved=true` only as a disposable test fixture. It is not the supervisor-signed calibration artifact, is not a real calibration result and does not approve production serving. The Docker runtime smoke uses another disposable synthetic model; it does not run the corrected UCI candidate inside Docker. The partial release branch still has a placeholder serving application, because PR #10 remains open and has not been merged into that branch.

The serving workflow therefore now verifies corrected standalone model-file compatibility through the API loader and API/offline parity. It does not establish real calibration, serving approval, deployment approval or integrated release readiness.

### Updated weighted completion score

The main-branch [release scorecard](https://github.com/sharanyasharma8/CreditGuard/blob/main/docs/RELEASE_READINESS_SCORECARD.md) now records **50/100**. The serving API/Docker category is increased from 4/15 to 7/15 to reflect corrected model-file/API parity plus a successful synthetic Docker smoke, while withholding credit for the still-open serving PR, placeholder release app, test-only identity calibration, and absence of one-checkout serving-to-monitoring integration. Other categories are unchanged.

The sidecar-validation workflow on PR #11 still pins excluded duplicate training run 46135031900/artifact 15260665457. This corrected serving evidence does not resolve that independent-validation blocker. PR #4 real calibration remains unsigned/blocked and no champion/final-test result exists.

**Release recommendation remains HOLD. The 90% completion gate is not met.**


---

## Latest downstream PR status refresh — 28 November 2026

The scorecard now records **50/100**. This update supersedes earlier PR #4/#5/#11 status snapshots above.

- **PR #5 model development:** current head `c02c6b3882bbe0baabe21b3476a21f3c757f52cf`, base `release/creditguard-integrated`, remains open and non-mergeable. No current-head CI run is recorded. Its controlled artifact snapshot (run 46134589735) is verified standalone, but the release `src/development/train.py` remains a placeholder.
- **PR #11 independent validation:** current head `980e42b14894cf2c2fa2092451f86cb4bbeea84d`, base release, remains open and non-mergeable with no current-head CI result. Its sidecar workflow still downloads excluded duplicate run **46135031900** / artifact **15260665457** rather than corrected run **46134589735** / artifact **15260620104**. Corrected-artifact independent validation therefore remains unverified.
- **PR #4 calibration:** current head `c08c739bed82e15a416a77e425e7c4c68adb5232`, base release, remains open. CI [46156379208](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46156379208) failed at Ruff import-order checks before tests. The real-data handoff preflight remains `preflight_blocked`, unsigned, no trusted Ed25519 key, `real_calibration_authorized=false` and `serving_approved=false`.
- **PR #10 serving:** current head `ebcacb998f437b54d093a2f120958e077f91be2a`, base release. General CI [46155570850](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46155570850) and serving validation [46155570691](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46155570691) passed. The corrected training archive (artifact 15260620104, SHA256 `8c55a6120edb20ba06135f20638a72c38d00097556d7d33601daa3e2d4074449`) was verified in the job; all three fitted model pipelines loaded through the serving loader and passed API/offline probability parity (3 tests, max absolute difference (10^{-9})) on newly generated synthetic request rows. API/unit tests: 71 passed, 3 skipped. The separate Docker Compose smoke passed using a disposable synthetic pipeline, including HTTP 503 after synthetic approval withdrawal.

The PR #10 compatibility test uses an ephemeral identity calibration manifest for test purposes only; it is not the owner/supervisor-signed real calibrator. The Docker smoke uses a separate synthetic model fixture. These checks establish corrected model-file/API compatibility and synthetic container behavior, but do not constitute a real calibrated or approved deployment. The release branch still contains a placeholder `src/serving/app.py`.

The [main-branch scorecard](https://github.com/sharanyasharma8/CreditGuard/blob/main/docs/RELEASE_READINESS_SCORECARD.md) awards 7/15 for serving and records **50/100 overall**. Independent corrected-artifact validation, real calibration, champion selection, final-test evaluation and integrated serving-to-monitoring release tests remain incomplete.

**Release recommendation remains HOLD. The 90% completion gate is not met.**
