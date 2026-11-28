# Current validation artifact refresh — 2026-11-28

## Scope

This is a provenance and input-integrity refresh for the independent validation workstream. It supersedes the older data-sidecar source identity in earlier reports. It does not replace the separately documented historical raw-validation metric tables.

No model was fit or refit. The three frozen candidate estimators may be loaded for prediction parity and validation-only diagnostics. No calibration, threshold search, champion selection, tuning or final-test evaluation was performed.

## Controlled source artifacts

| Role | Workflow run | Artifact | SHA256 |
|---|---:|---:|---|
| Frozen model training | 46134589735 | 15260620104 | `8c55a6120edb20ba06135f20638a72c38d00097556d7d33601daa3e2d4074449` |
| Paired clean-process verification | 46135028121 | 15260038480 | `0a85e55c22e656149c997f83fb572b0d88a5d3ec374316d1b7704cebe9c5d52e` |
| Data Engineering train/validation sidecars | 46147611839 | 15264840781 | `16d5becb2cd61f3465dab719b6f45b59d2d775a78df8a990660045aa615b33ca` |

The controlled training provenance distinguishes the model source revision `db0e12a2dc0d18d7a3befe2028992bbcc001ecd5`, local integration commit `c79791388979f8f40d2722ea1ceb697cca012278` and Data Engineering source revision `28c066294de346c32a53f8ac425fa7f2159f3d7d`. The current sidecar producer revision is `43f4895873ca1b6ca95ab47284f4bdd6e82267a7`. These revision roles are distinct and are not collapsed.

## Frozen validation prediction and split evidence

The controlled training archive contains the validation-only canonical labels and raw prediction export:

| Item | SHA256 |
|---|---|
| Validation predictions Parquet | `793af16d422e81891cfd3ac7ec9c85a12f26bb9a2b6cfd36f170fb7857a0c1d8` |
| Canonical validation labels | `94ee8fb84cf206e60328a52b206863ad4146d4736b4ea05adeff0ef2a5dd5552` |
| Split manifest | `da8600ee1cb741323e342bc4ec47f5662c86ee6435de642e2f08742f85969d2e` |
| Split indices | `c91211d7418dd19a5e54c0161a89abf3913035fb960a51b47142f4fb33a2e103` |

The validation partition has 6,000 rows, 1,327 defaults and 4,673 non-defaults. Each of the three candidates has 6,000 frozen validation predictions. The dataset SHA256 is `e0950b3b66ead082139f09b01deddf92900bcd0486562bfe01f06cf9a88162f2`; training and validation membership SHA256 values are `cd6ce7af97867230e4e6754a2f422ceaa44785642c867deb66911056fb61d5b8` and `c45be8fe273c8d300d2d454a888b8a53cd285302b464ef3eb7bc7b1be2116b1b`.

## Eight sidecars independently checked

The current data ZIP contains these files under `data/processed/validation_sidecars/`. Their SHA256 values were recomputed from the downloaded artifact and match the entries in `validation_sidecar_manifest.json`.

| Split | File | Rows | SHA256 |
|---|---|---:|---|
| Train | `train_features.csv` | 18,000 | `524d39006486953049a0a62c2ae2c07084464d6ec08482943c4674f0c7b7476f` |
| Train | `train_labels.csv` | 18,000 | `8163f35ec6103aeeb122f9767a0ee7ebf65ab4fc555c1e617fc183a42d455871` |
| Train | `train_sensitive_attributes.csv` | 18,000 | `524bc8680f221a60452e95020889b218a0177a7ad3268e6c9f03a304a23b053e` |
| Train | `train_duplicate_groups.csv` | 18,000 | `853a0098da0a23c24be1d05878b9accdc851ffe3dc987c6d829ff2b84282660d` |
| Validation | `validation_features.csv` | 6,000 | `ec52f362389aff0a6c75749d4e99b18f5fb5cad8c0e20ea91132e4c3ee406465` |
| Validation | `validation_labels.csv` | 6,000 | `94ee8fb84cf206e60328a52b206863ad4146d4736b4ea05adeff0ef2a5dd5552` |
| Validation | `validation_sensitive_attributes.csv` | 6,000 | `405aa751e60f464d1fade42802360021c1b3c5e72324d48c4711592e1ade1ac2` |
| Validation | `validation_duplicate_groups.csv` | 6,000 | `1c406a519345a3afc826a2cfe28d05de7573d3389dc576fd39b7da84d44f0fde` |

All eight files have the expected row counts and consistent unique row-key membership within each split. The feature exports use the canonical 21 model features and do not include ID, target, SEX or MARRIAGE columns. Sensitive attributes, labels and duplicate-group IDs are kept in separate sidecars. Dataset, train-membership and validation-membership digests match the frozen model provenance and sidecar manifest.

## Test-data boundary

The current Data Engineering manifest reports `test_data_exported: false`; the artifact has no test feature, test label, test sensitive-attribute or test prediction sidecars. Training provenance records `test_data_accessed: false`. Split membership metadata may describe which source rows belong to each partition, but it is not a test-feature or test-outcome export. The validation assessment is restricted to the frozen train/validation sidecars and validation predictions.

## Current assessment disposition

- Artifact archive digests, the eight sidecar file hashes, row counts, row-key uniqueness and split provenance: **verified locally**.
- Clean-process artifact loading and prediction parity: the paired verifier workflow is recorded as **success** for the controlled artifact.
- Validation-only subgroup, grouped uncertainty, feature explainability and bounded sensitivity: run only against the frozen candidates and validation partition in the updated workflow; the exact-head workflow result is recorded separately when available.
- Independent challenger fitting: **not run** in this refresh because model fitting/retraining is outside the current authorization.
- Missingness stress: **blocked** pending the serving missing-value policy.
- Calibration, threshold-dependent fairness, threshold selection, champion selection, final-test evaluation and serving approval: **not run**.

A passing input-integrity review is not a model approval, fairness certification or release-readiness conclusion.
