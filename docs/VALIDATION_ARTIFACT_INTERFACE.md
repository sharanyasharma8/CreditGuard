# Independent validation artifact interface

The independent validation CLI consumes local, SHA256-pinned inputs. It accepts caller-supplied file paths and does not depend on a GitHub Actions run ID, artifact ID, or import from `src/development`.

## Data inputs

Use the row-keyed train/validation sidecars exported by `scripts/export_validation_sidecars.py`:

- `train_features.csv`, `train_labels.csv`, `train_duplicate_groups.csv`
- `validation_features.csv`, `validation_labels.csv`, `validation_duplicate_groups.csv`
- `validation_sidecar_manifest.json`

The sidecar manifest records source revision/dataset hash, feature names and order, per-file SHA256/row counts/columns/unique-key claims, split membership hashes and the train/validation-only security declaration. The runner reads only the six CSV files above. Sensitive attributes are not read; final-test data are not in the contract.

## Candidate inputs

For every frozen development candidate, supply its serialized inference artifact and adjacent model manifest. The manifest must record model identity/version, training timestamp, training source commit, dataset hash, train/validation membership hashes, feature order, artifact SHA256, excluded sensitive features, explicit test/search boundary flags, Python/dependency versions, search configuration, best hyperparameters and CV metrics.

The runner verifies the hashes and lineage. It rejects incompatible Python and critical persistence-library versions before deserializing a joblib artifact. Candidate files and manifests are provided by explicit local paths; no historical workflow reference is required.

## Input manifest and execution

The run-manifest v1 contract is `docs/schemas/independent_validation_manifest.schema.json`. It pins the data-sidecar manifest, registered criteria YAML, each candidate artifact and each candidate manifest by SHA256. `scripts/create_validation_manifest.py` builds this from local files; `scripts/run_independent_validation.py` executes it. Full commands and fields are documented in `docs/INDEPENDENT_VALIDATION_RUNNER.md`.

The runner writes machine-readable candidate metrics, raw calibration diagnostics, paired duplicate-group confidence intervals, candidate comparisons, data-quality/integrity checks and provenance hashes. It records the registered criteria without applying candidate-selection or acceptance gates. Incomplete/non-converged diagnostics or unverifiable inputs fail closed. No champion, production calibrator, changed operating threshold, deployment or final-test decision is produced.

## Verified real-data artifact package (29 November 2026)

The independent runner was executed successfully in [CI run 46263129020](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46263129020), commit `e2da4982452cead08ae35115f00a2f9e5047bdf8`. The job verified and downloaded the approved training archive (run `46134589735`, artifact `15260620104`, SHA256 `8c55a6120edb20ba06135f20638a72c38d00097556d7d33601daa3e2d4074449`) and data archive (run `46147611839`, artifact `15264840781`, SHA256 `16d5becb2cd61f3465dab719b6f45b59d2d775a78df8a990660045aa615b33ca`). It extracted only the three model artifacts, three model manifests, six allowed train/validation sidecars and their manifest.

The evidence bundle is retained as Actions artifact `15310144402`, named `creditguard-independent-validation-real-data-46263129020` (ZIP SHA256 `8bc927d3bce27aaf97fe29ee44c69b3d5dadbea70fc103c05ef2c1b4e49351c4`). It contains the run manifest, archive/source hashes, candidate metrics and intervals, calibration diagnostics, candidate comparisons, data-quality checks, validation checks and provenance. No sensitive-attribute sidecars, saved validation predictions, split-index files or final-test inputs were extracted or read.

The run covered 18,000 training rows and 6,000 validation rows with 21 features. All three candidate artifacts loaded under Python 3.11.18 and the recorded versions. All 13 integrity/diagnostic checks passed (final-test access was NOT_ACCESSED); 1,000 paired duplicate-group bootstrap draws were valid and all raw calibration diagnostic regressions converged. Metrics are descriptive only: registered criteria remain draft and no candidate selection, acceptance gate, calibrator fit, operating-threshold change or champion decision was performed. The precise metrics are recorded in `docs/INDEPENDENT_VALIDATION_RUNNER.md` and in the uploaded machine-readable evidence.
