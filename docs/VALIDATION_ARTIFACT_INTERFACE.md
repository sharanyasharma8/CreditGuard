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
