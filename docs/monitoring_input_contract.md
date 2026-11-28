# Governed monitoring batch input contract

## Purpose and boundary

The operational monitor reads two independently prepared files: a reference batch and a current batch. Each file is Parquet or CSV and contains one row per scored observation. The source owner supplies the already-prepared model inputs and the probability actually emitted by the model/serving path.

This is a file contract for the existing `monitoring.run_monitor` interface. It does not add a collection service, database, queue, customer join, or production ingestion workflow. The six checked-in monitoring scenarios remain explicitly simulated and are not evidence of live traffic or model performance.

## Required fields

Each reference and current batch must contain all 24 fields below.

**The 21 model features, in serving order:**

1. `LIMIT_BAL`
2. `EDUCATION`
3. `AGE`
4. `PAY_1`
5. `PAY_2`
6. `PAY_3`
7. `PAY_4`
8. `PAY_5`
9. `PAY_6`
10. `BILL_AMT1`
11. `BILL_AMT2`
12. `BILL_AMT3`
13. `BILL_AMT4`
14. `BILL_AMT5`
15. `BILL_AMT6`
16. `PAY_AMT1`
17. `PAY_AMT2`
18. `PAY_AMT3`
19. `PAY_AMT4`
20. `PAY_AMT5`
21. `PAY_AMT6`

**Three required score metadata fields:**

| Field | Requirement |
|---|---|
| `predicted_probability` | Actual model probability for this row, numeric, finite and in [0, 1]. The runner also accepts the legacy name `probability`; new files should use `predicted_probability`. |
| `model_version` | Non-empty version string. Exactly one version may appear in a file. Reference and current files in one comparison must use the same version. Compare a new model version with a reference batch scored by that same version. |
| `scored_at_utc` | Per-row scoring timestamp. Supply an ISO-8601 timestamp with an explicit timezone offset (prefer UTC `Z` or `+00:00`). Values must parse; the runner normalizes them as UTC. |

The runner rejects an empty batch, missing required feature or metadata columns, mixed/blank model versions, invalid timestamps, and missing, non-finite or out-of-range probabilities before writing monitoring reports. Feature values remain subject to the existing input-quality checks; do not pre-fill missing feature observations merely to avoid those checks.

A minimal CSV header is:

```csv
LIMIT_BAL,EDUCATION,AGE,PAY_1,PAY_2,PAY_3,PAY_4,PAY_5,PAY_6,BILL_AMT1,BILL_AMT2,BILL_AMT3,BILL_AMT4,BILL_AMT5,BILL_AMT6,PAY_AMT1,PAY_AMT2,PAY_AMT3,PAY_AMT4,PAY_AMT5,PAY_AMT6,predicted_probability,model_version,scored_at_utc
```

The same named columns are required in Parquet. Column order may follow the header above; the runner selects the model features by name.

## Privacy boundary

Do **not** add raw feature values to the API SQLite prediction log. The current serving logger creates `predictions` with exactly these columns:

- `id`
- `timestamp_utc`
- `request_id`
- `model_version`
- `customer_reference_hmac`
- `probability`
- `decision`

That log is intentionally metadata-only: it has neither `input_features_json` nor the 21 model feature columns. The monitor's `--prediction-log` path checks for `input_features_json` and rejects this schema with an actionable error. That rejection is expected; it must not be bypassed by changing the API logger or by inferring features from scores.

The governed monitoring file is a separate, access-controlled export. It must not contain customer IDs, names, account numbers, request IDs, raw customer references, HMAC customer-reference digests, or other direct or pseudonymous customer identifiers. The 21 feature values are themselves sensitive financial data: restrict who can prepare, read and retain the batch; protect it in transit and at rest; and agree retention/deletion controls before any real-data use. A customer-reference hash would not make the feature rows anonymous.

No production source, automated export, label-joining service, access-control system, or retention mechanism is introduced by this contract.

## Delayed outcome labels

Outcome metrics are optional. When a governed label owner has outcomes available, it may add these two columns:

| Field | Requirement |
|---|---|
| `y_true` | Nullable binary outcome: `0`, `1`, or null/blank when the outcome is not yet available. |
| `label_available_at` | Nullable ISO-8601 timestamp with an explicit timezone offset recording when that outcome became available to the monitoring process. |

The monitor uses a row's outcome only when `y_true` is non-null and `label_available_at` is valid and no later than the evaluation time. A missing, invalid or future availability timestamp excludes that row from labelled metrics. If the availability column is absent, no labels are evaluated. Unavailable labels are **not** zero and must never be filled as non-defaults.

If outcomes arrive in a separate source, the authorised data owner performs the prediction-to-outcome join within its governed environment using its existing protected key. The join key is not exported. The owner then publishes the same scored rows with nullable `y_true` and `label_available_at`; the monitor does not perform identity joins or need a customer identifier. A row can contribute to labelled metrics on a later run after its availability timestamp has elapsed.

Without available labels, feature PSI, score PSI, predicted-rate and input-quality checks can still run. Discrimination, calibration and subgroup outcome metrics must not be inferred from unlabelled rows.

## Current data flow

1. The API continues to write only its minimal SQLite prediction metadata.
2. A separately authorised source owner prepares a reference and current CSV/Parquet pair containing the 21 prepared features, actual probabilities, one model version and scoring timestamps.
3. The existing runner validates that contract and calculates the existing operational metrics. Any supplied labels are gated by `label_available_at`.
4. The runner writes its existing alerts, summary and HTML report. It does not write features back to the API log.

For local reproduction, see [the monitoring plan](monitoring_plan.md) and the existing `tests/unit/test_monitor_runner.py` tests.

## Threshold and simulation status

No thresholds are changed here. `config/monitoring_thresholds.yaml` remains marked `status: provisional`; its values and inclusive/strict comparison semantics remain provisional conventions requiring evidence and review before production interpretation. The existing `stable`, `mild_shift`, `strong_shift`, `prior_shift`, `pipeline_break` and `delayed_labels` scenarios remain simulated.
