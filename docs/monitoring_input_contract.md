# Governed monitoring batch input contract

## Purpose and boundary

The operational monitor reads two independently prepared files: a reference batch and a current batch. Each file is Parquet or CSV and contains one row per scored observation. The source owner supplies the already-prepared model inputs and the probability actually emitted by the model/serving path.

This is a file contract for the existing `monitoring.run_monitor` interface. The CLI accepts only the governed reference/current CSV or Parquet pair; it has no SQLite prediction-log input. It does not add a collection service, database, queue, customer join, or production ingestion workflow. The seven checked-in monitoring scenarios remain explicitly simulated and are not evidence of live traffic or model performance.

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

The same named columns are required in Parquet. Column order may follow the header above; the runner selects the model features by name. `scored_at_utc` values must be timezone-aware, but duplicate timestamps are accepted as provenance metadata: they are not used to order observations or estimate temporal drift.

The runner rejects undeclared columns rather than silently accepting arbitrary metadata. Recognised optional columns are `y_true` and `label_available_at` for delayed outcomes; `SEX`, `MARRIAGE`, `age_band` or `subgroup` only when an approved subgroup analysis requires them; `decision` when the scored decision is supplied; and `simulation_source` / `simulation_scenario` for explicitly simulated batches. The legacy score alias `probability` is accepted only when `predicted_probability` is absent. Do not include row IDs, request IDs, customer references, HMAC reference digests, account identifiers or arbitrary log fields.

**Subgroup decision requirement:** the `decision` column must contain the actual decision emitted by the serving policy (`flag` or `no_flag`) for the same scoring threshold used for that row. The monitor does not infer decisions from probabilities and does not assume a 0.5 cutoff. If the column is absent, subgroup TPR-gap metrics are omitted; probability-only batches must not be presented as subgroup decision-performance evidence.

**Optional API operational metrics:** when `--operational-metrics` is supplied, it must point to a JSON object containing one or both of `error_rate` and `p95_latency_ms`. `error_rate` is a finite numeric fraction in [0, 1]; `p95_latency_ms` is a finite, non-negative number of milliseconds. Booleans, NaN/infinity, out-of-range values, empty objects and undeclared keys are rejected before reports are written. This file is a separately prepared aggregate input; the monitor does not scrape Prometheus or derive these values automatically from API logs.

## Privacy boundary

Do **not** add raw feature values to the API SQLite prediction log. The current serving logger creates `predictions` with exactly these columns:

- `id`
- `timestamp_utc`
- `request_id`
- `model_version`
- `customer_reference_hmac`
- `probability`
- `decision`

That log is intentionally metadata-only: it has neither `input_features_json` nor the 21 model feature columns. The monitoring CLI has no `--prediction-log` option and the runner does not read SQLite prediction logs, even if a future log schema adds `input_features_json`. The retained `read_prediction_log` compatibility entry point always rejects raw API logs. Do not bypass this boundary by adding features to the API logger or by inferring features from scores.

The governed monitoring file is a separate, access-controlled export. It must not contain customer IDs, names, account numbers, request IDs, raw customer references, HMAC customer-reference digests, or other direct or pseudonymous customer identifiers. The 21 feature values are themselves sensitive financial data: restrict who can prepare, read and retain the governed batch; protect it in transit and at rest; and agree retention/deletion controls before any real-data use. The API request/prediction logs remain metadata-only and must not capture raw feature values or request bodies. A customer-reference hash would not make the feature rows anonymous.

No production source, automated export, label-joining service, access-control system, or retention mechanism is introduced by this contract.

## Delayed outcome labels

Outcome metrics are optional. When a governed label owner has outcomes available, it may add these two columns:

| Field | Requirement |
|---|---|
| `y_true` | Nullable binary outcome: `0`, `1`, or null/blank when the outcome is not yet available. |
| `label_available_at` | Nullable ISO-8601 timestamp with an explicit timezone offset recording when that outcome became available to the monitoring process. |

The monitor uses a row's outcome only when `y_true` is non-null and `label_available_at` is valid and no later than the evaluation time. A missing, invalid or future availability timestamp excludes that row from labelled metrics. If the availability column is absent, no labels are evaluated. Unavailable labels are **not** zero and must never be filled as non-defaults.

If outcomes arrive in a separate source, the authorised data owner performs the prediction-to-outcome join within its governed environment using its existing protected key. The join key is not exported. The owner then publishes the same scored rows with nullable `y_true` and `label_available_at`; the monitor does not perform identity joins or need a customer identifier. A row can contribute to labelled metrics on a later run after its availability timestamp has elapsed.

Without available labels, feature PSI, score PSI, KS/Jensen–Shannon distribution diagnostics, predicted-rate and input-quality checks can still run. Discrimination, calibration and subgroup outcome metrics must not be inferred from unlabelled rows.

## Current data flow

1. The API continues to write only its minimal SQLite prediction metadata; request middleware logs method/path/status/latency and request ID, not request bodies or feature values.
2. A separately authorised source owner prepares a reference and current CSV/Parquet pair containing the 21 prepared features, actual probabilities, one model version and scoring timestamps, without customer or request identifiers.
3. The existing runner validates the declared batch schema and calculates the existing operational metrics. Any supplied labels are gated by `label_available_at`.
4. The runner writes `alerts.json`, `summary.json`, `statistical_diagnostics.json` and the Evidently HTML report. The statistical JSON includes each metric name/value, feature identity, raw and finite reference/current support, missing/infinite counts, applicability/status, configuration and explicit limitations. It does not read from or write features back to the API log.

For local reproduction, see [the monitoring plan](monitoring_plan.md) and the existing `tests/unit/test_monitor_runner.py` tests.

## Statistical diagnostic and threshold status

The existing PSI calculation and PSI amber/red settings remain in place. PSI uses ten configurable quantile bins fitted on the reference batch and additive smoothing for empty bins. Continuous features and `predicted_probability` additionally receive a KS statistic; its p-value is descriptive only and has no alert cut-off. The ordinal input fields `EDUCATION` and `PAY_1` through `PAY_6` additionally receive base-2 Jensen–Shannon divergence over reference-defined categories plus an explicit unseen-category bucket. Reference/current support floors default to 100 finite observations per batch and are configurable provisional safeguards, not universal statistical thresholds.

A metric below its sample-support floor, or with no finite current observations, is recorded with a null value and an `inconclusive` status; it is not imputed as zero or converted to a synthetic red PSI number. Current non-finite observations are excluded from the distribution calculation only when adequate finite support remains, with exclusion counts recorded and input-quality alerts kept separate. New KS/JS diagnostics are not mapped to alert colours. No p-value or distribution diagnostic can approve/reject a model, change decision policy or trigger retraining. The CLI returns success after report generation even when advisory alert statuses are amber/red; invalid inputs and configuration still fail execution.

`config/monitoring_thresholds.yaml` remains marked `status: provisional`; its PSI values and other trigger settings are not approved operational limits. The `stable`, `mild_shift`, `strong_shift`, `prior_shift`, `pipeline_break`, `delayed_labels` and `categorical_shift` scenarios are simulations only. The historical dataset has no suitable observation timestamp, so none of these scenarios establishes real temporal drift.
