# CreditGuard monitoring plan

## Status and boundary

This is a local/CI monitoring prototype that runs deterministic simulated batches. There is no production monitoring connection, live telemetry, live customer drift assessment or deployment in this change. Every scenario output is marked `simulated: true`; the HTML report carries a visible simulation banner. Simulated outcomes must not be represented as production findings or model-performance evidence.

The monitor is independent of `src/development/` and `src/validation/`. It does not alter the model or calibration artifacts.

## Inputs and serving compatibility

The runner compares two governed Parquet or CSV batches. Each batch must contain the canonical 21 model features, an actual `predicted_probability` (or `probability`) column, exactly one non-empty `model_version`, and a valid UTC `scored_at_utc` for every row. Reference and current batches must use the same model version. Optional outcome labels require both `y_true` and `label_available_at`; rows without an explicit, elapsed label-availability timestamp are excluded from outcome metrics. The exact schema, privacy boundary and delayed-label handoff are specified in [the monitoring input contract](monitoring_input_contract.md).

The serving API branch is the compatibility reference for the 21 feature names and score field. Its SQLite prediction log stores only `id`, `timestamp_utc`, `request_id`, `model_version`, `customer_reference_hmac`, `probability` and `decision`; it does not store `input_features_json` or any model feature values. Request middleware logs method, route path, status, latency and request ID, not request bodies or feature values. The monitoring CLI accepts only governed reference/current CSV or Parquet files: it has no `--prediction-log` option and rejects undeclared identifier/log fields, even if a batch is augmented with `input_features_json`. The API log remains metadata-only; no serving API files are changed here.

## PSI and alert thresholds

Population Stability Index (PSI) uses up to ten quantile bins fitted to the reference distribution, a small additive term for empty bins and non-finite-value exclusion. The reference baseline must be complete and in-range; any invalid reference feature row fails the run before reports are written. Missing, non-finite and documented out-of-range values in the current batch are counted by the input-quality measure. Non-numeric feature values and non-binary supplied labels fail closed.

The thresholds in `config/monitoring_thresholds.yaml` are provisional conventions, not statistically universal cut-offs or approved production limits:

| Measure | Amber | Red | Comparison |
|---|---:|---:|---|
| Feature PSI and score PSI | 0.10 | 0.25 | Inclusive: amber at or above 0.10; red at or above 0.25 |
| Missing / non-finite / out-of-range input share | 1% | 5% | Strictly greater than the cut-off |
| Relative change in mean predicted probability | 15% | 30% | Strictly greater than the cut-off |
| Labelled ROC-AUC drop | 0.02 | 0.04 | Strictly greater; only when labels are available |
| Calibration slope | Outside 0.85–1.15 | Outside 0.70–1.30 | Range test; red takes precedence |
| Labelled prevalence-to-mean-score gap | 3 percentage points | 8 percentage points | Strictly greater; illustrative prior-shift screen |
| Subgroup TPR-gap increase | 0.03 | 0.06 | Strictly greater; only with approved group fields **and actual recorded serving decisions** |
| API error rate | 1% | 5% | Strictly greater; only when a separately supplied, validated operational-metrics JSON is provided |
| API p95 latency | 300 ms | 1,000 ms | Strictly greater; only when a separately supplied, validated operational-metrics JSON is provided |

For PSI, values below 0.10 are green, values from 0.10 up to (but not including) 0.25 are amber, and values at or above 0.25 are red. For strict thresholds, equality remains in the lower band. The runner's range-based calibration-slope alert is amber outside the inner range and red outside the wider range. These choices are documented so an owner can explain the result and review the cut-offs explicitly.

For subgroup TPR, the runner uses the recorded `decision` value produced by the serving policy. It deliberately omits TPR-gap metrics when that field is absent; it never substitutes a generic 0.5 probability cutoff. API operational metrics are externally prepared aggregates supplied as JSON and validated for finite values and allowed ranges. The current serving API does not automatically export them to the monitor or scrape Prometheus.

Amber means investigate and document. Red means escalate for review and assess whether use should be restricted pending revalidation. The runner is advisory: it does not change model parameters, calibration, thresholds or versions.

## Reproduce the six simulations

From the repository root:

~~~bash
python -m pip install numpy==1.26.4 pandas==2.2.3 scikit-learn==1.5.2 PyYAML==6.0.2 pyarrow==18.1.0 evidently==0.4.40 pytest
export PYTHONPATH=src
pytest -q tests/unit/test_operational_psi.py tests/unit/test_simulation_scenarios.py tests/unit/test_monitor_runner.py
python scripts/simulate_drift.py --output-dir .artifacts/simulations --scenario all --rows 3000 --seed 42
~~~

Run the monitor once per scenario (the CI workflow shows the exact loop):

~~~bash
python -m monitoring.run_monitor \
  --reference .artifacts/simulations/reference.parquet \
  --current .artifacts/simulations/stable/current.parquet \
  --output-dir .artifacts/monitoring/stable \
  --thresholds config/monitoring_thresholds.yaml \
  --scenario stable \
  --simulated
~~~

Repeat with `mild_shift`, `strong_shift`, `prior_shift`, `pipeline_break` and `delayed_labels`. A red signal makes the runner exit with status 2; this is an expected outcome for selected simulated scenarios, not a workflow failure by itself.

Expected fixture behavior:

| Scenario | Construction | Required outcome |
|---|---|---|
| Stable | Same reference rows, features and scores | No amber or red alerts |
| Mild shift | Reweight the upper quarter of `LIMIT_BAL` records | `LIMIT_BAL` PSI amber; no red alerts |
| Strong shift | Resample records with `PAY_1 >= 1` | `PAY_1` PSI and score PSI red |
| Prior shift | Resample labelled defaults to 30% prevalence | Labelled prevalence/score gap alert |
| Pipeline break | Make `AGE` constant and multiply `LIMIT_BAL` by 1,000 | Red input-quality alert |
| Delayed labels | Move outcome-availability timestamps 30 days forward | No labelled metrics until labels are available |

The checked-in workflow verifies these expectations and writes one `scenario_summary.md` alongside the per-scenario `alerts.json`, `summary.json` and Evidently HTML. The summary records the scenario, simulation marker and amber/red counts. Re-running with the same seed and pinned numerical libraries reproduces the batches and expected alert categories.

## Data governance and dependencies

Labels and subgroup metrics are evaluated only when their columns are supplied and labels are available as of the evaluation timestamp. The simulation's proxy score is not a model output. For held-out input, scenario transformations are simulated resampling of that reference; that still is not live traffic.

A future real monitoring feed needs a governed feature-and-score batch, an outcome-label join for calibration/performance metrics, and approved subgroup fields where relevant. The API prediction log is not the monitoring feed: it contains prediction metadata and a keyed customer-reference digest, not raw features or plaintext customer references. The separately governed batch contains sensitive financial features; restrict access, encrypt storage and define retention before any operational use. A customer-reference hash alone would not anonymise feature values.

No production data source, notifications, secrets, deployment, automated response, retention job or live telemetry endpoint is configured by this PR. Thresholds remain provisional until independently reviewed with validation evidence.
