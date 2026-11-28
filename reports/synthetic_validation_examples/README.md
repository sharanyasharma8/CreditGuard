# Synthetic validation examples

Generate reproducible synthetic demonstrations from the repository root:

```bash
PYTHONPATH=src python scripts/run_validation_examples.py \
  --seed 42 \
  --observations 1000 \
  --resamples 1000 \
  --output-dir reports/synthetic_validation_examples
```

The runner always writes performance, bootstrap, gains/lift and PSI outputs plus a JSON manifest. Calibration and subgroup/fairness files are added when their optional dependencies are installed. Every output is labelled `SYNTHETIC_SIMULATION_ONLY`.

These files demonstrate calculation behavior only. They are not model-development outputs, UCI cohort findings, production monitoring measurements, evidence of population stability, or final test-set results. The runner does not access the UCI dataset or any saved model artifact, and it does not create findings.
