"""Generate clearly labelled synthetic examples of independent validation diagnostics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from validation.drift import population_stability_index, psi_interpretation
from validation.performance import (
    bootstrap_confidence_intervals,
    calculate_performance,
    gains_lift_table,
)

SYNTHETIC_LABEL = "SYNTHETIC_SIMULATION_ONLY"


def run_synthetic_examples(
    output_dir: str | Path,
    *,
    random_seed: int = 42,
    n_observations: int = 1000,
    n_resamples: int = 1000,
) -> dict[str, Any]:
    """Create deterministic synthetic diagnostics and label every output as simulated."""
    if n_observations < 100:
        raise ValueError("At least 100 synthetic observations are required.")
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive.")
    rng = np.random.default_rng(random_seed)
    signal = rng.normal(size=n_observations)
    noise = rng.normal(size=n_observations)
    sensitive = pd.DataFrame({
        "SEX": rng.choice([1, 2], size=n_observations),
        "MARRIAGE": rng.choice([1, 2, 3], size=n_observations),
        "AGE": rng.integers(21, 70, size=n_observations),
    })
    true_probability = 1.0 / (1.0 + np.exp(-(0.9 * signal + 0.15 * noise - 0.4)))
    labels = rng.binomial(1, true_probability)
    predicted_probability = np.clip(
        1.0 / (1.0 + np.exp(-(0.75 * signal + 0.1 * noise - 0.25))),
        1e-6,
        1 - 1e-6,
    )
    decisions = (predicted_probability >= 0.5).astype(int)

    performance = calculate_performance(labels, predicted_probability, threshold=0.5)
    intervals = bootstrap_confidence_intervals(
        labels,
        predicted_probability,
        n_resamples=n_resamples,
        random_seed=random_seed,
        confidence=0.95,
    )
    gains = gains_lift_table(labels, predicted_probability, n_bins=10)

    reference = rng.normal(0.0, 1.0, size=n_observations)
    simulated_current = rng.normal(0.35, 1.15, size=n_observations)
    psi_value = population_stability_index(reference, simulated_current, n_bins=10)
    psi = pd.DataFrame([{
        "source": SYNTHETIC_LABEL,
        "scenario": "simulated_current_population_shift",
        "psi": psi_value,
        "interpretation": psi_interpretation(psi_value),
        "n_reference": len(reference),
        "n_simulated_current": len(simulated_current),
    }])

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    def tagged(frame: pd.DataFrame) -> pd.DataFrame:
        result = frame.copy()
        result.insert(0, "evidence_source", SYNTHETIC_LABEL)
        return result

    outputs = []
    pd.DataFrame([{
        "evidence_source": SYNTHETIC_LABEL,
        **performance,
    }]).to_csv(destination / "synthetic_performance.csv", index=False)
    outputs.append("synthetic_performance.csv")
    tagged(intervals).to_csv(destination / "synthetic_bootstrap_intervals.csv", index=False)
    outputs.append("synthetic_bootstrap_intervals.csv")
    tagged(gains).to_csv(destination / "synthetic_gains_lift.csv", index=False)
    outputs.append("synthetic_gains_lift.csv")
    psi.to_csv(destination / "synthetic_psi.csv", index=False)
    outputs.append("synthetic_psi.csv")

    optional_modules: dict[str, str] = {}
    try:
        from validation.calibration import calibration_metrics, reliability_table
    except ImportError as error:
        optional_modules["calibration"] = f"not_run: {error.name} is not installed"
    else:
        reliability = reliability_table(labels, predicted_probability, n_bins=10)
        calibration = calibration_metrics(labels, predicted_probability, n_bins=10)
        tagged(reliability).to_csv(destination / "synthetic_reliability.csv", index=False)
        pd.DataFrame([{
            "evidence_source": SYNTHETIC_LABEL,
            **calibration,
        }]).to_csv(destination / "synthetic_calibration_metrics.csv", index=False)
        outputs.extend([
            "synthetic_reliability.csv",
            "synthetic_calibration_metrics.csv",
        ])
        optional_modules["calibration"] = "executed"

    try:
        from validation.fairness import subgroup_metrics
    except ImportError as error:
        optional_modules["fairness"] = f"not_run: {error.name} is not installed"
    else:
        subgroup, disparities = subgroup_metrics(
            labels,
            predicted_probability,
            decisions,
            sensitive,
            threshold=0.5,
            small_group_size=30,
        )
        tagged(subgroup).to_csv(destination / "synthetic_subgroup_metrics.csv", index=False)
        tagged(disparities).to_csv(
            destination / "synthetic_fairness_disparities.csv", index=False
        )
        outputs.extend([
            "synthetic_subgroup_metrics.csv",
            "synthetic_fairness_disparities.csv",
        ])
        optional_modules["fairness"] = "executed"

    manifest = {
        "evidence_source": SYNTHETIC_LABEL,
        "description": (
            "Deterministic simulated data only. This run does not use the UCI dataset, "
            "model-development artifacts, production observations or final test split."
        ),
        "random_seed": int(random_seed),
        "n_observations": int(n_observations),
        "bootstrap_valid_resamples": int(n_resamples),
        "confidence_level": 0.95,
        "operating_threshold": 0.5,
        "optional_modules": optional_modules,
        "outputs": outputs,
        "not_a_real_model_validation": True,
    }
    (destination / "synthetic_run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/synthetic_validation_examples"),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--observations", type=int, default=1000)
    parser.add_argument("--resamples", type=int, default=1000)
    args = parser.parse_args()
    manifest = run_synthetic_examples(
        args.output_dir,
        random_seed=args.seed,
        n_observations=args.observations,
        n_resamples=args.resamples,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
