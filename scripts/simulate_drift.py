"""Create deterministic, explicitly simulated batches for operational monitoring."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

FEATURE_COLUMNS = (
    "LIMIT_BAL", "EDUCATION", "AGE",
    "PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
)
SCENARIOS = (
    "stable",
    "mild_shift",
    "strong_shift",
    "prior_shift",
    "pipeline_break",
    "delayed_labels",
    "categorical_shift",
)
LOGGER = logging.getLogger(__name__)


def _score_features(features: pd.DataFrame) -> np.ndarray:
    """Generate a score only for the clearly synthetic fallback fixture."""
    pay = features[["PAY_1", "PAY_2", "PAY_3"]].clip(lower=0).to_numpy(dtype=float)
    limit = features["LIMIT_BAL"].to_numpy(dtype=float)
    age = features["AGE"].to_numpy(dtype=float)
    linear = (
        -2.45
        + 0.43 * pay[:, 0]
        + 0.17 * pay[:, 1]
        + 0.08 * pay[:, 2]
        + 0.012 * (age - 40.0)
        - 0.18 * (limit >= 250_000)
    )
    return 1.0 / (1.0 + np.exp(-np.clip(linear, -30.0, 30.0)))


def generate_synthetic_reference(rows: int = 6000, seed: int = 42) -> pd.DataFrame:
    """Build an obviously synthetic, reproducible reference when real artifacts are absent."""
    if rows < 100:
        raise ValueError("Synthetic reference requires at least 100 rows.")
    rng = np.random.default_rng(seed)
    frame: dict[str, np.ndarray] = {
        "LIMIT_BAL": np.maximum(
            10_000,
            np.round(rng.lognormal(mean=np.log(150_000), sigma=0.65, size=rows), -2),
        ),
        "EDUCATION": rng.choice([1, 2, 3, 4], size=rows, p=[0.35, 0.48, 0.12, 0.05]),
        "AGE": rng.integers(21, 76, size=rows),
    }
    pay_values = np.asarray([-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    pay_weights = np.asarray(
        [0.05, 0.07, 0.30, 0.22, 0.12, 0.08, 0.05, 0.04, 0.025, 0.02, 0.012, 0.008]
    )
    pay_weights = pay_weights / pay_weights.sum()
    for month in range(1, 7):
        frame[f"PAY_{month}"] = rng.choice(pay_values, size=rows, p=pay_weights)
    for month in range(1, 7):
        frame[f"BILL_AMT{month}"] = rng.normal(
            loc=45_000 + 0.12 * frame["LIMIT_BAL"],
            scale=55_000,
            size=rows,
        ).round(2)
        frame[f"PAY_AMT{month}"] = rng.gamma(shape=1.6, scale=12_000, size=rows).round(2)
    features = pd.DataFrame(frame, columns=list(FEATURE_COLUMNS))
    scores = _score_features(features)
    labels = rng.binomial(1, scores)
    now = datetime.now(timezone.utc)
    result = features.copy()
    result["predicted_probability"] = scores
    result["model_version"] = "synthetic-monitor-fixture-v1"
    result["scored_at_utc"] = now.isoformat()
    result["y_true"] = labels
    result["label_available_at"] = (now - timedelta(days=31)).isoformat()
    result["simulation_source"] = "synthetic_fixture"
    return result


def load_reference(path: Path | str) -> pd.DataFrame:
    """Read held-out features, offline scores and (when available) labels."""
    source = Path(path)
    if source.suffix.lower() == ".parquet":
        frame = pd.read_parquet(source)
    elif source.suffix.lower() in {".csv", ".txt"}:
        frame = pd.read_csv(source)
    else:
        raise ValueError("Reference input must be a Parquet or CSV file.")
    if "probability" in frame.columns and "predicted_probability" not in frame.columns:
        frame = frame.rename(columns={"probability": "predicted_probability"})
    required = set(FEATURE_COLUMNS) | {
        "predicted_probability",
        "model_version",
        "scored_at_utc",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(
            "Held-out reference must contain all 21 features, actual offline model "
            "scores, model_version and scored_at_utc; "
            f"missing={sorted(missing)}. Do not substitute synthetic scores."
        )
    if frame.empty:
        raise ValueError("Held-out reference file is empty.")
    scores = pd.to_numeric(frame["predicted_probability"], errors="coerce")
    if scores.isna().any() or not np.isfinite(scores).all() or not scores.between(0, 1).all():
        raise ValueError("Offline model scores must be finite probabilities within [0, 1].")
    if "y_true" in frame and frame["y_true"].notna().any():
        labels = pd.to_numeric(frame["y_true"], errors="coerce").dropna()
        if not set(labels.unique()).issubset({0, 1}):
            raise ValueError("Held-out labels must be binary.")
    frame = frame.copy()
    frame["simulation_source"] = "held_out_reference_simulation"
    return frame


def _sample(
    frame: pd.DataFrame,
    rng: np.random.Generator,
    weights: np.ndarray | None = None,
    size: int | None = None,
) -> pd.DataFrame:
    """Sample a batch with replacement to create a shifted population."""
    positions = rng.choice(len(frame), size=size or len(frame), replace=True, p=weights)
    return frame.iloc[positions].reset_index(drop=True).copy()


def _resample_prior(
    frame: pd.DataFrame,
    rng: np.random.Generator,
    prevalence: float = 0.30,
) -> pd.DataFrame:
    if "y_true" not in frame or frame["y_true"].isna().any():
        raise ValueError("Prior-shift scenario requires held-out labels.")
    labels = pd.to_numeric(frame["y_true"], errors="coerce").astype(int)
    defaults = frame.loc[labels == 1]
    nondefaults = frame.loc[labels == 0]
    if defaults.empty or nondefaults.empty:
        raise ValueError("Prior-shift scenario requires both target classes.")
    default_count = int(round(len(frame) * prevalence))
    nondefault_count = len(frame) - default_count
    parts = [
        _sample(defaults, rng, size=default_count),
        _sample(nondefaults, rng, size=nondefault_count),
    ]
    return pd.concat(parts, ignore_index=True).sample(
        frac=1.0,
        random_state=int(rng.integers(0, 2**31 - 1)),
    ).reset_index(drop=True)


def create_scenario(
    reference: pd.DataFrame,
    scenario: str,
    *,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate one simulation without altering the supplied reference."""
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario {scenario!r}; choose from {SCENARIOS}.")
    missing = set(FEATURE_COLUMNS) - set(reference.columns)
    if missing:
        raise ValueError(f"Reference is missing features: {sorted(missing)}")
    rng = np.random.default_rng(seed)
    base = reference.reset_index(drop=True).copy()

    if scenario == "stable":
        current = base.copy()
    elif scenario == "mild_shift":
        limit = pd.to_numeric(base["LIMIT_BAL"], errors="coerce").to_numpy(dtype=float)
        cutoff = float(np.quantile(limit, 0.75))
        weights = np.where(limit >= cutoff, 2.0, 1.0).astype(float)
        weights /= weights.sum()
        current = _sample(base, rng, weights)
    elif scenario == "strong_shift":
        delayed = base.loc[pd.to_numeric(base["PAY_1"], errors="coerce") >= 1]
        if delayed.empty:
            raise ValueError("Strong-shift scenario requires PAY_1 delayed observations.")
        current = _sample(delayed, rng)
    elif scenario == "prior_shift":
        current = _resample_prior(base, rng, prevalence=0.30)
        if int(pd.to_numeric(current["y_true"]).sum()) != int(round(len(current) * 0.30)):
            raise RuntimeError("Prior-shift resampling did not achieve the requested prevalence.")
        current["label_available_at"] = (
            datetime.now(timezone.utc) - timedelta(days=31)
        ).isoformat()
    elif scenario == "pipeline_break":
        current = _sample(base, rng)
        current["AGE"] = 50
        current["LIMIT_BAL"] = pd.to_numeric(current["LIMIT_BAL"], errors="coerce") * 1000.0
    elif scenario == "categorical_shift":
        current = _sample(base, rng)
        current["EDUCATION"] = rng.choice(
            [1, 2, 3, 4], size=len(current), p=[0.08, 0.72, 0.15, 0.05]
        )
        current = current.drop(
            columns=[name for name in ("y_true", "label_available_at") if name in current]
        )
    else:
        current = _sample(base, rng)
        current["label_available_at"] = (
            datetime.now(timezone.utc) + timedelta(days=30)
        ).isoformat()

    current["simulation_source"] = (
        str(base["simulation_source"].iloc[0])
        if "simulation_source" in base
        else "held_out_reference_simulation"
    )
    current["simulation_scenario"] = scenario
    return current.reset_index(drop=True)


def write_simulations(
    output_dir: Path | str,
    *,
    reference_path: Path | str | None = None,
    rows: int = 6000,
    seed: int = 42,
    scenarios: tuple[str, ...] = SCENARIOS,
) -> dict[str, Path]:
    """Persist reference and scenario batches as workflow-downloadable Parquet files."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    reference = (
        load_reference(reference_path)
        if reference_path
        else generate_synthetic_reference(rows=rows, seed=seed)
    )
    if "predicted_probability" not in reference:
        raise ValueError("A model score column is required for monitoring simulations.")
    if any(name in {"prior_shift", "delayed_labels"} for name in scenarios):
        if "y_true" not in reference or reference["y_true"].isna().any():
            raise ValueError("Prior and delayed-label scenarios require held-out target labels.")
    reference_file = root / "reference.parquet"
    reference.to_parquet(reference_file, index=False)
    written: dict[str, Path] = {"reference": reference_file}
    for index, name in enumerate(scenarios):
        current = create_scenario(reference, name, seed=seed + index)
        scenario_dir = root / name
        scenario_dir.mkdir(parents=True, exist_ok=True)
        current_path = scenario_dir / "current.parquet"
        current.to_parquet(current_path, index=False)
        metadata = {
            "scenario": name,
            "simulated": True,
            "source": str(reference_path) if reference_path else "synthetic_fixture",
            "rows": len(current),
            "seed": seed + index,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "label_delay_days": 30 if name == "delayed_labels" else 0,
        }
        metadata_path = scenario_dir / "scenario.json"
        metadata_path.write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        written[name] = current_path
    return written


def main() -> int:
    """Generate one or all deterministic simulation scenarios."""
    parser = argparse.ArgumentParser(
        description="Generate clearly labelled CreditGuard monitoring simulations."
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reference-path", type=Path)
    parser.add_argument("--scenario", choices=(*SCENARIOS, "all"), default="all")
    parser.add_argument("--rows", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    scenarios = SCENARIOS if args.scenario == "all" else (args.scenario,)
    outputs = write_simulations(
        args.output_dir,
        reference_path=args.reference_path,
        rows=args.rows,
        seed=args.seed,
        scenarios=scenarios,
    )
    for name, path in outputs.items():
        LOGGER.info("%s: %s", name, path)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    raise SystemExit(main())
