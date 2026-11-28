"""Prepare a throwaway synthetic model bundle for Docker Compose smoke tests.

This writes only temporary synthetic files into the checked-out workspace. It
never uses or overwrites a real candidate model or calibration artifact.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from serving.model_loader import sha256_file  # noqa: E402
from serving.schemas import FEATURE_COLUMNS  # noqa: E402


def valid_record(seed: int) -> dict[str, int | float]:
    """Build one schema-valid synthetic record without importing pytest fixtures."""
    rng = np.random.default_rng(seed)
    record: dict[str, int | float] = {
        "LIMIT_BAL": float(80_000 + (seed % 250) * 1_000),
        "EDUCATION": int(seed % 4) + 1,
        "AGE": int(21 + seed % 55),
    }
    for name in ("PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"):
        record[name] = int(rng.integers(-2, 10))
    for name in (
        "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
        "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
    ):
        record[name] = float(rng.normal(20_000, 35_000))
    return record


def prepare(models_dir: Path, env_file: Path, request_file: Path) -> None:
    model_name = "logistic_regression"
    model_version = "docker-synthetic-demo-v1"
    model_path = models_dir / f"{model_name}.joblib"
    model_manifest_path = models_dir / f"{model_name}.manifest.json"
    calibration_dir = models_dir / "calibrated"
    calibration_path = calibration_dir / f"{model_name}_calibrator.json"
    calibration_manifest_path = (
        calibration_dir / f"{model_name}_calibration_manifest.json"
    )

    # Never overwrite real candidate artifacts or an operator's local secrets.
    if env_file.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing environment file: {env_file}"
        )
    if request_file.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing request file: {request_file}"
        )
    if models_dir.exists() and (
        not models_dir.is_dir() or any(models_dir.iterdir())
    ):
        raise FileExistsError(
            f"Refusing to overwrite files in model staging directory: {models_dir}; "
            "use a fresh, dedicated synthetic-demo directory."
        )

    models_dir.mkdir(parents=True, exist_ok=True)
    calibration_dir.mkdir(parents=True, exist_ok=True)
    env_file.parent.mkdir(parents=True, exist_ok=True)

    rows = [valid_record(index + 20_000) for index in range(300)]
    frame = pd.DataFrame(rows, columns=list(FEATURE_COLUMNS))
    labels = (
        (frame["PAY_1"] >= 2)
        | (frame["PAY_2"] >= 3)
        | (frame["LIMIT_BAL"] < 175_000)
    ).astype(int)
    if labels.nunique() != 2:
        raise RuntimeError("Synthetic Docker demo fixture must contain both classes.")

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000, random_state=42)),
        ]
    ).fit(frame, labels)
    joblib.dump(pipeline, model_path)

    model_manifest = {
        "model_name": model_name,
        "model_version": model_version,
        "artifact_filename": model_path.name,
        "artifact_sha256": sha256_file(model_path),
        "artifact_format": "sklearn.pipeline.Pipeline",
        "algorithm": "LogisticRegression",
        "dependency_versions": {
            package: version(package)
            for package in ("joblib", "numpy", "pandas", "scikit-learn")
        },
        "python_version": platform.python_version(),
        "feature_names_and_order": list(FEATURE_COLUMNS),
        "excluded_columns": ["ID", "SEX", "MARRIAGE"],
        "sensitive_attributes_excluded": ["SEX", "MARRIAGE"],
        "test_data_accessed": False,
        "synthetic_demo_only": True,
    }
    model_manifest_path.write_text(
        json.dumps(model_manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    calibration_artifact = {
        "schema_version": "creditguard.calibration.v1",
        "method": "none",
        "clip": 1e-6,
        "parameters": {},
    }
    calibration_path.write_text(
        json.dumps(calibration_artifact, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    calibration_manifest = {
        "model_name": model_name,
        "model_version": model_version,
        "original_model_sha256": sha256_file(model_path),
        "model_manifest_sha256": sha256_file(model_manifest_path),
        "feature_names_and_order": list(FEATURE_COLUMNS),
        "calibration_method": "none",
        "calibrator_artifact": calibration_path.name,
        "calibrator_sha256": sha256_file(calibration_path),
        "selected_threshold": 0.50,
        # Synthetic demo only; never an owner approval for a real candidate.
        "serving_approved": True,
        "synthetic_demo_only": True,
    }
    calibration_manifest_path.write_text(
        json.dumps(calibration_manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    demo_request = valid_record(25_001)
    demo_request["customer_reference"] = "synthetic-docker-demo-reference"
    request_file.parent.mkdir(parents=True, exist_ok=True)
    request_file.write_text(
        json.dumps(demo_request, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    env_file.write_text(
        "\n".join(
            [
                f"SERVING_ENV_FILE={env_file.resolve()}",
                f"MODEL_ARTIFACTS_DIR={models_dir.resolve()}",
                "API_KEY=creditguard-docker-smoke-only",
                f"MODEL_NAME={model_name}",
                f"MODEL_PATH=/app/models/{model_path.name}",
                f"MODEL_MANIFEST_PATH=/app/models/{model_manifest_path.name}",
                f"CALIBRATION_ARTIFACT_PATH=/app/models/calibrated/{calibration_path.name}",
                f"CALIBRATION_MANIFEST_PATH=/app/models/calibrated/{calibration_manifest_path.name}",
                "PREDICTION_LOG_PATH=/app/data/prediction_log/predictions.sqlite3",
                "CUSTOMER_REF_HASH_SALT=synthetic-docker-demo-hmac-salt",
                "RISK_BAND_LOW_MAX=0.25",
                "RISK_BAND_MEDIUM_MAX=0.60",
                "RISK_BAND_CONFIGURATION=provisional",
                "RATE_LIMIT=1000/minute",
                "MAX_REQUEST_BODY_BYTES=1048576",
                "INFERENCE_TIMEOUT_SECONDS=10",
                "PORT=18081",
                "",
            ]
        ),
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--env-file", type=Path, required=True)
    parser.add_argument("--request-file", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.models_dir, args.env_file, args.request_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
