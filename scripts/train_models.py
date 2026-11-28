"""Run the complete candidate-model training workflow."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from development.data import load_and_split_data  # noqa: E402
from development.train import load_params, run_training_from_splits  # noqa: E402

LOGGER = logging.getLogger(__name__)


def main() -> int:
    """Load prepared splits, train all candidates and report artifact locations."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    params_path = PROJECT_ROOT / "params.yaml"
    params = load_params(params_path)
    splits = load_and_split_data(params_path=params_path)
    result = run_training_from_splits(splits, params, PROJECT_ROOT)

    if set(result.results) != {"logistic_regression", "random_forest", "xgboost"}:
        raise RuntimeError("The training workflow did not fit all three candidate models.")

    for name, model_result in result.results.items():
        LOGGER.info("%s best parameters: %s", name, model_result.best_params)
        LOGGER.info("%s CV metrics: %s", name, model_result.cv_metrics)
        LOGGER.info("%s model: %s", name, model_result.artifact_path)
        LOGGER.info("%s manifest: %s", name, model_result.manifest_path)

    LOGGER.info("Model comparison: %s", result.comparison_path)
    LOGGER.info("Validation predictions: %s", result.validation_predictions_path)
    LOGGER.info("Experiment: %s", result.experiment_name)
    LOGGER.info("Tracking URI: %s", result.tracking_uri)
    LOGGER.info("Parent run: %s", result.parent_run_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
