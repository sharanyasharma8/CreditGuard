"""Reproducible CreditGuard data preparation and split interfaces."""

from __future__ import annotations

import hashlib
import json
import logging
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from common.data_schemas import (
    BILL_COLUMNS,
    ID_COLUMN,
    MODEL_FEATURE_COLUMNS,
    REPAYMENT_MODEL_COLUMNS,
    REPAYMENT_SOURCE_COLUMNS,
    SENSITIVE_COLUMNS,
    SOURCE_COLUMNS,
    TARGET_COLUMN,
    validate_model_input,
    validate_raw_dataset,
    validate_sensitive_attributes,
    validate_target,
)

LOGGER = logging.getLogger(__name__)
RAW_WORKBOOK_NAME = "default of credit card clients.xls"
TARGET_ALIASES = {
    "default.payment.next.month": TARGET_COLUMN,
    "default_payment_next_month": TARGET_COLUMN,
}
SOURCE_TO_MODEL_REPAYMENT_MAPPING = dict(
    zip(REPAYMENT_SOURCE_COLUMNS, REPAYMENT_MODEL_COLUMNS, strict=True)
)
SPLIT_NAMES = ("train", "validation", "test")
DEFAULT_SPLIT_FRACTIONS = {"train": 0.60, "validation": 0.20, "test": 0.20}


@dataclass(frozen=True)
class PreparedDataset:
    """Prepared, aligned model features, target, fairness fields and lineage."""

    X: pd.DataFrame
    y: pd.Series
    sensitive_attributes: pd.DataFrame
    duplicate_group_ids: pd.Series
    recoding_log: dict[str, dict[str, int]]
    negative_bill_counts: dict[str, int]
    source_column_mapping: dict[str, str]
    duplicate_summary: dict[str, int]
    source_dataframe_sha256: str


@dataclass(frozen=True)
class DataSplits:
    """Stable train/validation/test data contract for model development."""

    X_train: pd.DataFrame
    X_validation: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_validation: pd.Series
    y_test: pd.Series
    sensitive_train: pd.DataFrame
    sensitive_validation: pd.DataFrame
    sensitive_test: pd.DataFrame
    duplicate_group_ids_train: pd.Series
    duplicate_group_ids_validation: pd.Series
    duplicate_group_ids_test: pd.Series
    duplicate_summary: dict[str, int]
    indices: dict[str, tuple[Any, ...]]
    hashes: dict[str, str]
    summary: pd.DataFrame
    split_manifest_path: Path | None
    split_indices_path: Path | None
    strategy: str

    @property
    def feature_columns(self) -> tuple[str, ...]:
        """Return the canonical model-feature order used by every split."""
        return tuple(self.X_train.columns)


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _read_params(params: dict[str, Any] | Path | str | None = None) -> dict[str, Any]:
    if isinstance(params, dict):
        return params
    path = Path(params) if params is not None else _project_root() / "params.yaml"
    if not path.is_absolute():
        path = _project_root() / path
    if not path.is_file():
        raise FileNotFoundError(f"CreditGuard parameter file not found: {path}")
    try:
        import yaml
    except ImportError as error:
        raise ImportError("PyYAML is required to read params.yaml.") from error
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    if not isinstance(config, dict):
        raise ValueError("params.yaml must contain a YAML mapping at its root.")
    return config


def _resolve_path(path: Path | str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else _project_root() / candidate


def normalise_source_column_names(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize source headers without changing source values."""
    result = frame.copy(deep=True)
    result.columns = [str(column).strip() for column in result.columns]
    aliases = {
        column: TARGET_ALIASES[column]
        for column in result.columns
        if column in TARGET_ALIASES
    }
    return result.rename(columns=aliases) if aliases else result


def load_raw_dataset(
    raw_path: Path | str | None = None,
    *,
    params: dict[str, Any] | Path | str | None = None,
) -> pd.DataFrame:
    """Load the original UCI workbook through the shared data-audit loader."""
    config = _read_params(params)
    configured_path = config.get("data", {}).get("raw_path", "data/raw/")
    source = _resolve_path(raw_path or configured_path)
    if source.is_dir() or not source.suffix:
        source = source / RAW_WORKBOOK_NAME
    if not source.is_file():
        raise FileNotFoundError(
            f"Raw UCI workbook not found at {source}. Run scripts/download_data.py first."
        )
    try:
        from common.data_audit import load_uci_excel
    except ImportError as error:  # pragma: no cover - package layout error
        raise ImportError(
            "Could not import common.data_audit.load_uci_excel. "
            "Check that src is on the Python path."
        ) from error
    LOGGER.info("Loading read-only UCI workbook from %s", source)
    return load_uci_excel(source)


def _json_value(value: Any) -> Any:
    """Convert scalar values into stable JSON-compatible values."""
    if pd.isna(value):
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return format(float(value), ".17g")
    return value if isinstance(value, (str, bool)) or value is None else str(value)


def _row_digest(row: pd.Series) -> str:
    values = [_json_value(value) for value in row.tolist()]
    payload = json.dumps(values, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _dataframe_digest(frame: pd.DataFrame) -> str:
    """Hash ordered columns, source indices and source values."""
    digest = hashlib.sha256()
    header = {
        "columns": [str(column) for column in frame.columns],
        "index_name": frame.index.name,
    }
    digest.update(json.dumps(header, sort_keys=True).encode("utf-8"))
    for index, row in frame.iterrows():
        digest.update(json.dumps(_json_value(index)).encode("utf-8"))
        digest.update(_row_digest(row).encode("ascii"))
    return digest.hexdigest()


def _negative_bill_counts(frame: pd.DataFrame) -> dict[str, int]:
    return {
        name: int((pd.to_numeric(frame[name], errors="coerce") < 0).sum())
        for name in BILL_COLUMNS
    }


def _validate_source(frame: pd.DataFrame) -> pd.DataFrame:
    working = normalise_source_column_names(frame)
    if working.empty:
        raise ValueError("The source dataset contains no observations.")
    if not working.index.is_unique:
        raise ValueError("Source DataFrame index must be unique to preserve row lineage.")
    missing = [name for name in SOURCE_COLUMNS if name not in working.columns]
    extra = [name for name in working.columns if name not in SOURCE_COLUMNS]
    if missing or extra:
        raise ValueError(f"Source columns mismatch; missing={missing}, unexpected={extra}.")
    return validate_raw_dataset(working)


def _duplicate_groups(
    features: pd.DataFrame,
    target: pd.Series,
) -> tuple[pd.Series, dict[str, int]]:
    """Hash final model inputs and audit duplicate groups and label conflicts."""
    group_ids = features.apply(_row_digest, axis=1).rename("duplicate_group_id")
    sizes = group_ids.value_counts()
    labels = pd.DataFrame({"group_id": group_ids, "target": target})
    label_counts = labels.groupby("group_id")["target"].nunique()
    duplicate_sizes = sizes[sizes > 1]
    conflict_sizes = sizes.loc[label_counts[label_counts > 1].index]
    duplicate_rows = int((duplicate_sizes - 1).sum())
    conflict_rows = int(conflict_sizes.sum())
    summary = {
        "feature_duplicate_groups": int(len(duplicate_sizes)),
        "feature_duplicate_rows": int(duplicate_sizes.sum()),
        "feature_duplicate_rows_after_first": duplicate_rows,
        "conflicting_target_groups": int(len(conflict_sizes)),
        "conflicting_target_rows": conflict_rows,
        "conflicting_target_rows_after_first": int((conflict_sizes - 1).sum()),
        # Keep the previous summary keys available to existing consumers.
        "duplicate_groups": int(len(duplicate_sizes)),
        "duplicate_rows_after_first": duplicate_rows,
    }
    return group_ids, summary

def _recode_categories(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict[str, int]]]:
    working = frame.copy(deep=True)
    counts: dict[str, dict[str, int]] = {"EDUCATION": {}, "MARRIAGE": {}}
    for value in (0, 5, 6):
        mask = working["EDUCATION"] == value
        counts["EDUCATION"][str(value)] = int(mask.sum())
        working.loc[mask, "EDUCATION"] = 4
    marriage_zero = working["MARRIAGE"] == 0
    counts["MARRIAGE"]["0"] = int(marriage_zero.sum())
    working.loc[marriage_zero, "MARRIAGE"] = 3
    return working, counts


def prepare_dataset(frame: pd.DataFrame) -> PreparedDataset:
    """Prepare X, y and aligned subgroup fields without changing raw input."""
    source = _validate_source(frame)
    working, recoding_log = _recode_categories(source)
    working = working.rename(columns={"PAY_0": "PAY_1"})

    X = working.loc[:, list(MODEL_FEATURE_COLUMNS)].copy()
    y = working.loc[:, TARGET_COLUMN].copy().rename(TARGET_COLUMN)
    duplicate_ids, duplicate_summary = _duplicate_groups(X, y)
    sensitive = working.loc[:, list(SENSITIVE_COLUMNS)].copy()
    validate_model_input(X)
    validate_target(y)
    validate_sensitive_attributes(sensitive)
    if not (X.index.equals(y.index) and X.index.equals(sensitive.index)):
        raise RuntimeError("Prepared feature, target and sensitive indices do not align.")

    source_mapping = {name: name for name in SOURCE_COLUMNS}
    source_mapping.update(SOURCE_TO_MODEL_REPAYMENT_MAPPING)
    return PreparedDataset(
        X=X,
        y=y,
        sensitive_attributes=sensitive,
        duplicate_group_ids=duplicate_ids,
        recoding_log=recoding_log,
        negative_bill_counts=_negative_bill_counts(working),
        source_column_mapping=source_mapping,
        duplicate_summary=duplicate_summary,
        source_dataframe_sha256=_dataframe_digest(source),
    )




def _group_members(group_values: np.ndarray) -> dict[str, list[int]]:
    """Return source-row positions grouped by processed feature hash."""
    groups: dict[str, list[int]] = defaultdict(list)
    for position, group_id in enumerate(group_values):
        groups[str(group_id)].append(position)
    return dict(groups)


def _group_target_counts(
    group_map: dict[str, list[int]],
    y_values: np.ndarray,
) -> dict[str, dict[Any, int]]:
    """Count target labels within each complete feature group."""
    result = {}
    for group_id, members in group_map.items():
        labels, amounts = np.unique(y_values[members], return_counts=True)
        result[group_id] = {
            label: int(amount)
            for label, amount in zip(labels, amounts, strict=True)
        }
    return result


def _allocation_score(
    counts: dict[str, dict[Any, int]],
    targets: dict[str, dict[Any, float]],
    labels: list[Any],
) -> float:
    """Measure target-count deviation across the requested partitions."""
    return sum(
        (
            (counts[name][label] - targets[name][label])
            / max(targets[name][label], 1.0)
        )
        ** 2
        for name in SPLIT_NAMES
        for label in labels
    )


def _choose_group_split(
    label_counts: dict[Any, int],
    targets: dict[str, dict[Any, float]],
    counts: dict[str, dict[Any, int]],
    labels: list[Any],
    rng: np.random.Generator,
) -> str:
    """Choose the split that best preserves per-class target proportions."""
    candidates = []
    for name in SPLIT_NAMES:
        proposed = {split: counts[split].copy() for split in SPLIT_NAMES}
        for label, amount in label_counts.items():
            proposed[name][label] += amount
        candidates.append(
            (_allocation_score(proposed, targets, labels), float(rng.random()), name)
        )
    return min(candidates)[2]


def _allocate_conflicting_groups(
    group_map: dict[str, list[int]],
    group_counts: dict[str, dict[Any, int]],
    targets: dict[str, dict[Any, float]],
    counts: dict[str, dict[Any, int]],
    allocated: dict[str, list[int]],
    labels: list[Any],
    rng: np.random.Generator,
) -> None:
    """Place mixed-label groups intact before assigning single-label groups."""
    group_ids = [
        group_id for group_id, values in group_counts.items() if len(values) > 1
    ]
    ties = {group_id: float(rng.random()) for group_id in group_ids}
    group_ids.sort(key=lambda value: (-len(group_map[value]), ties[value]))
    for group_id in group_ids:
        label_counts = group_counts[group_id]
        chosen = _choose_group_split(label_counts, targets, counts, labels, rng)
        allocated[chosen].extend(group_map[group_id])
        for label, amount in label_counts.items():
            counts[chosen][label] += amount


def _allocate_repeated_groups(
    label: Any,
    group_map: dict[str, list[int]],
    group_counts: dict[str, dict[Any, int]],
    targets: dict[str, dict[Any, float]],
    counts: dict[str, dict[Any, int]],
    allocated: dict[str, list[int]],
    labels: list[Any],
    rng: np.random.Generator,
) -> None:
    """Assign multi-row groups with one target label without splitting them."""
    group_ids = [
        group_id
        for group_id, values in group_counts.items()
        if len(group_map[group_id]) > 1 and len(values) == 1 and label in values
    ]
    ties = {group_id: float(rng.random()) for group_id in group_ids}
    group_ids.sort(key=lambda value: (-len(group_map[value]), ties[value]))
    for group_id in group_ids:
        members = group_map[group_id]
        chosen = _choose_group_split(
            {label: len(members)}, targets, counts, labels, rng
        )
        allocated[chosen].extend(members)
        counts[chosen][label] += len(members)


def _allocate_singleton_class(
    positions: list[int],
    target_counts: dict[str, float],
    current_counts: dict[str, int],
    rng: np.random.Generator,
) -> dict[str, list[int]]:
    """Assign one-row feature groups to remaining per-split class targets."""
    shuffled = rng.permutation(positions).tolist()
    remaining = {
        name: max(target_counts[name] - current_counts[name], 0.0)
        for name in SPLIT_NAMES
    }
    if sum(remaining.values()) == 0:
        remaining = {name: 1.0 for name in SPLIT_NAMES}
    total_weight = sum(remaining.values())
    raw = {
        name: len(shuffled) * remaining[name] / total_weight
        for name in SPLIT_NAMES
    }
    counts = {name: int(np.floor(raw[name])) for name in SPLIT_NAMES}
    remainder = len(shuffled) - sum(counts.values())
    ties = {name: float(rng.random()) for name in SPLIT_NAMES}
    order = sorted(
        SPLIT_NAMES,
        key=lambda name: (raw[name] - counts[name], ties[name]),
        reverse=True,
    )
    for name in order[:remainder]:
        counts[name] += 1
    allocated: dict[str, list[int]] = {}
    cursor = 0
    for name in SPLIT_NAMES:
        stop = cursor + counts[name]
        allocated[name] = [int(value) for value in shuffled[cursor:stop]]
        cursor = stop
    return allocated


def _allocate_singleton_groups(
    label: Any,
    group_map: dict[str, list[int]],
    group_counts: dict[str, dict[Any, int]],
    targets: dict[str, dict[Any, float]],
    counts: dict[str, dict[Any, int]],
    allocated: dict[str, list[int]],
    rng: np.random.Generator,
) -> None:
    """Fill remaining class targets with one-row feature groups."""
    positions = [
        members[0]
        for group_id, members in group_map.items()
        if len(members) == 1 and group_counts[group_id].get(label) == 1
    ]
    if not positions:
        return
    class_targets = {name: targets[name][label] for name in SPLIT_NAMES}
    class_counts = {name: counts[name][label] for name in SPLIT_NAMES}
    assignments = _allocate_singleton_class(
        positions, class_targets, class_counts, rng
    )
    for name in SPLIT_NAMES:
        allocated[name].extend(assignments[name])
        counts[name][label] += len(assignments[name])


def _validate_group_allocation(
    allocated: dict[str, list[int]],
    counts: dict[str, dict[Any, int]],
    labels: list[Any],
) -> None:
    """Require non-empty splits with every target class represented."""
    for name in SPLIT_NAMES:
        if not allocated[name]:
            raise ValueError(f"Group allocation produced an empty {name} split.")
        if any(counts[name][label] == 0 for label in labels):
            raise ValueError(
                f"Group allocation could not place every target class in {name}."
            )


def _allocate_group_positions(
    y_values: np.ndarray,
    group_values: np.ndarray,
    fractions: dict[str, float],
    seed: int,
) -> dict[str, list[int]]:
    """Allocate complete processed-feature groups with stratified class targets."""
    rng = np.random.default_rng(seed)
    group_map = _group_members(group_values)
    group_counts = _group_target_counts(group_map, y_values)
    labels = list(np.unique(y_values))
    if len(group_map) < len(SPLIT_NAMES):
        raise ValueError("At least three independent feature groups are required.")
    for label in labels:
        independent = sum(label in values for values in group_counts.values())
        if independent < len(SPLIT_NAMES):
            raise ValueError(
                f"Target class {label!r} occurs in fewer than three feature groups."
            )

    class_totals = {
        label: int(np.count_nonzero(y_values == label)) for label in labels
    }
    targets = {
        name: {label: class_totals[label] * fractions[name] for label in labels}
        for name in SPLIT_NAMES
    }
    counts = {name: {label: 0 for label in labels} for name in SPLIT_NAMES}
    allocated = {name: [] for name in SPLIT_NAMES}

    _allocate_conflicting_groups(
        group_map, group_counts, targets, counts, allocated, labels, rng
    )
    for label in labels:
        _allocate_repeated_groups(
            label, group_map, group_counts, targets, counts, allocated, labels, rng
        )
        _allocate_singleton_groups(
            label, group_map, group_counts, targets, counts, allocated, rng
        )
    _validate_group_allocation(allocated, counts, labels)
    return {name: sorted(values) for name, values in allocated.items()}

def _membership_hash(indices: tuple[Any, ...]) -> str:
    values = [_json_value(value) for value in indices]
    values.sort(key=lambda value: json.dumps(value, sort_keys=True))
    payload = json.dumps(values, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _distribution(values: pd.Series) -> dict[str, Any]:
    counts = values.value_counts(dropna=False).sort_index()
    return {
        str(value): {"count": int(count), "proportion": float(count / len(values))}
        for value, count in counts.items()
    }


def _split_manifest_entries(
    prepared: PreparedDataset,
    positions: dict[str, list[int]],
    fractions: dict[str, float],
    hashes: dict[str, str],
) -> tuple[dict[str, Any], pd.DataFrame]:
    original = prepared.X.index.to_list()
    splits = {}
    rows = []
    for name in SPLIT_NAMES:
        indices = tuple(original[position] for position in positions[name])
        target = prepared.y.iloc[positions[name]]
        splits[name] = {
            "row_count": len(indices),
            "requested_share": fractions[name],
            "actual_share": len(indices) / len(prepared.X),
            "target_distribution": _distribution(target),
            "membership_sha256": hashes[name],
            "source_row_indices": [_json_value(value) for value in indices],
        }
        rows.extend(
            {
                "source_row_index": _json_value(original[position]),
                "split": name,
                "duplicate_group_id": prepared.duplicate_group_ids.iloc[position],
            }
            for position in positions[name]
        )
    return splits, pd.DataFrame(rows)


def _build_split_manifest(
    prepared: PreparedDataset,
    positions: dict[str, list[int]],
    fractions: dict[str, float],
    seed: int,
    strategy: str,
    hashes: dict[str, str],
    summary: pd.DataFrame,
) -> tuple[dict[str, Any], pd.DataFrame]:
    splits, rows = _split_manifest_entries(prepared, positions, fractions, hashes)
    manifest = {
        "manifest_version": 2,
        "target_column": TARGET_COLUMN,
        "row_count": len(prepared.X),
        "random_seed": seed,
        "requested_split_fractions": fractions,
        "strategy": strategy,
        "duplicate_policy": (
            "retain_all_rows_and_keep_each_processed_model_feature_group_within_one_split"
        ),
        "duplicate_group_key_columns": list(MODEL_FEATURE_COLUMNS),
        "duplicate_group_key_excludes": [ID_COLUMN, TARGET_COLUMN, *SENSITIVE_COLUMNS],
        "duplicate_summary": prepared.duplicate_summary,
        "source_dataframe_sha256": prepared.source_dataframe_sha256,
        "source_to_prepared_column_mapping": prepared.source_column_mapping,
        "category_recoding_counts": prepared.recoding_log,
        "negative_bill_rows_by_column": prepared.negative_bill_counts,
        "negative_bill_amounts_preserved": True,
        "repayment_status_treatment": (
            "PAY codes remain ordinal status categories. "
            "Unspecified code meanings are assumptions."
        ),
        "sensitive_attributes_excluded_from_model_features": list(SENSITIVE_COLUMNS),
        "splits": splits,
        "stratification_summary": summary.to_dict(orient="records"),
        "all_rows_assigned_once": True,
        "split_overlap": False,
        "feature_group_overlap": False,
    }
    return manifest, rows

def _write_split_artifacts(
    output_dir: Path,
    manifest: dict[str, Any],
    index_rows: pd.DataFrame,
    summary: pd.DataFrame,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "split_manifest.json"
    indices_path = output_dir / "split_indices.csv"
    manifest_tmp = manifest_path.with_suffix(".json.tmp")
    indices_tmp = indices_path.with_suffix(".csv.tmp")
    manifest_tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    index_rows.to_csv(indices_tmp, index=False)
    manifest_tmp.replace(manifest_path)
    indices_tmp.replace(indices_path)
    summary.to_csv(output_dir / "split_summary.csv", index=False)
    return manifest_path, indices_path


def _split_settings(
    config: dict[str, Any],
    output_dir: Path | str | None,
) -> tuple[dict[str, float], int, Path | None]:
    split = config.get("split", {})
    fractions = {
        "train": float(split.get("train_size", DEFAULT_SPLIT_FRACTIONS["train"])),
        "validation": float(
            split.get("validation_size", DEFAULT_SPLIT_FRACTIONS["validation"])
        ),
        "test": float(split.get("test_size", DEFAULT_SPLIT_FRACTIONS["test"])),
    }
    if any(share <= 0 or share >= 1 for share in fractions.values()):
        raise ValueError("Each split fraction must be greater than 0 and less than 1.")
    if not np.isclose(sum(fractions.values()), 1.0, atol=1e-9):
        raise ValueError(f"Split fractions must sum to 1.0; received {fractions}.")
    if split.get("stratify", True) is not True:
        raise ValueError("CreditGuard requires stratified train/validation/test splitting.")
    seed = int(config.get("reproducibility", {}).get("random_seed", 42))
    if split.get("save_indices", True):
        path = output_dir or config.get("data", {}).get("processed_path", "data/processed/")
        return fractions, seed, _resolve_path(path)
    return fractions, seed, None


def _validate_prepared(prepared: PreparedDataset) -> None:
    validate_model_input(prepared.X)
    validate_target(prepared.y)
    validate_sensitive_attributes(prepared.sensitive_attributes)
    frames = (prepared.y, prepared.sensitive_attributes, prepared.duplicate_group_ids)
    if any(not prepared.X.index.equals(frame.index) for frame in frames):
        raise ValueError("Features, target, sensitive fields and duplicate groups must align.")
    if len(prepared.X) < 10:
        raise ValueError("At least 10 observations are required for a 60/20/20 split.")
    class_counts = prepared.y.value_counts()
    if len(class_counts) < 2 or (class_counts < len(SPLIT_NAMES)).any():
        raise ValueError("Each target class must have enough records for all three splits.")
    if prepared.X.index.has_duplicates:
        raise ValueError("Prepared source-row indices must be unique.")


def _validate_split_positions(
    prepared: PreparedDataset,
    positions: dict[str, list[int]],
) -> None:
    flat = [position for name in SPLIT_NAMES for position in positions[name]]
    if sorted(flat) != list(range(len(prepared.X))):
        raise RuntimeError("Split allocation did not assign every source row exactly once.")
    for i, left in enumerate(SPLIT_NAMES):
        for right in SPLIT_NAMES[i + 1 :]:
            if set(positions[left]).intersection(positions[right]):
                raise RuntimeError("Split allocation contains overlapping row positions.")
    assigned = {}
    group_values = prepared.duplicate_group_ids.to_numpy()
    for name in SPLIT_NAMES:
        for position in positions[name]:
            group = str(group_values[position])
            previous = assigned.setdefault(group, name)
            if previous != name:
                raise RuntimeError("A processed feature group crossed split boundaries.")


def _build_split_summary(
    prepared: PreparedDataset,
    positions: dict[str, list[int]],
    hashes: dict[str, str],
    fractions: dict[str, float],
) -> pd.DataFrame:
    """Report actual split counts and deviations from requested stratification."""
    total_rows = len(prepared.X)
    total_defaults = int((prepared.y == 1).sum())
    global_default_rate = float(prepared.y.mean())
    rows = []
    for name in SPLIT_NAMES:
        selected = positions[name]
        target = prepared.y.iloc[selected]
        group_ids = prepared.duplicate_group_ids.iloc[selected]
        group_table = pd.DataFrame(
            {"group_id": group_ids.to_numpy(), "target": target.to_numpy()}
        )
        group_sizes = group_table.groupby("group_id").size()
        target_labels = group_table.groupby("group_id")["target"].nunique()
        feature_duplicates = group_sizes[group_sizes > 1]
        conflict_ids = target_labels[target_labels > 1].index
        conflict_sizes = group_sizes.loc[group_sizes.index.intersection(conflict_ids)]
        default_rate = float(target.mean())
        rows.append(
            {
                "split": name,
                "row_count": len(selected),
                "requested_row_count": total_rows * fractions[name],
                "row_count_deviation": len(selected) - total_rows * fractions[name],
                "share_of_dataset": len(selected) / total_rows,
                "default_count": int((target == 1).sum()),
                "requested_default_count": total_defaults * fractions[name],
                "default_count_deviation": (
                    int((target == 1).sum()) - total_defaults * fractions[name]
                ),
                "non_default_count": int((target == 0).sum()),
                "default_rate": default_rate,
                "global_default_rate": global_default_rate,
                "default_rate_deviation_pp": (
                    default_rate - global_default_rate
                ) * 100,
                "feature_duplicate_groups": int(len(feature_duplicates)),
                "conflicting_target_groups": int(len(conflict_sizes)),
                "membership_sha256": hashes[name],
            }
        )
    return pd.DataFrame(rows)

def _make_data_splits(
    prepared: PreparedDataset,
    positions: dict[str, list[int]],
    indices: dict[str, tuple[Any, ...]],
    hashes: dict[str, str],
    summary: pd.DataFrame,
    manifest_path: Path | None,
    indices_path: Path | None,
    strategy: str,
) -> DataSplits:
    def features(name: str) -> pd.DataFrame:
        return prepared.X.iloc[positions[name]].copy()

    def target(name: str) -> pd.Series:
        return prepared.y.iloc[positions[name]].copy()

    def sensitive(name: str) -> pd.DataFrame:
        return prepared.sensitive_attributes.iloc[positions[name]].copy()

    def group_ids(name: str) -> pd.Series:
        return prepared.duplicate_group_ids.iloc[positions[name]].copy()

    return DataSplits(
        X_train=features("train"),
        X_validation=features("validation"),
        X_test=features("test"),
        y_train=target("train"),
        y_validation=target("validation"),
        y_test=target("test"),
        sensitive_train=sensitive("train"),
        sensitive_validation=sensitive("validation"),
        sensitive_test=sensitive("test"),
        duplicate_group_ids_train=group_ids("train"),
        duplicate_group_ids_validation=group_ids("validation"),
        duplicate_group_ids_test=group_ids("test"),
        duplicate_summary=prepared.duplicate_summary.copy(),
        indices=indices,
        hashes=hashes,
        summary=summary,
        split_manifest_path=manifest_path,
        split_indices_path=indices_path,
        strategy=strategy,
    )

def create_data_splits(
    prepared: PreparedDataset,
    *,
    params: dict[str, Any] | Path | str | None = None,
    output_dir: Path | str | None = None,
) -> DataSplits:
    """Create deterministic stratified splits and persist membership evidence."""
    config = _read_params(params)
    fractions, seed, save_dir = _split_settings(config, output_dir)
    _validate_prepared(prepared)
    y_values = prepared.y.to_numpy()
    group_values = prepared.duplicate_group_ids.to_numpy()
    has_duplicates = bool((pd.Series(group_values).value_counts() > 1).any())
    positions = _allocate_group_positions(y_values, group_values, fractions, seed)
    _validate_split_positions(prepared, positions)

    strategy = (
        "stratified_group_allocation"
        if has_duplicates
        else "stratified_per_class_allocation"
    )
    indices = {
        name: tuple(prepared.X.index[position] for position in positions[name])
        for name in SPLIT_NAMES
    }
    hashes = {name: _membership_hash(indices[name]) for name in SPLIT_NAMES}
    summary = _build_split_summary(prepared, positions, hashes, fractions)

    manifest_path = None
    indices_path = None
    if save_dir is not None:
        manifest, index_rows = _build_split_manifest(
            prepared, positions, fractions, seed, strategy, hashes, summary
        )
        manifest_path, indices_path = _write_split_artifacts(
            save_dir, manifest, index_rows, summary
        )
    return _make_data_splits(
        prepared, positions, indices, hashes, summary, manifest_path, indices_path, strategy
    )


def load_and_split_data(
    raw_path: Path | str | None = None,
    *,
    params_path: Path | str | None = None,
    output_dir: Path | str | None = None,
) -> DataSplits:
    """Load the UCI workbook, prepare it and persist deterministic splits."""
    config = _read_params(params_path)
    raw = load_raw_dataset(raw_path, params=config)
    prepared = prepare_dataset(raw)
    splits = create_data_splits(prepared, params=config, output_dir=output_dir)
    LOGGER.info(
        "Prepared %d observations into train=%d, validation=%d, test=%d",
        len(prepared.X),
        len(splits.X_train),
        len(splits.X_validation),
        len(splits.X_test),
    )
    return splits
