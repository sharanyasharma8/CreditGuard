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


def _duplicate_groups(frame: pd.DataFrame) -> tuple[pd.Series, dict[str, int]]:
    duplicates = frame.drop(columns=[ID_COLUMN]).apply(_row_digest, axis=1)
    duplicates = duplicates.rename("duplicate_group_id")
    sizes = duplicates.value_counts()
    summary = {
        "duplicate_groups": int((sizes > 1).sum()),
        "duplicate_rows_after_first": int((sizes[sizes > 1] - 1).sum()),
    }
    return duplicates, summary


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
    duplicate_ids, duplicate_summary = _duplicate_groups(source)
    working, recoding_log = _recode_categories(source)
    working = working.rename(columns={"PAY_0": "PAY_1"})

    X = working.loc[:, list(MODEL_FEATURE_COLUMNS)].copy()
    y = working.loc[:, TARGET_COLUMN].copy().rename(TARGET_COLUMN)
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


def _largest_remainder_counts(total: int, fractions: dict[str, float]) -> dict[str, int]:
    raw = {name: total * share for name, share in fractions.items()}
    counts = {name: int(np.floor(value)) for name, value in raw.items()}
    remaining = total - sum(counts.values())
    order = sorted(
        fractions,
        key=lambda name: (raw[name] - counts[name], -SPLIT_NAMES.index(name)),
        reverse=True,
    )
    for name in order[:remaining]:
        counts[name] += 1
    return counts


def _class_groups(
    positions: np.ndarray,
    group_values: np.ndarray,
) -> list[tuple[str, list[int]]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for position in positions:
        groups[str(group_values[position])].append(int(position))
    return list(groups.items())


def _allocate_singleton_class(
    positions: np.ndarray,
    fractions: dict[str, float],
    rng: np.random.Generator,
) -> dict[str, list[int]]:
    shuffled = rng.permutation(positions).tolist()
    counts = _largest_remainder_counts(len(shuffled), fractions)
    allocated: dict[str, list[int]] = {}
    cursor = 0
    for name in SPLIT_NAMES:
        stop = cursor + counts[name]
        allocated[name] = [int(value) for value in shuffled[cursor:stop]]
        cursor = stop
    return allocated


def _allocate_duplicate_class(
    groups: list[tuple[str, list[int]]],
    class_size: int,
    fractions: dict[str, float],
    rng: np.random.Generator,
) -> dict[str, list[int]]:
    targets = {name: class_size * share for name, share in fractions.items()}
    ties = {group_id: float(rng.random()) for group_id, _ in groups}
    groups.sort(key=lambda item: (-len(item[1]), ties[item[0]]))
    counts = {name: 0 for name in SPLIT_NAMES}
    allocated = {name: [] for name in SPLIT_NAMES}
    for _, members in groups:
        size = len(members)
        scores = {}
        for candidate in SPLIT_NAMES:
            score = 0.0
            for name in SPLIT_NAMES:
                proposed = counts[name] + (size if name == candidate else 0)
                target = max(targets[name], 1.0)
                score += ((proposed - targets[name]) / target) ** 2
            scores[candidate] = score
        chosen = min(SPLIT_NAMES, key=lambda name: (scores[name], SPLIT_NAMES.index(name)))
        allocated[chosen].extend(members)
        counts[chosen] += size
    return allocated


def _allocate_group_positions(
    y_values: np.ndarray,
    group_values: np.ndarray,
    fractions: dict[str, float],
    seed: int,
) -> dict[str, list[int]]:
    """Allocate whole duplicate groups without crossing split boundaries."""
    rng = np.random.default_rng(seed)
    result = {name: [] for name in SPLIT_NAMES}
    for target in np.unique(y_values):
        positions = np.flatnonzero(y_values == target)
        groups = _class_groups(positions, group_values)
        if len(groups) < len(SPLIT_NAMES):
            raise ValueError(
                f"Target class {target!r} has fewer than three independent record groups."
            )
        if all(len(members) == 1 for _, members in groups):
            allocated = _allocate_singleton_class(positions, fractions, rng)
        else:
            allocated = _allocate_duplicate_class(groups, len(positions), fractions, rng)
        for name in SPLIT_NAMES:
            result[name].extend(allocated[name])
    return {name: sorted(values) for name, values in result.items()}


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
) -> tuple[dict[str, Any], pd.DataFrame]:
    splits, rows = _split_manifest_entries(prepared, positions, fractions, hashes)
    manifest = {
        "manifest_version": 1,
        "target_column": TARGET_COLUMN,
        "row_count": len(prepared.X),
        "random_seed": seed,
        "requested_split_fractions": fractions,
        "strategy": strategy,
        "duplicate_policy": "retain_exact_duplicates_and_keep_each_group_within_one_split",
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
        "all_rows_assigned_once": True,
        "split_overlap": False,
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
                raise RuntimeError("An exact duplicate group crossed split boundaries.")


def _build_split_summary(
    prepared: PreparedDataset,
    positions: dict[str, list[int]],
    hashes: dict[str, str],
) -> pd.DataFrame:
    rows = []
    for name in SPLIT_NAMES:
        target = prepared.y.iloc[positions[name]]
        rows.append(
            {
                "split": name,
                "row_count": len(positions[name]),
                "share_of_dataset": len(positions[name]) / len(prepared.X),
                "default_count": int((target == 1).sum()),
                "non_default_count": int((target == 0).sum()),
                "default_rate": float(target.mean()),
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
    summary = _build_split_summary(prepared, positions, hashes)

    manifest_path = None
    indices_path = None
    if save_dir is not None:
        manifest, index_rows = _build_split_manifest(
            prepared, positions, fractions, seed, strategy, hashes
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
