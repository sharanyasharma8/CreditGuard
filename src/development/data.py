"""CreditGuard's reproducible data preparation and split-manifest interfaces.

Raw data remains unchanged. The returned DataSplits object preserves the original
source-row index across features, targets and sensitive attributes. Exact duplicate
records (excluding ID, matching the source audit definition) are retained and kept
within one split to avoid duplicate leakage across train/validation/test.
"""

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
    """Stable train/validation/test data contract for downstream model development."""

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
    params_path = Path(params) if params is not None else _project_root() / "params.yaml"
    if not params_path.is_absolute():
        params_path = _project_root() / params_path
    if not params_path.is_file():
        raise FileNotFoundError(f"CreditGuard parameter file not found: {params_path}")
    try:
        import yaml
    except ImportError as error:
        raise ImportError("PyYAML is required to read params.yaml.") from error
    with params_path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    if not isinstance(loaded, dict):
        raise ValueError("params.yaml must contain a YAML mapping at its root.")
    return loaded


def _resolve_path(path: Path | str, *, root: Path | None = None) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return (root or _project_root()) / candidate


def normalise_source_column_names(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize harmless header whitespace and known target-name aliases."""
    result = frame.copy(deep=True)
    result.columns = [str(column).strip() for column in result.columns]
    rename = {
        column: TARGET_ALIASES[column]
        for column in result.columns
        if column in TARGET_ALIASES
    }
    if rename:
        result = result.rename(columns=rename)
    return result


def load_raw_dataset(
    raw_path: Path | str | None = None,
    *,
    params: dict[str, Any] | Path | str | None = None,
) -> pd.DataFrame:
    """Load the original UCI workbook through the existing shared data-audit loader.

    raw_path may identify the workbook itself or its containing directory. If it
    is omitted, the location is taken from params.yaml. The source workbook is
    read without changing it.
    """
    config = _read_params(params)
    configured_raw_path = config.get("data", {}).get("raw_path", "data/raw/")
    source = _resolve_path(raw_path or configured_raw_path)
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
    """Convert scalar values into stable JSON-compatible representations."""
    if pd.isna(value):
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return format(float(value), ".17g")
    if isinstance(value, (str, bool)) or value is None:
        return value
    return str(value)


def _row_digest(row: pd.Series) -> str:
    payload = json.dumps(
        [_json_value(value) for value in row.tolist()],
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _dataframe_digest(frame: pd.DataFrame) -> str:
    """Hash ordered source columns, source indices and row values reproducibly."""
    digest = hashlib.sha256()
    header = json.dumps(
        {
            "columns": [str(column) for column in frame.columns],
            "index_name": frame.index.name,
        },
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    digest.update(header)
    for source_index, row in frame.iterrows():
        digest.update(json.dumps(_json_value(source_index), ensure_ascii=False).encode("utf-8"))
        digest.update(_row_digest(row).encode("ascii"))
    return digest.hexdigest()


def _negative_bill_counts(frame: pd.DataFrame) -> dict[str, int]:
    return {
        column: int((pd.to_numeric(frame[column], errors="coerce") < 0).sum())
        for column in BILL_COLUMNS
    }


def prepare_dataset(frame: pd.DataFrame) -> PreparedDataset:
    """Validate and prepare a source DataFrame without mutating or deleting rows.

    The target and sensitive columns are separated from X. PAY_0 is mapped to
    PAY_1 on this working copy only. Education and marriage mappings are counted
    before they are applied. Negative bill/payment amounts remain unchanged.
    """
    working = normalise_source_column_names(frame)
    if working.empty:
        raise ValueError("The source dataset contains no observations.")
    if not working.index.is_unique:
        raise ValueError("Source DataFrame index must be unique to preserve row lineage.")
    missing = [column for column in SOURCE_COLUMNS if column not in working.columns]
    extra = [column for column in working.columns if column not in SOURCE_COLUMNS]
    if missing or extra:
        raise ValueError(f"Source columns mismatch; missing={missing}, unexpected={extra}.")

    validate_raw_dataset(working)
    source_for_duplicates = working.drop(columns=[ID_COLUMN])
    duplicate_group_ids = source_for_duplicates.apply(_row_digest, axis=1).rename(
        "duplicate_group_id"
    )
    group_sizes = duplicate_group_ids.value_counts()
    duplicate_groups = int((group_sizes > 1).sum())
    duplicate_extra_rows = int((group_sizes[group_sizes > 1] - 1).sum())

    recoding_log: dict[str, dict[str, int]] = {"EDUCATION": {}, "MARRIAGE": {}}
    working = working.copy(deep=True)
    for value in (0, 5, 6):
        count = int((working["EDUCATION"] == value).sum())
        recoding_log["EDUCATION"][str(value)] = count
        if count:
            working.loc[working["EDUCATION"] == value, "EDUCATION"] = 4
    marriage_zero_count = int((working["MARRIAGE"] == 0).sum())
    recoding_log["MARRIAGE"]["0"] = marriage_zero_count
    if marriage_zero_count:
        working.loc[working["MARRIAGE"] == 0, "MARRIAGE"] = 3

    working = working.rename(columns={"PAY_0": "PAY_1"})
    source_column_mapping = {column: column for column in SOURCE_COLUMNS}
    source_column_mapping.update(SOURCE_TO_MODEL_REPAYMENT_MAPPING)

    X = working.loc[:, list(MODEL_FEATURE_COLUMNS)].copy()
    y = working.loc[:, TARGET_COLUMN].copy().rename(TARGET_COLUMN)
    sensitive = working.loc[:, list(SENSITIVE_COLUMNS)].copy()

    validate_model_input(X)
    validate_target(y)
    validate_sensitive_attributes(sensitive)

    if not (X.index.equals(y.index) and X.index.equals(sensitive.index)):
        raise RuntimeError(
            "Prepared features, target and sensitive attributes lost index alignment."
        )

    return PreparedDataset(
        X=X,
        y=y,
        sensitive_attributes=sensitive,
        duplicate_group_ids=duplicate_group_ids,
        recoding_log=recoding_log,
        negative_bill_counts=_negative_bill_counts(working),
        source_column_mapping=source_column_mapping,
        duplicate_summary={
            "duplicate_groups": duplicate_groups,
            "duplicate_rows_after_first": duplicate_extra_rows,
        },
        source_dataframe_sha256=_dataframe_digest(normalise_source_column_names(frame)),
    )


def _largest_remainder_counts(total: int, fractions: dict[str, float]) -> dict[str, int]:
    raw_counts = {name: total * fraction for name, fraction in fractions.items()}
    counts = {name: int(np.floor(value)) for name, value in raw_counts.items()}
    remaining = total - sum(counts.values())
    ranking = sorted(
        fractions,
        key=lambda name: (raw_counts[name] - counts[name], -SPLIT_NAMES.index(name)),
        reverse=True,
    )
    for name in ranking[:remaining]:
        counts[name] += 1
    return counts


def _allocate_group_positions(
    y_values: np.ndarray,
    group_values: np.ndarray,
    fractions: dict[str, float],
    seed: int,
) -> dict[str, list[int]]:
    """Allocate whole duplicate groups while preserving class proportions.

    Each group digest includes the target, so an exact duplicate group has one class.
    Largest groups are placed first and assigned to the split with the smallest
    normalized deviation from its class-specific target count.
    """
    rng = np.random.default_rng(seed)
    result: dict[str, list[int]] = {name: [] for name in SPLIT_NAMES}
    class_values = np.unique(y_values)

    for class_value in class_values:
        class_positions = np.flatnonzero(y_values == class_value)
        groups: dict[str, list[int]] = defaultdict(list)
        for position in class_positions:
            groups[str(group_values[position])].append(int(position))
        group_items = list(groups.items())
        if len(group_items) < len(SPLIT_NAMES):
            raise ValueError(
                f"Target class {class_value!r} has only {len(group_items)} independent "
                "record groups; at least one group per split is required to preserve "
                "stratification without splitting duplicates."
            )
        target_counts = {
            name: len(class_positions) * fractions[name] for name in SPLIT_NAMES
        }
        if all(len(positions) == 1 for _, positions in group_items):
            permuted = rng.permutation(class_positions).tolist()
            counts = _largest_remainder_counts(len(permuted), fractions)
            cursor = 0
            for name in SPLIT_NAMES:
                result[name].extend(
                    int(value) for value in permuted[cursor : cursor + counts[name]]
                )
                cursor += counts[name]
            continue

        tie_breakers = {group_id: float(rng.random()) for group_id, _ in group_items}
        group_items.sort(key=lambda item: (-len(item[1]), tie_breakers[item[0]]))
        allocated = {name: 0 for name in SPLIT_NAMES}
        for _, positions in group_items:
            size = len(positions)
            scores: dict[str, float] = {}
            for candidate in SPLIT_NAMES:
                score = 0.0
                for name in SPLIT_NAMES:
                    proposed = allocated[name] + (size if name == candidate else 0)
                    target = max(target_counts[name], 1.0)
                    deviation = (proposed - target_counts[name]) / target
                    score += deviation * deviation
                scores[candidate] = score
            chosen = min(
                SPLIT_NAMES,
                key=lambda name: (scores[name], SPLIT_NAMES.index(name)),
            )
            result[chosen].extend(positions)
            allocated[chosen] += size

    for name in SPLIT_NAMES:
        result[name].sort()
    return result


def _membership_hash(indices: tuple[Any, ...]) -> str:
    values = [_json_value(value) for value in indices]
    values.sort(key=lambda value: json.dumps(value, ensure_ascii=False, sort_keys=True))
    payload = json.dumps(values, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _distribution(values: pd.Series) -> dict[str, Any]:
    counts = values.value_counts(dropna=False).sort_index()
    return {
        str(key): {"count": int(value), "proportion": float(value / len(values))}
        for key, value in counts.items()
    }


def _write_split_artifacts(
    output_dir: Path,
    *,
    prepared: PreparedDataset,
    positions: dict[str, list[int]],
    fractions: dict[str, float],
    seed: int,
    strategy: str,
    hashes: dict[str, str],
    summary: pd.DataFrame,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    original_indices = prepared.X.index.to_list()
    split_rows: list[dict[str, Any]] = []
    split_details: dict[str, Any] = {}
    for name in SPLIT_NAMES:
        selected_indices = tuple(original_indices[position] for position in positions[name])
        target_values = prepared.y.iloc[positions[name]]
        split_details[name] = {
            "row_count": len(selected_indices),
            "requested_share": fractions[name],
            "actual_share": len(selected_indices) / len(prepared.X),
            "target_distribution": _distribution(target_values),
            "membership_sha256": hashes[name],
            "source_row_indices": [_json_value(value) for value in selected_indices],
        }
        for position in positions[name]:
            split_rows.append(
                {
                    "source_row_index": _json_value(original_indices[position]),
                    "split": name,
                    "duplicate_group_id": prepared.duplicate_group_ids.iloc[position],
                }
            )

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
            "PAY codes are retained unchanged as ordinal status categories; no code is "
            "reinterpreted as a literal month count. Unspecified code meanings remain assumptions."
        ),
        "sensitive_attributes_excluded_from_model_features": list(SENSITIVE_COLUMNS),
        "splits": split_details,
        "all_rows_assigned_once": True,
        "split_overlap": False,
    }
    manifest_path = output_dir / "split_manifest.json"
    indices_path = output_dir / "split_indices.csv"
    manifest_tmp = manifest_path.with_suffix(".json.tmp")
    indices_tmp = indices_path.with_suffix(".csv.tmp")
    manifest_tmp.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    pd.DataFrame(split_rows).to_csv(indices_tmp, index=False)
    manifest_tmp.replace(manifest_path)
    indices_tmp.replace(indices_path)
    summary.to_csv(output_dir / "split_summary.csv", index=False)
    return manifest_path, indices_path


def create_data_splits(
    prepared: PreparedDataset,
    *,
    params: dict[str, Any] | Path | str | None = None,
    output_dir: Path | str | None = None,
) -> DataSplits:
    """Create reproducible stratified splits and persist membership evidence.

    When exact duplicate groups exist, the rows are retained and a deterministic
    group-stratified allocation keeps each group in one partition. This can make
    split sizes differ slightly from 60/20/20; actual sizes and target proportions
    are recorded in the manifest. With no duplicate groups, integer row counts are
    allocated using deterministic stratification and the requested shares.
    """
    config = _read_params(params)
    split_config = config.get("split", {})
    fractions = {
        "train": float(split_config.get("train_size", DEFAULT_SPLIT_FRACTIONS["train"])),
        "validation": float(
            split_config.get("validation_size", DEFAULT_SPLIT_FRACTIONS["validation"])
        ),
        "test": float(split_config.get("test_size", DEFAULT_SPLIT_FRACTIONS["test"])),
    }
    if any(value <= 0 or value >= 1 for value in fractions.values()):
        raise ValueError("Each split fraction must be greater than 0 and less than 1.")
    if not np.isclose(sum(fractions.values()), 1.0, atol=1e-9):
        raise ValueError(f"Split fractions must sum to 1.0; received {fractions}.")
    if split_config.get("stratify", True) is not True:
        raise ValueError("CreditGuard requires stratified train/validation/test splitting.")
    seed = int(config.get("reproducibility", {}).get("random_seed", 42))

    validate_model_input(prepared.X)
    validate_target(prepared.y)
    validate_sensitive_attributes(prepared.sensitive_attributes)
    if not (
        prepared.X.index.equals(prepared.y.index)
        and prepared.X.index.equals(prepared.sensitive_attributes.index)
        and prepared.X.index.equals(prepared.duplicate_group_ids.index)
    ):
        raise ValueError(
            "Features, target, sensitive attributes and duplicate groups must share "
            "the same source-row index."
        )

    y_values = prepared.y.to_numpy()
    group_values = prepared.duplicate_group_ids.to_numpy()
    if len(y_values) != len(group_values) or len(y_values) != len(prepared.X):
        raise ValueError("Features, target and duplicate-group IDs must have equal lengths.")
    if len(prepared.X) < 10:
        raise ValueError("At least 10 observations are required for a 60/20/20 split.")
    class_counts = prepared.y.value_counts()
    if len(class_counts) < 2 or (class_counts < len(SPLIT_NAMES)).any():
        raise ValueError(
            "Each target class must contain at least three independent rows/groups "
            "to be represented in train, validation and test."
        )
    if prepared.X.index.has_duplicates:
        raise ValueError("Prepared source-row indices must be unique.")

    group_sizes = pd.Series(group_values).value_counts()
    has_duplicate_groups = bool((group_sizes > 1).any())
    positions = _allocate_group_positions(y_values, group_values, fractions, seed)
    strategy = (
        "stratified_group_allocation"
        if has_duplicate_groups
        else "stratified_per_class_allocation"
    )

    flattened = [position for name in SPLIT_NAMES for position in positions[name]]
    expected = list(range(len(prepared.X)))
    if sorted(flattened) != expected:
        raise RuntimeError("Split allocation did not assign every source row exactly once.")
    if any(
        set(positions[left]).intersection(positions[right])
        for i, left in enumerate(SPLIT_NAMES)
        for right in SPLIT_NAMES[i + 1 :]
    ):
        raise RuntimeError("Split allocation contains overlapping row positions.")

    group_assignments: dict[str, str] = {}
    for name in SPLIT_NAMES:
        for position in positions[name]:
            group_id = str(group_values[position])
            prior = group_assignments.setdefault(group_id, name)
            if prior != name:
                raise RuntimeError("An exact duplicate group was assigned to multiple splits.")

    indices = {
        name: tuple(prepared.X.index[position] for position in positions[name])
        for name in SPLIT_NAMES
    }
    hashes = {name: _membership_hash(indices[name]) for name in SPLIT_NAMES}

    summary_rows: list[dict[str, Any]] = []
    for name in SPLIT_NAMES:
        target_values = prepared.y.iloc[positions[name]]
        summary_rows.append(
            {
                "split": name,
                "row_count": len(positions[name]),
                "share_of_dataset": len(positions[name]) / len(prepared.X),
                "default_count": int((target_values == 1).sum()),
                "non_default_count": int((target_values == 0).sum()),
                "default_rate": float(target_values.mean()),
                "membership_sha256": hashes[name],
            }
        )
    summary = pd.DataFrame(summary_rows)

    output = output_dir
    if output is None and split_config.get("save_indices", True):
        output = config.get("data", {}).get("processed_path", "data/processed/")
    manifest_path: Path | None = None
    indices_path: Path | None = None
    if output is not None and split_config.get("save_indices", True):
        resolved_output = _resolve_path(output)
        manifest_path, indices_path = _write_split_artifacts(
            resolved_output,
            prepared=prepared,
            positions=positions,
            fractions=fractions,
            seed=seed,
            strategy=strategy,
            hashes=hashes,
            summary=summary,
        )
    elif split_config.get("save_indices", True):
        raise ValueError("Split indices are enabled but no output directory was resolved.")

    def _take_features(name: str) -> pd.DataFrame:
        return prepared.X.iloc[positions[name]].copy()

    def _take_target(name: str) -> pd.Series:
        return prepared.y.iloc[positions[name]].copy()

    def _take_sensitive(name: str) -> pd.DataFrame:
        return prepared.sensitive_attributes.iloc[positions[name]].copy()

    return DataSplits(
        X_train=_take_features("train"),
        X_validation=_take_features("validation"),
        X_test=_take_features("test"),
        y_train=_take_target("train"),
        y_validation=_take_target("validation"),
        y_test=_take_target("test"),
        sensitive_train=_take_sensitive("train"),
        sensitive_validation=_take_sensitive("validation"),
        sensitive_test=_take_sensitive("test"),
        indices=indices,
        hashes=hashes,
        summary=summary,
        split_manifest_path=manifest_path,
        split_indices_path=indices_path,
        strategy=strategy,
    )


def load_and_split_data(
    raw_path: Path | str | None = None,
    *,
    params_path: Path | str | None = None,
    output_dir: Path | str | None = None,
) -> DataSplits:
    """End-to-end entry point: load the UCI workbook, prepare it and persist splits."""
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
