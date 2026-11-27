"""Synthetic, network-free tests for CreditGuard data preparation and splitting."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from common.data_schemas import (
    MODEL_FEATURE_COLUMNS,
    SOURCE_COLUMNS,
    TARGET_COLUMN,
    validate_model_input,
    validate_raw_dataset,
)
from development.data import create_data_splits, prepare_dataset


def make_raw_frame(rows: int = 200) -> pd.DataFrame:
    """Create a small source-shaped dataset with all documented edge cases."""
    records: list[dict[str, int]] = []
    for i in range(rows):
        record = {
            "ID": i + 1,
            "LIMIT_BAL": 10_000 + (i % 90) * 1_000,
            "SEX": 1 + i % 2,
            "EDUCATION": (0, 1, 2, 3, 4, 5, 6)[i % 7],
            "MARRIAGE": i % 4,
            "AGE": 21 + i % 45,
            "PAY_0": (-2, -1, 0, 1, 2, 3)[i % 6],
            "PAY_2": (-2, -1, 0, 1, 2, 3)[(i + 1) % 6],
            "PAY_3": (-2, -1, 0, 1, 2, 3)[(i + 2) % 6],
            "PAY_4": (-2, -1, 0, 1, 2, 3)[(i + 3) % 6],
            "PAY_5": (-2, -1, 0, 1, 2, 3)[(i + 4) % 6],
            "PAY_6": (-2, -1, 0, 1, 2, 3)[(i + 5) % 6],
            TARGET_COLUMN: int(i % 5 == 0),
        }
        for month in range(1, 7):
            record[f"BILL_AMT{month}"] = (
                -500 if i % 11 == 0 else 2_000 + i * month
            )
            record[f"PAY_AMT{month}"] = (
                -50 if i % 17 == 0 and month == 1 else 100 + i * month
            )
        records.append(record)
    return pd.DataFrame(records, columns=SOURCE_COLUMNS)


def split_params(output_dir: Path) -> dict:
    return {
        "reproducibility": {"random_seed": 42},
        "split": {
            "train_size": 0.60,
            "validation_size": 0.20,
            "test_size": 0.20,
            "stratify": True,
            "save_indices": True,
            "save_hashes": True,
        },
        "data": {"processed_path": str(output_dir)},
    }


def test_raw_schema_accepts_valid_source_and_rejects_invalid_target() -> None:
    frame = make_raw_frame()
    assert validate_raw_dataset(frame).equals(frame)

    invalid = frame.copy()
    invalid.loc[0, TARGET_COLUMN] = 2
    with pytest.raises(ValueError, match="target|binary|allowed source codes"):
        validate_raw_dataset(invalid)


def test_raw_schema_rejects_missing_or_unexpected_columns() -> None:
    frame = make_raw_frame()
    with pytest.raises(ValueError, match="column mismatch"):
        validate_raw_dataset(frame.drop(columns=["PAY_0"]))
    with pytest.raises(ValueError, match="column mismatch"):
        validate_raw_dataset(frame.assign(unexpected=1))


def test_model_schema_rejects_sensitive_fields_and_unknown_columns() -> None:
    prepared = prepare_dataset(make_raw_frame())
    assert validate_model_input(prepared.X).equals(prepared.X)
    invalid = prepared.X.assign(SEX=1)
    with pytest.raises(ValueError, match="column mismatch"):
        validate_model_input(invalid)


def test_pay_zero_is_mapped_to_pay_one_only_on_working_copy() -> None:
    raw = make_raw_frame()
    original = raw.copy(deep=True)
    prepared = prepare_dataset(raw)

    assert "PAY_1" in prepared.X.columns
    assert "PAY_0" not in prepared.X.columns
    assert prepared.X["PAY_1"].equals(raw["PAY_0"])
    assert prepared.source_column_mapping["PAY_0"] == "PAY_1"
    assert raw.equals(original)


def test_education_categories_are_recoded_and_counted() -> None:
    prepared = prepare_dataset(make_raw_frame())

    assert set(prepared.X["EDUCATION"].unique()).issubset({1, 2, 3, 4})
    assert prepared.recoding_log["EDUCATION"] == {
        "0": 29,
        "5": 28,
        "6": 28,
    }
    assert int((prepared.X["EDUCATION"] == 4).sum()) == 113


def test_marriage_zero_is_recoded_and_counted() -> None:
    prepared = prepare_dataset(make_raw_frame())

    assert set(prepared.sensitive_attributes["MARRIAGE"].unique()).issubset({1, 2, 3})
    assert prepared.recoding_log["MARRIAGE"]["0"] == 50
    assert int((prepared.sensitive_attributes["MARRIAGE"] == 3).sum()) == 100


def test_pay_codes_are_preserved_as_ordinal_status_values() -> None:
    prepared = prepare_dataset(make_raw_frame())
    assert set(prepared.X["PAY_1"].unique()).issubset({-2, -1, 0, 1, 2, 3})
    assert set(prepared.X["PAY_2"].unique()).issubset({-2, -1, 0, 1, 2, 3})


def test_negative_bill_and_payment_amounts_are_preserved() -> None:
    raw = make_raw_frame()
    prepared = prepare_dataset(raw)

    assert (prepared.X["BILL_AMT1"] < 0).any()
    assert prepared.X["BILL_AMT1"].equals(raw["BILL_AMT1"])
    assert prepared.negative_bill_counts["BILL_AMT1"] > 0
    assert prepared.X["PAY_AMT1"].equals(raw["PAY_AMT1"])
    assert (prepared.X["PAY_AMT1"] < 0).any()


def test_features_target_and_sensitive_attributes_are_separated_and_aligned() -> None:
    raw = make_raw_frame()
    prepared = prepare_dataset(raw)

    assert tuple(prepared.X.columns) == MODEL_FEATURE_COLUMNS
    assert "ID" not in prepared.X.columns
    assert "SEX" not in prepared.X.columns
    assert "MARRIAGE" not in prepared.X.columns
    assert tuple(prepared.sensitive_attributes.columns) == ("SEX", "MARRIAGE")
    assert prepared.y.name == TARGET_COLUMN
    assert prepared.X.index.equals(prepared.y.index)
    assert prepared.X.index.equals(prepared.sensitive_attributes.index)
    assert prepared.sensitive_attributes["SEX"].equals(raw["SEX"])


def test_stratified_split_proportions_and_target_rates(tmp_path: Path) -> None:
    prepared = prepare_dataset(make_raw_frame())
    splits = create_data_splits(
        prepared, params=split_params(tmp_path), output_dir=tmp_path
    )

    assert len(splits.X_train) == 120
    assert len(splits.X_validation) == 40
    assert len(splits.X_test) == 40
    global_rate = float(prepared.y.mean())
    assert all(
        abs(float(part.mean()) - global_rate) < 0.02
        for part in (splits.y_train, splits.y_validation, splits.y_test)
    )
    assert list(splits.summary["split"]) == ["train", "validation", "test"]


def test_split_is_deterministic_for_same_seed(tmp_path: Path) -> None:
    prepared = prepare_dataset(make_raw_frame())
    params = split_params(tmp_path)
    first = create_data_splits(
        prepared, params=params, output_dir=tmp_path / "first"
    )
    second = create_data_splits(
        prepared, params=params, output_dir=tmp_path / "second"
    )

    assert first.indices == second.indices
    assert first.hashes == second.hashes


def test_every_source_index_is_assigned_once_with_no_overlap(tmp_path: Path) -> None:
    prepared = prepare_dataset(make_raw_frame())
    splits = create_data_splits(
        prepared, params=split_params(tmp_path), output_dir=tmp_path
    )
    all_indices = [
        index
        for name in ("train", "validation", "test")
        for index in splits.indices[name]
    ]

    assert len(all_indices) == len(prepared.X)
    assert len(set(all_indices)) == len(prepared.X)
    assert set(all_indices) == set(prepared.X.index)


def test_split_indices_manifest_and_sha256_are_saved(tmp_path: Path) -> None:
    prepared = prepare_dataset(make_raw_frame())
    splits = create_data_splits(
        prepared, params=split_params(tmp_path), output_dir=tmp_path
    )

    assert splits.split_manifest_path is not None
    assert splits.split_manifest_path.is_file()
    assert splits.split_indices_path is not None
    assert splits.split_indices_path.is_file()
    manifest = json.loads(splits.split_manifest_path.read_text(encoding="utf-8"))
    assert manifest["all_rows_assigned_once"] is True
    assert manifest["split_overlap"] is False
    assert len(manifest["source_dataframe_sha256"]) == 64
    assert manifest["source_to_prepared_column_mapping"]["PAY_0"] == "PAY_1"
    assert manifest["category_recoding_counts"]["MARRIAGE"]["0"] == 50
    assert manifest["negative_bill_amounts_preserved"] is True
    assert "ordinal status categories" in manifest["repayment_status_treatment"]
    for name in ("train", "validation", "test"):
        assert manifest["splits"][name]["membership_sha256"] == splits.hashes[name]
        assert len(splits.hashes[name]) == 64
    saved_indices = pd.read_csv(splits.split_indices_path)
    assert len(saved_indices) == len(prepared.X)
    assert set(saved_indices["split"]) == {"train", "validation", "test"}


def test_exact_duplicate_rows_are_retained_and_kept_in_one_split(
    tmp_path: Path,
) -> None:
    raw = make_raw_frame()
    duplicate = raw.iloc[[0]].copy()
    duplicate.loc[:, "ID"] = 9999
    raw = pd.concat([raw, duplicate], ignore_index=True)
    prepared = prepare_dataset(raw)

    assert len(prepared.X) == len(raw)
    assert prepared.duplicate_summary["duplicate_groups"] == 1
    assert prepared.duplicate_summary["duplicate_rows_after_first"] == 1

    splits = create_data_splits(
        prepared, params=split_params(tmp_path), output_dir=tmp_path
    )
    csv = pd.read_csv(splits.split_indices_path)
    duplicate_group_id = prepared.duplicate_group_ids.iloc[0]
    assigned = csv.loc[
        csv["duplicate_group_id"] == duplicate_group_id, "split"
    ].unique()
    assert len(assigned) == 1
    assert splits.strategy == "stratified_group_allocation"


def test_split_configuration_must_sum_to_one(tmp_path: Path) -> None:
    prepared = prepare_dataset(make_raw_frame())
    params = split_params(tmp_path)
    params["split"]["test_size"] = 0.25

    with pytest.raises(ValueError, match="sum to 1.0"):
        create_data_splits(prepared, params=params, output_dir=tmp_path)
