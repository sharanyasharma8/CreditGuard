"""Synthetic, network-free tests for CreditGuard data preparation and splitting."""

from __future__ import annotations

import hashlib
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
from development.data import (
    create_data_splits,
    diagnose_split_seeds,
    prepare_dataset,
)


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
    test_target = prepared.y.loc[list(splits.indices["test"])]
    assert all(
        abs(float(part.mean()) - global_rate) < 0.02
        for part in (splits.y_train, splits.y_validation, test_target)
    )
    assert not hasattr(splits, "y_test")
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
    assert manifest["manifest_version"] == 4
    assert manifest["all_rows_assigned_once"] is True
    assert manifest["split_overlap"] is False
    assert manifest["feature_group_overlap"] is False
    assert manifest["row_key_definition"].startswith("uci-")
    assert manifest["test_label_evidence_persisted"] is False
    assert len(manifest["source_dataframe_sha256"]) == 64
    assert manifest["source_to_prepared_column_mapping"]["PAY_0"] == "PAY_1"
    assert manifest["category_recoding_counts"]["MARRIAGE"]["0"] == 50
    assert manifest["negative_bill_amounts_preserved"] is True
    assert "ordinal status categories" in manifest["repayment_status_treatment"]
    for name in ("train", "validation", "test"):
        assert manifest["splits"][name]["membership_sha256"] == splits.hashes[name]
        assert len(splits.hashes[name]) == 64
    saved_indices = pd.read_csv(splits.split_indices_path)
    expected_exported_rows = len(splits.X_train) + len(splits.X_validation)
    assert len(saved_indices) == expected_exported_rows
    assert {"source_row_index", "row_key", "split", "duplicate_group_id"}.issubset(
        saved_indices.columns
    )
    assert saved_indices["row_key"].is_unique
    assert set(saved_indices["split"]) == {"train", "validation"}
    assert not saved_indices["split"].eq("test").any()
    test_partition = manifest["splits"]["test"]
    assert test_partition["row_count"] == len(splits.X_test)
    assert test_partition["membership_sha256"] == splits.hashes["test"]
    assert test_partition["outcome_summary_withheld"] is True
    prohibited_test_fields = {
        "source_row_indices",
        "row_keys",
        "row_key_sha256",
        "target_distribution",
    }
    assert not prohibited_test_fields.intersection(test_partition)
    assert splits.validation_labels_path is not None
    assert splits.validation_labels_path.is_file()
    labels_hash = hashlib.sha256(splits.validation_labels_path.read_bytes()).hexdigest()
    assert manifest["validation_label_evidence"]["sha256"] == labels_hash
    assert splits.duplicate_group_audit_path is not None
    assert splits.duplicate_group_audit_path.is_file()
    assert splits.seed_diagnostics_path is not None
    assert splits.seed_diagnostics_path.is_file()
    assert not (tmp_path / "test_labels.csv").exists()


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
    assigned_splits = [
        name
        for name in ("train", "validation", "test")
        if duplicate_group_id in getattr(splits, f"duplicate_group_ids_{name}").values
    ]
    assert len(assigned_splits) == 1
    persisted_members = csv.loc[
        csv["duplicate_group_id"] == duplicate_group_id, "split"
    ].unique()
    if assigned_splits[0] == "test":
        assert len(persisted_members) == 0
    else:
        assert persisted_members.tolist() == [assigned_splits[0]]
    assert splits.strategy == "stratified_group_allocation"



def test_feature_identical_rows_with_same_target_share_a_group_and_split(
    tmp_path: Path,
) -> None:
    raw = make_raw_frame()
    duplicate = raw.iloc[[0]].copy()
    duplicate.loc[:, "ID"] = 30001
    duplicate.loc[:, "SEX"] = 2 if int(raw.iloc[0]["SEX"]) == 1 else 1
    duplicate.loc[:, "MARRIAGE"] = 3
    raw = pd.concat([raw, duplicate], ignore_index=True)
    prepared = prepare_dataset(raw)

    first_id = prepared.duplicate_group_ids.iloc[0]
    assert prepared.duplicate_group_ids.iloc[-1] == first_id
    assert prepared.duplicate_summary["conflicting_target_groups"] == 0

    splits = create_data_splits(
        prepared, params=split_params(tmp_path), output_dir=tmp_path
    )
    split_names = [
        name
        for name in ("train", "validation", "test")
        if first_id in getattr(splits, f"duplicate_group_ids_{name}").values
    ]
    assert len(split_names) == 1
    assert splits.duplicate_group_ids_train.index.equals(splits.X_train.index)
    assert splits.duplicate_group_ids_validation.index.equals(splits.X_validation.index)
    assert splits.duplicate_group_ids_test.index.equals(splits.X_test.index)


def test_feature_identical_rows_with_conflicting_targets_stay_together(
    tmp_path: Path,
) -> None:
    raw = make_raw_frame()
    duplicate = raw.iloc[[0]].copy()
    duplicate.loc[:, "ID"] = 30002
    duplicate.loc[:, TARGET_COLUMN] = 1 - int(raw.iloc[0][TARGET_COLUMN])
    raw = pd.concat([raw, duplicate], ignore_index=True)
    prepared = prepare_dataset(raw)

    group_id = prepared.duplicate_group_ids.iloc[0]
    assert prepared.duplicate_group_ids.iloc[-1] == group_id
    assert prepared.duplicate_summary["conflicting_target_groups"] == 1
    assert prepared.duplicate_summary["conflicting_target_rows"] == 2
    assert prepared.duplicate_summary["conflicting_target_rows_after_first"] == 1

    splits = create_data_splits(
        prepared, params=split_params(tmp_path), output_dir=tmp_path
    )
    group_splits = [
        name
        for name in ("train", "validation", "test")
        if group_id in getattr(splits, f"duplicate_group_ids_{name}").values
    ]
    assert len(group_splits) == 1
    assigned = pd.read_csv(splits.split_indices_path)
    members = assigned.loc[assigned["duplicate_group_id"] == group_id]
    if group_splits[0] == "test":
        assert members.empty
    else:
        assert len(members) == 2
        assert members["split"].nunique() == 1


def test_category_recoding_can_create_a_conflicting_feature_group(
    tmp_path: Path,
) -> None:
    raw = make_raw_frame()
    first = raw.iloc[[1]].copy()
    second = raw.iloc[[1]].copy()
    first.loc[:, "ID"] = 30003
    second.loc[:, "ID"] = 30004
    first.loc[:, "EDUCATION"] = 0
    second.loc[:, "EDUCATION"] = 5
    first.loc[:, "MARRIAGE"] = 0
    second.loc[:, "MARRIAGE"] = 3
    first.loc[:, "SEX"] = 1
    second.loc[:, "SEX"] = 2
    first.loc[:, TARGET_COLUMN] = 0
    second.loc[:, TARGET_COLUMN] = 1
    raw = pd.concat([raw, first, second], ignore_index=True)
    prepared = prepare_dataset(raw)

    assert raw.iloc[-2]["EDUCATION"] != raw.iloc[-1]["EDUCATION"]
    assert prepared.X.iloc[-2].equals(prepared.X.iloc[-1])
    assert prepared.duplicate_group_ids.iloc[-2] == prepared.duplicate_group_ids.iloc[-1]
    assert prepared.duplicate_summary["conflicting_target_groups"] >= 1

    splits = create_data_splits(
        prepared, params=split_params(tmp_path), output_dir=tmp_path
    )
    group_id = prepared.duplicate_group_ids.iloc[-2]
    group_splits = [
        name
        for name in ("train", "validation", "test")
        if group_id in getattr(splits, f"duplicate_group_ids_{name}").values
    ]
    assert len(group_splits) == 1


def test_no_feature_group_crosses_splits_and_group_ids_are_persisted(
    tmp_path: Path,
) -> None:
    raw = make_raw_frame()
    repeated = raw.iloc[[2]].copy()
    repeated.loc[:, "ID"] = 30005
    repeated.loc[:, TARGET_COLUMN] = 1 - int(raw.iloc[2][TARGET_COLUMN])
    raw = pd.concat([raw, repeated], ignore_index=True)
    prepared = prepare_dataset(raw)
    splits = create_data_splits(
        prepared, params=split_params(tmp_path), output_dir=tmp_path
    )

    assigned_groups: dict[str, str] = {}
    for name in ("train", "validation", "test"):
        group_ids = getattr(splits, f"duplicate_group_ids_{name}")
        assert group_ids.index.equals(getattr(splits, f"X_{name}").index)
        for group_id in group_ids:
            previous = assigned_groups.setdefault(group_id, name)
            assert previous == name

    persisted = pd.read_csv(splits.split_indices_path)
    expected = pd.Series(
        prepared.duplicate_group_ids.to_numpy(),
        index=prepared.X.index,
        name="duplicate_group_id",
    )
    permitted_indices = list(splits.indices["train"]) + list(
        splits.indices["validation"]
    )
    expected = expected.loc[permitted_indices]
    actual = persisted.set_index("source_row_index")["duplicate_group_id"]
    actual.index = actual.index.astype(expected.index.dtype)
    actual.index.name = expected.index.name
    pd.testing.assert_series_equal(
        actual.sort_index(), expected.sort_index(), check_names=True
    )
    assert not persisted["split"].eq("test").any()



def test_validation_labels_are_canonical_and_row_order_independent(
    tmp_path: Path,
) -> None:
    prepared = prepare_dataset(make_raw_frame())
    splits = create_data_splits(
        prepared, params=split_params(tmp_path), output_dir=tmp_path
    )
    labels = pd.read_csv(splits.validation_labels_path)
    expected = pd.DataFrame(
        {
            "row_key": splits.row_keys_validation.to_numpy(),
            "target": splits.y_validation.to_numpy(),
        }
    ).sort_values("row_key", kind="stable").reset_index(drop=True)
    pd.testing.assert_frame_equal(labels, expected)
    assert labels["row_key"].is_unique
    assert len(labels) == len(splits.X_validation)

    candidate = labels.iloc[::-1][["row_key"]].copy()
    aligned = candidate.merge(
        labels, on="row_key", how="left", validate="one_to_one"
    )
    expected_by_key = labels.set_index("row_key")["target"]
    assert aligned["target"].tolist() == [
        expected_by_key.loc[key] for key in candidate["row_key"]
    ]


def test_test_labels_are_not_exposed_in_split_outputs(tmp_path: Path) -> None:
    raw = make_raw_frame()
    duplicate = raw.iloc[[2]].copy()
    duplicate.loc[:, "ID"] = 50001
    raw = pd.concat([raw, duplicate], ignore_index=True)
    prepared = prepare_dataset(raw)
    splits = create_data_splits(
        prepared, params=split_params(tmp_path), output_dir=tmp_path
    )

    assert not hasattr(splits, "y_test")
    indices = pd.read_csv(splits.split_indices_path)
    assert "target" not in indices.columns
    assert not indices["split"].eq("test").any()
    test_keys = set(splits.row_keys_test)
    assert not indices["row_key"].isin(test_keys).any()
    manifest = json.loads(
        splits.split_manifest_path.read_text(encoding="utf-8")
    )
    test_entry = manifest["splits"]["test"]
    assert test_entry["row_count"] == len(splits.X_test)
    assert test_entry["membership_sha256"] == splits.hashes["test"]
    assert set(test_entry).issubset(
        {
            "row_count",
            "requested_share",
            "actual_share",
            "membership_sha256",
            "outcome_summary_withheld",
        }
    )
    group_audit = pd.read_csv(splits.duplicate_group_audit_path)
    assert not group_audit["split"].eq("test").any()
    test_group_ids = set(splits.duplicate_group_ids_test)
    assert not group_audit["duplicate_group_id"].isin(test_group_ids).any()
    train_groups = group_audit.loc[group_audit["split"] == "train"]
    validation_groups = group_audit.loc[group_audit["split"] == "validation"]
    assert (
        train_groups["non_default_count"] + train_groups["default_count"]
        == train_groups["group_size"]
    ).all()
    assert (
        validation_groups["non_default_count"] + validation_groups["default_count"]
        == validation_groups["group_size"]
    ).all()
    assert splits.duplicate_summary["feature_duplicate_groups"] == 1
    assert splits.summary["feature_duplicate_groups"].sum() == (
        splits.duplicate_summary["feature_duplicate_groups"]
    )
    assert splits.summary["feature_duplicate_group_share"].sum() == pytest.approx(1.0)
    assert splits.summary["feature_duplicate_row_share"].sum() == pytest.approx(1.0)
    assert not (tmp_path / "test_labels.csv").exists()


def test_split_seed_diagnostics_include_seed_42_and_keep_groups_intact(
    tmp_path: Path,
) -> None:
    prepared = prepare_dataset(make_raw_frame())
    splits = create_data_splits(
        prepared, params=split_params(tmp_path), output_dir=tmp_path
    )
    diagnostics = pd.read_csv(splits.seed_diagnostics_path)
    direct = diagnose_split_seeds(prepared)
    prohibited_outcome_columns = {
        "default_count",
        "non_default_count",
        "default_rate",
        "conflicting_target_groups",
        "conflicting_target_rows",
        "default_count_deviation",
        "requested_default_count",
        "default_rate_deviation_pp",
        "global_default_rate",
    }
    expected_export = direct.drop(
        columns=list(prohibited_outcome_columns),
        errors="ignore",
    )
    pd.testing.assert_frame_equal(diagnostics, expected_export)
    assert not prohibited_outcome_columns.intersection(diagnostics.columns)
    assert set(diagnostics["seed"]) == {0, 1, 7, 21, 42, 84, 123}

    seed_42 = diagnostics.loc[diagnostics["seed"] == 42].sort_values(
        "split"
    ).reset_index(drop=True)
    actual = splits.summary.sort_values("split").reset_index(drop=True)
    pd.testing.assert_series_equal(
        seed_42["row_count"], actual["row_count"], check_names=False
    )
    pd.testing.assert_series_equal(
        seed_42["feature_duplicate_groups"],
        actual["feature_duplicate_groups"],
        check_names=False,
    )

    for seed in diagnostics["seed"].unique():
        allocation = diagnostics.loc[diagnostics["seed"] == seed]
        assert allocation["row_count"].sum() == len(prepared.X)
        assert allocation["feature_duplicate_groups"].sum() == prepared.duplicate_summary[
            "feature_duplicate_groups"
        ]


def test_split_configuration_must_sum_to_one(tmp_path: Path) -> None:
    prepared = prepare_dataset(make_raw_frame())
    params = split_params(tmp_path)
    params["split"]["test_size"] = 0.25

    with pytest.raises(ValueError, match="sum to 1.0"):
        create_data_splits(prepared, params=params, output_dir=tmp_path)


def _make_sidecar_splits(tmp_path: Path):
    prepared = prepare_dataset(make_raw_frame())
    return create_data_splits(
        prepared, params=split_params(tmp_path), output_dir=tmp_path
    )


def test_train_validation_sidecars_are_keyed_separate_and_checksummed(
    tmp_path: Path,
) -> None:
    from development.sidecars import export_training_validation_sidecars

    splits = _make_sidecar_splits(tmp_path)
    manifest_path = export_training_validation_sidecars(
        splits, tmp_path / "sidecars", source_revision="test-revision"
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    output_dir = manifest_path.parent

    assert manifest["source_revision"] == "test-revision"
    assert manifest["source_dataset_sha256"] == json.loads(
        splits.split_manifest_path.read_text(encoding="utf-8")
    )["source_dataframe_sha256"]
    assert manifest["security_boundary"]["exported_splits"] == [
        "train",
        "validation",
    ]
    assert manifest["security_boundary"]["test_data_exported"] is False
    assert manifest["security_boundary"]["test_rows_written"] is False
    assert manifest["security_boundary"]["test_features_written"] is False
    assert manifest["security_boundary"]["test_labels_written"] is False
    assert manifest["feature_schema"]["columns_in_order"] == list(MODEL_FEATURE_COLUMNS)

    for partition in ("train", "validation"):
        feature_file = output_dir / f"{partition}_features.csv"
        label_file = output_dir / f"{partition}_labels.csv"
        sensitive_file = output_dir / f"{partition}_sensitive_attributes.csv"
        group_file = output_dir / f"{partition}_duplicate_groups.csv"
        features = pd.read_csv(feature_file)
        labels = pd.read_csv(label_file)
        sensitive = pd.read_csv(sensitive_file)
        groups = pd.read_csv(group_file)

        assert features.columns.tolist() == ["row_key", *MODEL_FEATURE_COLUMNS]
        assert "SEX" not in features.columns
        assert "MARRIAGE" not in features.columns
        assert labels.columns.tolist() == ["row_key", "target"]
        assert sensitive.columns.tolist() == ["row_key", "SEX", "MARRIAGE"]
        assert groups.columns.tolist() == ["row_key", "duplicate_group_id"]
        assert all(
            frame["row_key"].is_unique
            for frame in (features, labels, sensitive, groups)
        )
        assert set(features["row_key"]) == set(labels["row_key"])
        assert set(features["row_key"]) == set(sensitive["row_key"])
        assert set(features["row_key"]) == set(groups["row_key"])
        assert len(features) == manifest["partitions"][partition]["row_count"]

    assert not any(path.name.startswith("test_") for path in output_dir.iterdir())
    for filename, metadata in manifest["files"].items():
        assert metadata["row_count"] > 0
        assert metadata["unique_row_keys"] is True
        assert hashlib.sha256((output_dir / filename).read_bytes()).hexdigest() == (
            metadata["sha256"]
        )


def test_sidecar_export_rejects_missing_feature_rows(tmp_path: Path) -> None:
    from dataclasses import replace

    from development.sidecars import export_training_validation_sidecars

    splits = _make_sidecar_splits(tmp_path)
    invalid = replace(splits, X_train=splits.X_train.iloc[1:].copy())
    with pytest.raises(ValueError, match="row keys are misaligned"):
        export_training_validation_sidecars(invalid, tmp_path / "sidecars")


def test_sidecar_export_rejects_duplicate_row_keys(tmp_path: Path) -> None:
    from dataclasses import replace

    from development.sidecars import export_training_validation_sidecars

    splits = _make_sidecar_splits(tmp_path)
    keys = splits.row_keys_train.copy()
    keys.iloc[1] = keys.iloc[0]
    invalid = replace(splits, row_keys_train=keys)
    with pytest.raises(ValueError, match="row keys must be unique"):
        export_training_validation_sidecars(invalid, tmp_path / "sidecars")


def test_sidecar_export_rejects_misaligned_labels(tmp_path: Path) -> None:
    from dataclasses import replace

    from development.sidecars import export_training_validation_sidecars

    splits = _make_sidecar_splits(tmp_path)
    invalid = replace(splits, y_train=splits.y_train.iloc[::-1].copy())
    with pytest.raises(ValueError, match="labels are misaligned"):
        export_training_validation_sidecars(invalid, tmp_path / "sidecars")


def test_sidecar_export_rejects_misaligned_sensitive_attributes(
    tmp_path: Path,
) -> None:
    from dataclasses import replace

    from development.sidecars import export_training_validation_sidecars

    splits = _make_sidecar_splits(tmp_path)
    invalid = replace(
        splits,
        sensitive_train=splits.sensitive_train.iloc[::-1].copy(),
    )
    with pytest.raises(ValueError, match="sensitive attributes are misaligned"):
        export_training_validation_sidecars(invalid, tmp_path / "sidecars")


def test_sidecar_export_rejects_incorrect_feature_order(tmp_path: Path) -> None:
    from dataclasses import replace

    from development.sidecars import export_training_validation_sidecars

    splits = _make_sidecar_splits(tmp_path)
    columns = list(splits.X_train.columns)
    columns[0], columns[1] = columns[1], columns[0]
    invalid = replace(splits, X_train=splits.X_train.loc[:, columns])
    with pytest.raises(ValueError, match="canonical 21-column order"):
        export_training_validation_sidecars(invalid, tmp_path / "sidecars")


def test_sidecar_export_rejects_mismatched_duplicate_group_ids(
    tmp_path: Path,
) -> None:
    from dataclasses import replace

    from development.sidecars import export_training_validation_sidecars

    splits = _make_sidecar_splits(tmp_path)
    group_ids = splits.duplicate_group_ids_train.copy()
    group_ids.iloc[0] = group_ids.iloc[1]
    invalid = replace(splits, duplicate_group_ids_train=group_ids)
    with pytest.raises(ValueError, match="duplicate-group ID is assigned"):
        export_training_validation_sidecars(invalid, tmp_path / "sidecars")


def test_dq01_evidence_uses_training_partition_only(tmp_path: Path) -> None:
    from development.dq01 import build_dq01_training_evidence

    splits = _make_sidecar_splits(tmp_path)
    profiles, summary = build_dq01_training_evidence(splits)

    assert summary["analysis_scope"] == "training partition only"
    assert summary["test_data_used"] is False
    assert profiles.columns.tolist()[:9] == [
        "duplicate_group_id",
        "group_size",
        "non_default_count",
        "default_count",
        "default_rate",
        "has_conflicting_labels",
        "row_keys",
        "sex_counts",
        "marriage_counts",
    ]
    if not profiles.empty:
        assert set(profiles["group_size"]) >= {3}
        assert "SEX" not in profiles.columns
        assert "MARRIAGE" not in profiles.columns
