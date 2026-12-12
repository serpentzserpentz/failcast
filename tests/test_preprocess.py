# -*- coding: utf-8 -*-
"""Тесты пайплайна предобработки: build_cleaned -> build_enriched -> build_features."""
import pandas as pd

from src.data.preprocess import build_cleaned, build_enriched, build_features


def make_row(i=1, **overrides):
    row = {
        "UDI": i, "Product ID": f"P{i}", "Type": "L",
        "Air temperature": 298.1, "Process temperature": 308.6,
        "Rotational speed": 1551, "Torque": 42.8,
        "Tool wear": 0, "Target": 0, "Failure Type": "No Failure",
    }
    row.update(overrides)
    return row


def make_df(n=5, **overrides):
    return pd.DataFrame([make_row(i=i + 1, **overrides) for i in range(n)])


def test_cleaned_drops_duplicates():
    df = pd.concat([
        make_df(3),
        make_df(2, Torque=55.0),   # другой Torque -> строки не дубликаты
    ], ignore_index=True)
    out = build_cleaned(df)
    assert len(out) == 5

    dup = pd.concat([make_df(2), make_df(2)], ignore_index=True)
    out = build_cleaned(dup)
    assert len(out) == 2           # полные дубликаты удалены


def test_cleaned_fills_missing_with_median():
    df = make_df(4)
    df.loc[1, "Torque"] = None
    out = build_cleaned(df)
    assert out["Torque"].notna().all()


def test_cleaned_fixes_label_contradiction():
    df = make_df(3)
    df.loc[0, ["Target", "Failure Type"]] = [1, "No Failure"]
    out = build_cleaned(df)
    assert out.loc[0, "Failure Type"] == "Unknown Failure"
    assert out.loc[0, "Target"] == 1  # отказ не потерян


def test_cleaned_caps_outliers():
    df = make_df(50)
    df.loc[10, "Torque"] = 300.0  # экстремальный выброс
    out = build_cleaned(df)
    assert out["Torque"].max() < 300.0  # каппинг по квантилям 0.005/0.995


def test_enriched_adds_computed_features():
    out = build_enriched(build_cleaned(make_df(3)))
    for col in ("Temp_diff", "Power", "Strain", "Wear_per_rpm"):
        assert col in out.columns


def test_enriched_adds_rule_flags():
    out = build_enriched(build_cleaned(make_df(3)))
    for col in ("rule_heat_dissipation", "rule_power", "rule_overstrain", "rule_tool_wear"):
        assert col in out.columns
    assert set(out["rule_heat_dissipation"].unique()) <= {0, 1}


def test_enriched_drops_id_columns():
    out = build_enriched(build_cleaned(make_df(3)))
    assert "UDI" not in out.columns and "Product ID" not in out.columns



def test_features_one_hot_base():
    df = make_df(6)
    df["Type"] = ["L", "M", "H"] * 2   # все три категории в данных
    out = build_features(build_enriched(build_cleaned(df)), do_split=False)
    assert "Type_H" not in out.columns          # drop_first исключает первую алфавитную категорию
    assert {"Type_L", "Type_M"} <= set(out.columns)
    assert "Failure Type" not in out.columns    # исключена из ML-контура


def test_features_without_split_has_no_is_train():
    out = build_features(build_enriched(build_cleaned(make_df(6))), do_split=False)
    assert "is_train" not in out.columns
