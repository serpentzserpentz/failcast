"""Тесты pydantic-схем API: алиасы, валидация диапазонов и Literal."""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from api.schemas import TelemetryRow, TelemetryBatch

ROW = {
    "Type": "L",
    "Air temperature [K]": 298.1,
    "Process temperature [K]": 308.2,
    "Rotational speed [rpm]": 1500.0,
    "Torque [Nm]": 42.0,
    "Tool wear [min]": 10.0,
}


def test_valid_row_parses_by_alias():
    row = TelemetryRow(**ROW)
    assert row.type == "L"
    assert row.torque == 42.0
    assert row.tool_wear == 10.0


def test_dump_returns_dataset_names():
    d = TelemetryRow(**ROW).as_dataset_row()
    assert "Torque [Nm]" in d
    assert "Air temperature [K]" in d
    assert "Type" in d
    assert "torque" not in d  # внутренние имена наружу не утекают


def test_invalid_type_rejected():
    with pytest.raises(ValidationError):
        TelemetryRow(**{**ROW, "Type": "X"})


def test_torque_out_of_range_rejected():
    with pytest.raises(ValidationError):
        TelemetryRow(**{**ROW, "Torque [Nm]": 500.0})


def test_negative_tool_wear_rejected():
    with pytest.raises(ValidationError):
        TelemetryRow(**{**ROW, "Tool wear [min]": -1.0})


def test_missing_field_rejected():
    bad = {k: v for k, v in ROW.items() if k != "Rotational speed [rpm]"}
    with pytest.raises(ValidationError):
        TelemetryRow(**bad)


def test_batch_min_length():
    with pytest.raises(ValidationError):
        TelemetryBatch(rows=[])
