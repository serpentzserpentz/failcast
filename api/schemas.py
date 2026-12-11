# -*- coding: utf-8 -*-

"""Pydantic-модели входа/выхода API.

Внутренние имена полей — валидные идентификаторы Python; внешние имена
(с пробелами и скобками, как в датасете) — через alias.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class TelemetryRow(BaseModel):
    """Одна строка телеметрии станка."""

    type: Literal["L", "M", "H"] = Field(..., alias="Type", description="Качество станка: L/M/H")
    air_temperature: float = Field(..., alias="Air temperature [K]", ge=290, le=310)
    process_temperature: float = Field(..., alias="Process temperature [K]", ge=295, le=315)
    rotational_speed: float = Field(..., alias="Rotational speed [rpm]", ge=1100, le=3000)
    torque: float = Field(..., alias="Torque [Nm]", gt=0, le=200)
    tool_wear: float = Field(..., alias="Tool wear [min]", ge=0, le=255)

    model_config = {"populate_by_name": True}

    def as_dataset_row(self) -> dict:
        """Словарь с оригинальными именами колонок датасета."""
        return self.model_dump(by_alias=True)

class TelemetryBatch(BaseModel):
    rows: list[TelemetryRow] = Field(..., min_length=1, max_length=1000)


class PredictionOut(BaseModel):
    p_failure: float
    signal: bool
    model_name: str
    threshold: float


class BatchOut(BaseModel):
    predictions: list[PredictionOut]
    n: int