# -*- coding: utf-8 -*-
"""FastAPI-сервис: предсказание отказа станка.

Сырая телеметрия проходит тот же пайплайн признаков, что и ETL
(build_cleaned -> build_enriched -> build_features из src.data.preprocess) —
производные признаки не могут разойтись с обучением.
"""
from __future__ import annotations

import logging
import re
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException

from api.config import settings
from api.model_service import ModelService
from api.schemas import TelemetryRow, TelemetryBatch, PredictionOut, BatchOut
from src.data.preprocess import build_cleaned, build_enriched, build_features

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

service: ModelService | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global service
    service = ModelService(settings.ARTIFACT_PATH)
    logger.info("ModelService поднят: %s", service.info())
    yield
    service = None


app = FastAPI(title="Machine Failure API", version="1.0", lifespan=lifespan)


def _rows_to_features(rows: list[dict]) -> pd.DataFrame:
    """Сырые строки -> матрица признаков того же вида, что и в ETL."""
    df = pd.DataFrame(rows)
    df["UDI"] = range(1, len(df) + 1)
    df["Product ID"] = [f"P{i}" for i in range(1, len(df) + 1)]
    df["Target"] = 0                     # ваш пайплайн ждёт Target, а не Machine failure
    df["Failure Type"] = "No Failure"    # build_cleaned требует колонку
    df.columns = [re.sub(r"\s*\[.*\]\s*$", "", c).strip() for c in df.columns]
    cleaned = build_cleaned(df)
    enriched = build_enriched(cleaned)
    features = build_features(enriched, do_split=False)  # иначе падение на одиночной строке
    return features.drop(columns=["Target"], errors="ignore")


@app.get("/health")
def health():
    return {"status": "ok", "model": service.info() if service else None}


@app.post("/predict", response_model=PredictionOut)
def predict(row: TelemetryRow):
    try:
        X = _rows_to_features([row.as_dataset_row()])
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Ошибка пайплайна признаков: {exc}")
    rec = X.iloc[0].to_dict()
    try:
        result = service.predict(rec)
        logger.info(
            "predict: p_failure=%.4f signal=%s model=%s",
            result["p_failure"], result["signal"], result["model_name"],
        )
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

@app.post("/predict/batch", response_model=BatchOut)
def predict_batch(batch: TelemetryBatch):
    raws = [r.as_dataset_row() for r in batch.rows]
    try:
        X = _rows_to_features(raws)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Ошибка пайплайна признаков: {exc}")
    out = [service.predict(rec.to_dict()) for _, rec in X.iterrows()]
    logger.info(
        "predict/batch: n=%d signals=%d",
        len(out), sum(1 for p in out if p["signal"]),
    )
    return {"predictions": out, "n": len(out)}