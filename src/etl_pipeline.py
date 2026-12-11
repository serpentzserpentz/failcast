"""
etl_pipeline.py — запускаемый ETL-скрипт: CSV -> слои raw/cleaned/enriched/features
в PostgreSQL. Является ENTRYPOINT сервиса `etl` в docker-compose.

Логика трансформаций живёт в src/data/preprocess.py (run_transformations +
apply_quality_contract), соединение — в src/utils/db.py. Этот файл только
оркестрирует шаги, пишет в БД и логирует.

Запуск:
    python -m src.etl_pipeline                    # путь из DATA_PATH окружения
    python -m src.etl_pipeline data/ai4i2020.csv  # или явно первым аргументом
"""

import logging
import os
import sys

import pandas as pd
from sqlalchemy import text

from src.data.load_data import load_raw
from src.data.preprocess import (apply_quality_contract, build_cleaned,
                                 build_enriched, build_features)
from src.utils.db import get_engine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("etl")

CHUNKSIZE = 10_000
SCHEMAS = ["raw", "cleaned", "enriched", "features"]


def _resolve_csv_path() -> str:
    """Путь к CSV: первый аргумент CLI, затем DATA_PATH из окружения."""
    if len(sys.argv) > 1:
        return sys.argv[1]
    env_path = os.environ.get("DATA_PATH")
    if env_path:
        return env_path
    raise SystemExit(
        "Путь к CSV не задан. Передайте его аргументом "
        "(python -m src.etl_pipeline data/ai4i2020.csv) "
        "или через переменную окружения DATA_PATH."
    )


def _write(df: pd.DataFrame, table: str, schema: str, engine) -> None:
    df.to_sql(table, engine, schema=schema,
              if_exists="replace", index=False, chunksize=CHUNKSIZE)


def run_etl(engine=None, csv_path: str | None = None) -> dict:
    """
    Полный ETL-проход: RAW -> CLEANED -> контракт -> ENRICHED -> FEATURES.

    Args:
        engine: SQLAlchemy-движок; по умолчанию берётся из src.utils.db.
        csv_path: путь к исходному CSV; по умолчанию _resolve_csv_path().

    Returns:
        dict с формами слоёв и числом созданных ограничений контракта.

    Raises:
        RuntimeError: нарушение контракта качества или иная ошибка БД —
            транзакция откатывается engine.begin().
    """
    engine = engine or get_engine()
    csv_path = csv_path or _resolve_csv_path()
    log.info("ETL запущен, источник: %s", csv_path)

    # ---------- RAW ----------
    df_raw = load_raw(csv_path)
    with engine.begin() as conn:
        for s in SCHEMAS:
            conn.execute(text(f"CREATE SCHEMA IF NOT EXISTS {s};"))
    _write(df_raw, "predictive_maintenance", "raw", engine)
    log.info("RAW записан: %s строк, %s колонок", *df_raw.shape)

    # ---------- CLEANED ----------
    cleaned = build_cleaned(df_raw)
    _write(cleaned, "predictive_maintenance", "cleaned", engine)
    log.info("CLEANED записан: %s строк", len(cleaned))

    # ---------- Контракт качества (8 ограничений) ----------
    n_constraints = apply_quality_contract(engine)
    log.info("Контракт качества: создано ограничений: %s", n_constraints)
    if n_constraints != 8:
        raise RuntimeError(
            f"Контракт вернул {n_constraints} ограничений вместо 8 — "
            "проверьте DDL в preprocess.apply_quality_contract"
        )

    # ---------- ENRICHED ----------
    enriched = build_enriched(cleaned)
    _write(enriched, "predictive_maintenance", "enriched", engine)
    log.info("ENRICHED записан: %s строк, %s колонок", *enriched.shape)

    # ---------- FEATURES ----------
    features = build_features(enriched)
    _write(features, "ml_features", "features", engine)
    log.info(
        "FEATURES записаны: %s строк, %s признаков; "
        "train=%s, test=%s, доля отказов в train=%.4f",
        len(features),
        len(features.columns) - 2,  # минус Target и is_train
        int(features["is_train"].sum()),
        int((1 - features["is_train"]).sum()),
        features.loc[features.is_train == 1, "Target"].mean(),
    )

    summary = {
        "raw": df_raw.shape,
        "cleaned": cleaned.shape,
        "enriched": enriched.shape,
        "features": features.shape,
        "constraints": n_constraints,
        "train_rows": int(features["is_train"].sum()),
        "test_rows": int((1 - features["is_train"]).sum()),
    }
    log.info("ETL завершён: %s", summary)
    return summary


def main() -> None:
    try:
        run_etl()
    except SystemExit:
        raise
    except Exception:
        log.exception("ETL упал с ошибкой")
        sys.exit(1)


if __name__ == "__main__":
    main()
