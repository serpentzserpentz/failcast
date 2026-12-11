# src/data/preprocess.py
"""Трансформации данных: raw -> cleaned -> enriched -> features.

Модуль — единая точка истины для шагов подготовки данных. Его вызывают
и ноутбук 01_data_preparation.ipynb (пошагово), и src/etl_pipeline.py
(целиком, из Docker-сервиса etl). Дублировать эту логику в ноутбуках
нельзя: расхождение ноутбук/пайплайн = невоспроизводимое обучение.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sqlalchemy import text

NUM_COLS = ["Air temperature", "Process temperature",
            "Rotational speed", "Torque", "Tool wear"]

TARGET = "Target"
FAILURE_TYPE = "Failure Type"

# Канонические категории — используются в cleaned, enriched и валидации API
TYPE_VALUES = ("L", "M", "H")
FAILURE_VALUES = (
    "No Failure", "Power Failure", "Tool Wear Failure", "Overstrain Failure",
    "Heat Dissipation Failure", "Random Failures", "Unknown Failure",
)

# Параметры обработки, зафиксированные на этапе EDA
QUANTILES = (0.005, 0.995)          # каппинг выбросов
SPLIT_RANDOM_STATE = 42
SPLIT_TEST_SIZE = 0.2

# Правила домена (мотивация — EDA и гипотезы H1-H4 в 01)
HEAT_DIFF_MAX = 8.6                 # разница температур ниже порога -> тепло не отводится
HEAT_SPEED_MAX = 1380               # низкие обороты усугубляют перегрев
POWER_MIN, POWER_MAX = 3500, 9000   # рабочая полоса мощности
STRAIN_MAX = 11000                  # перегрузка инструмента
WEAR_LOW, WEAR_HIGH = 200, 240      # зона критического износа

# Колонки, уходящие из enriched (идентификаторы не несут информации)
ID_COLUMNS = ["UDI", "Product ID"]


def build_cleaned(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Дедупликация, пропуски -> медианы, противоречия разметки, каппинг."""
    cleaned = df_raw.drop_duplicates().copy()
    for c in NUM_COLS:
        cleaned[c] = cleaned[c].fillna(cleaned[c].median())

    # Противоречия разметки: Target=1 при 'No Failure' -> Unknown Failure
    mask = (cleaned[TARGET] == 1) & (cleaned[FAILURE_TYPE] == "No Failure")
    cleaned.loc[mask, FAILURE_TYPE] = "Unknown Failure"

    for c in NUM_COLS:
        low, high = cleaned[c].quantile(list(QUANTILES))
        cleaned[c] = cleaned[c].clip(low, high)
    return cleaned


def apply_quality_contract(engine) -> int:
    """Накладывает 8 ограничений на cleaned.predictive_maintenance.

    Вызывать СТРОГО после записи cleaned в БД: to_sql(if_exists='replace')
    пересоздаёт таблицу и констрейнты теряются. Возвращает их число.
    """
    type_values = ", ".join(f"'{t}'" for t in TYPE_VALUES)
    fail_values = ", ".join(f"'{t}'" for t in FAILURE_VALUES)

    ddl_list = [
        f'ALTER TABLE cleaned.predictive_maintenance '
        f'ALTER COLUMN "{TARGET}" SET NOT NULL',
        f'ALTER TABLE cleaned.predictive_maintenance '
        f'ALTER COLUMN "{FAILURE_TYPE}" SET NOT NULL',
        'ALTER TABLE cleaned.predictive_maintenance '
        f'ADD CONSTRAINT chk_target CHECK ("{TARGET}" IN (0,1))',
        'ALTER TABLE cleaned.predictive_maintenance '
        f'ADD CONSTRAINT chk_type CHECK ("Type" IN ({type_values}))',
        'ALTER TABLE cleaned.predictive_maintenance '
        f'ADD CONSTRAINT chk_failure CHECK ("{FAILURE_TYPE}" IN ({fail_values}))',
        'ALTER TABLE cleaned.predictive_maintenance '
        'ADD CONSTRAINT chk_torque CHECK ("Torque" > 0)',
        'ALTER TABLE cleaned.predictive_maintenance '
        'ADD CONSTRAINT chk_speed CHECK ("Rotational speed" > 0)',
        'ALTER TABLE cleaned.predictive_maintenance '
        'ADD CONSTRAINT chk_wear CHECK ("Tool wear" BETWEEN 0 AND 255)',
    ]
    with engine.begin() as conn:
        for ddl in ddl_list:
            conn.execute(text(ddl))
    return len(ddl_list)


def build_enriched(cleaned: pd.DataFrame) -> pd.DataFrame:
    """Убирает идентификаторы, добавляет 4 вычисляемых признака
    и 4 rule-флага на основе доменных правил отказа."""
    enriched = cleaned.drop(columns=ID_COLUMNS).copy()

    enriched["Temp_diff"] = enriched["Process temperature"] - enriched["Air temperature"]
    enriched["Power"] = enriched["Torque"] * enriched["Rotational speed"] * 2 * np.pi / 60
    enriched["Strain"] = enriched["Tool wear"] * enriched["Torque"]
    enriched["Wear_per_rpm"] = enriched["Tool wear"] / enriched["Rotational speed"]

    enriched["rule_heat_dissipation"] = (
        (enriched["Temp_diff"] < HEAT_DIFF_MAX)
        & (enriched["Rotational speed"] < HEAT_SPEED_MAX)
    ).astype(int)
    enriched["rule_power"] = (
        (enriched["Power"] < POWER_MIN) | (enriched["Power"] > POWER_MAX)
    ).astype(int)
    enriched["rule_overstrain"] = (enriched["Strain"] > STRAIN_MAX).astype(int)
    enriched["rule_tool_wear"] = enriched["Tool wear"].between(
        WEAR_LOW, WEAR_HIGH).astype(int)
    return enriched


def build_features(enriched: pd.DataFrame, do_split: bool = True) -> pd.DataFrame:
    """One-hot кодирование Type (база L) + опционально разметка train/test.

    do_split=False — для инференса (API): split — учебная логика,
    а train_test_split невозможен на одиночной строке.
    """
    features = pd.get_dummies(enriched, columns=["Type"], prefix="Type",
                              drop_first=True, dtype=int)
    features = features.drop(columns=[FAILURE_TYPE])
    if do_split:
        train_idx, _, _, _ = train_test_split(
            features.index, features[TARGET],
            test_size=SPLIT_TEST_SIZE, stratify=features[TARGET],
            random_state=SPLIT_RANDOM_STATE,
        )
        features["is_train"] = features.index.isin(train_idx).astype(int)
    return features


def run_transformations(df_raw: pd.DataFrame):
    """Полная цепочка без БД: (cleaned, enriched, features)."""
    cleaned = build_cleaned(df_raw)
    enriched = build_enriched(cleaned)
    features = build_features(enriched)
    return cleaned, enriched, features
