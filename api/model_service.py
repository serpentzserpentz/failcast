# -*- coding: utf-8 -*-
"""Сервис инференса: загрузка артефакта с проверкой контракта и предсказание."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib

logger = logging.getLogger(__name__)


class ModelService:
    """Обёртка над сохранённой моделью.

    Загружает артефакт, проверяет контракт (5 проверок) и отдаёт предсказания
    в едином формате: p_failure, signal, model_name, threshold.
    """

    def __init__(self, artifact_path: str):
        self.artifact_path = str(artifact_path)
        self._load()

    # ---------- Загрузка и проверки контракта ----------

    def _load(self) -> None:
        path = Path(self.artifact_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Артефакт модели не найден: {path}. "
                "Запустите ноутбук 04 или передайте ARTIFACT_PATH."
            )

        artifact = joblib.load(path)

        # 1. Структура артефакта
        required = {"model", "model_name", "threshold", "features", "sklearn_version"}
        missing = required - set(artifact)
        if missing:
            raise ValueError(
                f"В артефакте нет ключей: {', '.join(sorted(missing))}. "
                f"Ожидались: {', '.join(sorted(required))}"
            )

        model = artifact["model"]

        # 2. У модели есть predict_proba (классификатор, а не регрессор)
        if not hasattr(model, "predict_proba"):
            raise TypeError(
                f"Модель {artifact['model_name']!r} не имеет predict_proba — "
                "нужен классификатор вероятностей."
            )

        # 3. Список признаков непустой и без дубликатов
        features = list(artifact["features"])
        if not features:
            raise ValueError("Список признаков в артефакте пуст.")
        if len(features) != len(set(features)):
            raise ValueError("В списке признаков есть дубликаты.")

        # 4. Порог в допустимом диапазоне
        threshold = float(artifact["threshold"])
        if not 0.0 < threshold < 1.0:
            raise ValueError(f"Порог {threshold} вне допустимого диапазона (0, 1).")

        # 5. Версия sklearn совпадает со средой инференса
        import sklearn
        art_version = artifact["sklearn_version"]
        if art_version != sklearn.__version__:
            raise RuntimeError(
                f"Артефакт обучен на scikit-learn {art_version}, "
                f"среда инференса: {sklearn.__version__}. "
                "Согласуйте версии, иначе поведение модели не гарантировано."
            )

        self.model = model
        self.model_name = artifact["model_name"]
        self.threshold = threshold
        self.features = features
        self.sklearn_version = art_version
        logger.info("Модель %s загружена, порог=%.3f, признаков=%d",
                    self.model_name, self.threshold, len(self.features))

    # ---------- Предсказание ----------

    def predict(self, row: dict[str, Any]) -> dict[str, Any]:
        """Предсказание по одной строке: dict имя_признака -> значение."""
        onehot = {f for f in self.features if f.startswith("Type_")}
        missing = [f for f in self.features
                   if f not in row and f not in onehot]
        if missing:
            raise ValueError(f"Отсутствуют признаки: {', '.join(missing)}")

        import pandas as pd
        # reindex добирает one-hot колонки, которых нет в данных,
        # нулями: отсутствующая категория = все фиктивные признаки в 0
        X = pd.DataFrame([row]).reindex(columns=self.features, fill_value=0)
        proba = float(self.model.predict_proba(X)[0, 1])
        return {
            "p_failure": round(proba, 4),
            "signal": proba >= self.threshold,
            "model_name": self.model_name,
            "threshold": self.threshold,
        }


    def info(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "threshold": self.threshold,
            "n_features": len(self.features),
            "sklearn_version": self.sklearn_version,
        }