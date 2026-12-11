"""Общие фикстуры: фиктивный артефакт по контракту ноутбука 04 и ModelService."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest
import sklearn
from sklearn.linear_model import LogisticRegression

# Признаки фиктивной модели: тесты самодостаточны и не зависят от реального
# списка признаков из ноутбука 04 (для него есть отдельный smoke-тест).
FEATURES = ["feat_a", "feat_b", "feat_c"]


def make_artifact(tmp_path, **overrides):
    """Собирает валидный артефакт и сохраняет его в tmp_path; overrides подменяют ключи."""
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(60, len(FEATURES))), columns=FEATURES)
    y = (X["feat_a"] > 0).astype(int)  # линейно разделимо по feat_a
    model = LogisticRegression().fit(X, y)
    artifact = {
        "model": model,
        "model_name": "test_model",
        "threshold": 0.5,
        "features": list(FEATURES),
        "sklearn_version": sklearn.__version__,
    }
    artifact.update(overrides)
    path = tmp_path / "model.pkl"
    joblib.dump(artifact, path)
    return path


@pytest.fixture
def artifact_path(tmp_path):
    return make_artifact(tmp_path)


@pytest.fixture
def service(artifact_path):
    from api.model_service import ModelService
    return ModelService(str(artifact_path))
