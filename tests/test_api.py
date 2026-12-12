"""Тесты HTTP-слоя: /health, /predict, /predict/batch.

Пайплайн признаков замокан (_rows_to_features): тесты API не должны зависеть
от веса трансформаций preprocess. Интеграция с реальным пайплайном
проверяется ручным прогоном эндпоинта в Docker (см. README).
"""
from __future__ import annotations

import pandas as pd
import pytest

FEATURES = ["feat_a", "feat_b", "feat_c"]

ROW = {
    "Type": "L",
    "Air temperature [K]": 298.1,
    "Process temperature [K]": 308.2,
    "Rotational speed [rpm]": 1500.0,
    "Torque [Nm]": 42.0,
    "Tool wear [min]": 10.0,
}


@pytest.fixture
def client(monkeypatch, artifact_path):
    """TestClient с реальным lifespan и замоканным пайплайном признаков.

    Мок согласован с фиктивной моделью из conftest: Torque >= 50 -> feat_a=10
    (сигнал), иначе feat_a=-10 (нет сигнала).
    """
    import api.main as main_mod
    import api.config as config

    monkeypatch.setattr(config.settings, "ARTIFACT_PATH", str(artifact_path))

    def fake_features(rows):
        data = [{"feat_a": 10.0 if r["Torque [Nm]"] >= 50 else -10.0,
                 "feat_b": 0.0, "feat_c": 0.0} for r in rows]
        return pd.DataFrame(data, columns=FEATURES)

    monkeypatch.setattr(main_mod, "_rows_to_features", fake_features)

    from fastapi.testclient import TestClient
    with TestClient(main_mod.app) as c:  # with-блок запускает lifespan
        yield c


def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model"]["model_name"] == "test_model"


def test_predict_signal_true(client):
    r = client.post("/predict", json={**ROW, "Torque [Nm]": 60.0})
    assert r.status_code == 200
    body = r.json()
    assert body["signal"] is True
    assert body["p_failure"] >= 0.9


def test_predict_signal_false(client):
    r = client.post("/predict", json=ROW)  # Torque 42 < 50
    assert r.status_code == 200
    assert r.json()["signal"] is False


def test_predict_rejects_invalid_type(client):
    r = client.post("/predict", json={**ROW, "Type": "X"})
    assert r.status_code == 422


def test_predict_rejects_missing_field(client):
    bad = {k: v for k, v in ROW.items() if k != "Tool wear [min]"}
    r = client.post("/predict", json=bad)
    assert r.status_code == 422


def test_predict_batch(client):
    r = client.post("/predict/batch", json={"rows": [ROW, {**ROW, "Torque [Nm]": 60.0}]})
    assert r.status_code == 200
    body = r.json()
    assert body["n"] == 2
    assert [p["signal"] for p in body["predictions"]] == [False, True]

