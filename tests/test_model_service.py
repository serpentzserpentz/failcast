"""Тесты ModelService: контракт артефакта и предсказания."""
from __future__ import annotations

import joblib
import pandas as pd
import pytest
import sklearn
from sklearn.linear_model import LogisticRegression

from conftest import make_artifact
from api.model_service import ModelService


class NoProba:
    """Заглушка без predict_proba."""


def test_load_and_info(service):
    info = service.info()
    assert info["model_name"] == "test_model"
    assert info["threshold"] == 0.5
    assert info["n_features"] == 3
    assert info["sklearn_version"] == sklearn.__version__


def test_predict_above_threshold(service):
    out = service.predict({"feat_a": 10.0, "feat_b": 0.0, "feat_c": 0.0})
    assert out["p_failure"] >= 0.9
    assert out["signal"] is True
    assert out["model_name"] == "test_model"


def test_predict_below_threshold(service):
    out = service.predict({"feat_a": -10.0, "feat_b": 0.0, "feat_c": 0.0})
    assert out["p_failure"] <= 0.1
    assert out["signal"] is False


def test_signal_consistent_with_threshold(service):
    out = service.predict({"feat_a": 10.0, "feat_b": 0.0, "feat_c": 0.0})
    assert out["signal"] == (out["p_failure"] >= service.threshold)


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="не найден"):
        ModelService(str(tmp_path / "nope.pkl"))


def test_missing_keys(tmp_path):
    X = pd.DataFrame({"feat_a": [0.0, 1.0]})
    model = LogisticRegression().fit(X, [0, 1])
    path = tmp_path / "broken.pkl"
    joblib.dump({"model": model}, path)  # нет threshold/features/...
    with pytest.raises(ValueError, match="threshold"):
        ModelService(str(path))


def test_model_without_predict_proba(tmp_path):
    path = tmp_path / "noproba.pkl"
    joblib.dump({
        "model": NoProba(),
        "model_name": "x",
        "threshold": 0.5,
        "features": ["feat_a"],
        "sklearn_version": sklearn.__version__,
    }, path)
    with pytest.raises(TypeError, match="predict_proba"):
        ModelService(str(path))


def test_empty_features(tmp_path):
    path = tmp_path / "empty.pkl"
    joblib.dump({
        "model": LogisticRegression(), "model_name": "x", "threshold": 0.5,
        "features": [], "sklearn_version": sklearn.__version__,
    }, path)
    with pytest.raises(ValueError, match="пуст"):
        ModelService(str(path))


def test_duplicate_features(tmp_path):
    path = tmp_path / "dup.pkl"
    joblib.dump({
        "model": LogisticRegression(), "model_name": "x", "threshold": 0.5,
        "features": ["feat_a", "feat_a"], "sklearn_version": sklearn.__version__,
    }, path)
    with pytest.raises(ValueError, match="дубликат"):
        ModelService(str(path))


def test_threshold_out_of_range(tmp_path):
    path = tmp_path / "thr.pkl"
    joblib.dump({
        "model": LogisticRegression(), "model_name": "x", "threshold": 1.5,
        "features": ["feat_a"], "sklearn_version": sklearn.__version__,
    }, path)
    with pytest.raises(ValueError, match="диапазон"):
        ModelService(str(path))


def test_sklearn_version_mismatch(tmp_path):
    path = make_artifact(tmp_path, sklearn_version="0.0.1")
    with pytest.raises(RuntimeError, match="scikit-learn"):
        ModelService(str(path))


def test_predict_missing_feature(service):
    with pytest.raises(ValueError, match="Отсутствуют признаки"):
        service.predict({"feat_a": 1.0})
