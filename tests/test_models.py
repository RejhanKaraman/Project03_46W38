"""Tests for the models module (functional requirements 5 and 6)."""

from pathlib import Path

import numpy as np
import pytest

from windforecast.data import load_site_data, build_features, split_train_test
from windforecast.metrics import rmse
from windforecast.models import (
    ForecastModel, PersistenceModel, MLPModel, RandomForestModel)

INPUT_DIR = str(Path(__file__).resolve().parent.parent / "inputs")


def get_small_dataset():
    """Return a small training and test dataset from site 1."""
    data = load_site_data(1, INPUT_DIR)
    features, target, times = build_features(data)

    # Use only the first 3000 hours to keep the tests fast
    return split_train_test(features[:3000], target[:3000], times[:3000])


def test_persistence_model():
    """The persistence forecast equals the current power P(t)."""
    x_train, x_test, y_train, _, _, _ = get_small_dataset()
    model = PersistenceModel().fit(x_train, y_train)
    y_pred = model.predict(x_test)

    assert np.array_equal(y_pred, x_test[:, 5])
    assert model.name == "Persistence"
    assert repr(model) == "PersistenceModel()"


@pytest.mark.parametrize("model_class", [MLPModel, RandomForestModel])
def test_ml_models(model_class):
    """The ML models train, predict and beat a constant forecast."""
    x_train, x_test, y_train, y_test, _, _ = get_small_dataset()
    model = model_class().fit(x_train, y_train)
    y_pred = model.predict(x_test)

    assert y_pred.shape == y_test.shape
    constant = np.full(len(y_test), np.mean(y_train))
    assert rmse(y_test, y_pred) < rmse(y_test, constant)


def test_save_and_load(tmp_path):
    """A saved model gives the same forecast after loading."""
    x_train, x_test, y_train, _, _, _ = get_small_dataset()
    model = RandomForestModel(n_estimators=10).fit(x_train, y_train)
    filename = tmp_path / "model.pkl"

    model.save(filename)
    loaded = ForecastModel.load(filename)

    assert isinstance(loaded, RandomForestModel)
    assert np.allclose(loaded.predict(x_test), model.predict(x_test))