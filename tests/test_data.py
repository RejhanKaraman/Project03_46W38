"""Tests for the data module (functional requirements 1 and 4)."""

from pathlib import Path

import pandas as pd
import pytest

from windforecast.data import load_site_data, build_features, split_train_test

INPUT_DIR = str(Path(__file__).resolve().parent.parent / "inputs")


def test_load_site_data():
    """The data of a site are loaded with the time as index."""
    data = load_site_data(1, INPUT_DIR)

    assert data.shape == (43800, 9)
    assert isinstance(data.index, pd.DatetimeIndex)
    assert data["Power"].iloc[0] == pytest.approx(0.1635)


def test_load_site_data_invalid_site():
    """An unknown site index raises an error."""
    with pytest.raises(ValueError):
        load_site_data(5, INPUT_DIR)


def test_build_features():
    """Features at time t and target at time t+1 are aligned."""
    data = load_site_data(1, INPUT_DIR)
    features, target, times = build_features(data)

    assert features.shape == (43797, 8)
    assert len(target) == len(times) == 43797
    # P(t), P(t-1), P(t-2) in the first row, from the first rows of the csv
    assert features[0, 5:] == pytest.approx([0.1214, 0.1424, 0.1635])
    # Target P(t+1) and its time
    assert target[0] == pytest.approx(0.1003)
    assert times[0] == pd.Timestamp("2017-01-02 03:00")


def test_split_train_test():
    """The split is chronological and keeps all samples."""
    data = load_site_data(1, INPUT_DIR)
    features, target, times = build_features(data)
    x_train, x_test, y_train, y_test, t_train, t_test = split_train_test(
        features, target, times, test_fraction=0.2)

    assert len(x_train) + len(x_test) == len(features)
    assert len(y_train) == len(x_train)
    assert len(y_test) == len(x_test)
    assert t_train[-1] < t_test[0]


def test_split_train_test_invalid_fraction():
    """A test fraction outside (0, 1) raises an error."""
    data = load_site_data(1, INPUT_DIR)
    features, target, times = build_features(data)

    with pytest.raises(ValueError):
        split_train_test(features, target, times, test_fraction=1.5)