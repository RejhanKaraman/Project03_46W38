"""Tests for the plotting module (functional requirements 2 and 7)."""

from pathlib import Path

import pytest
from matplotlib.figure import Figure

from windforecast.models import PersistenceModel
from windforecast.plotting import plot_timeseries, plot_prediction

INPUT_DIR = str(Path(__file__).resolve().parent.parent / "inputs")


def test_plot_timeseries():
    """The time series plot contains the selected period only."""
    fig = plot_timeseries("Power", 1, "2017-01-02", "2017-01-02", INPUT_DIR)

    assert isinstance(fig, Figure)
    line = fig.axes[0].lines[0]
    assert len(line.get_xdata()) == 24  # 24 hours of one day


def test_plot_timeseries_invalid_variable():
    """An unknown variable name raises an error."""
    with pytest.raises(ValueError):
        plot_timeseries("not_a_variable", 1, "2021-01-01", "2021-01-07",
                        INPUT_DIR)


def test_plot_prediction():
    """The prediction plot shows the real and the predicted power."""
    model = PersistenceModel()
    fig = plot_prediction(1, model, "2021-10-01", "2021-10-07", INPUT_DIR)

    assert isinstance(fig, Figure)
    assert len(fig.axes[0].lines) == 2


def test_plot_prediction_empty_period():
    """A period without data raises an error."""
    model = PersistenceModel()
    with pytest.raises(ValueError):
        plot_prediction(1, model, "2030-01-01", "2030-01-07", INPUT_DIR)