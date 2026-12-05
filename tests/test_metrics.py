"""Tests for the metrics module (functional requirement 3)."""

import pytest

from windforecast.metrics import mse, mae, rmse


def test_metrics_known_values():
    """The metrics match values calculated by hand."""
    y_true = [0.0, 0.5, 1.0]
    y_pred = [0.0, 0.7, 0.6]

    assert mse(y_true, y_pred) == pytest.approx(0.2 / 3)
    assert mae(y_true, y_pred) == pytest.approx(0.6 / 3)
    assert rmse(y_true, y_pred) == pytest.approx((0.2 / 3) ** 0.5)


def test_metrics_perfect_forecast():
    """A perfect forecast gives zero errors."""
    y_true = [0.1, 0.2, 0.3]

    assert mse(y_true, y_true) == 0.0
    assert mae(y_true, y_true) == 0.0
    assert rmse(y_true, y_true) == 0.0


def test_metrics_different_shapes():
    """Time series of different lengths raise an error."""
    with pytest.raises(ValueError):
        mse([0.1, 0.2, 0.3], [0.1, 0.2])