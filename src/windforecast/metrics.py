"""Error metrics for a forecasted time series against the real one."""

import numpy as np


def _check_inputs(y_true, y_pred):
    """Convert the inputs to NumPy arrays and check their shapes."""
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)

    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape.")

    return y_true, y_pred


def mse(y_true, y_pred):
    """
    Compute the mean squared error (MSE).

    Parameters
    ----------
    y_true : array_like
        Real time series.
    y_pred : array_like
        Forecasted time series.

    Returns
    -------
    float
        Mean squared error.
    """
    y_true, y_pred = _check_inputs(y_true, y_pred)
    return np.mean((y_pred - y_true) ** 2)


def mae(y_true, y_pred):
    """
    Compute the mean absolute error (MAE).

    Parameters
    ----------
    y_true : array_like
        Real time series.
    y_pred : array_like
        Forecasted time series.

    Returns
    -------
    float
        Mean absolute error.
    """
    y_true, y_pred = _check_inputs(y_true, y_pred)
    return np.mean(np.abs(y_pred - y_true))


def rmse(y_true, y_pred):
    """
    Compute the root mean square error (RMSE).

    Parameters
    ----------
    y_true : array_like
        Real time series.
    y_pred : array_like
        Forecasted time series.

    Returns
    -------
    float
        Root mean square error.
    """
    return np.sqrt(mse(y_true, y_pred))