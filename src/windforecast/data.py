"""Loading of the provided site data."""

import numpy as np
import pandas as pd


def load_site_data(site_index, input_dir="inputs"):
    """
    Load and parse the data of one site.

    Parameters
    ----------
    site_index : int
        Index of the site (1, 2, 3 or 4).
    input_dir : str, optional
        Folder containing the Location[x].csv files.

    Returns
    -------
    pandas.DataFrame
        Site data with the time stamps as index.
    """
    if site_index not in [1, 2, 3, 4]:
        raise ValueError("site_index must be 1, 2, 3 or 4.")

    filename = input_dir + "/Location" + str(site_index) + ".csv"

    data = pd.read_csv(filename, index_col=0, parse_dates=True)

    return data

def build_features(data):
    """
    Build the input features and the target for one hour ahead forecasts.

    The features at time t are the wind speeds at 10 m and 100 m, the
    wind gusts at 10 m, the sine and cosine of the wind direction at
    100 m, and the power at t, t-1 and t-2. The target is the power at
    t+1.

    Parameters
    ----------
    data : pandas.DataFrame
        Site data as returned by load_site_data.

    Returns
    -------
    features : numpy.ndarray
        Input features, one row per time step and one column per feature.
    target : numpy.ndarray
        Power one hour ahead.
    times : pandas.DatetimeIndex
        Time of the target values.
    """
    power = data["Power"].to_numpy()
    n_total = len(power)

    # Rows from t = 2 (two earlier values needed) to t = N-2 (t+1 needed)
    start = 2
    end = n_total - 1

    direction = np.deg2rad(data["winddirection_100m"].to_numpy())

    features = np.column_stack((
        data["windspeed_100m"].to_numpy()[start:end],
        data["windspeed_10m"].to_numpy()[start:end],
        data["windgusts_10m"].to_numpy()[start:end],
        np.sin(direction[start:end]),
        np.cos(direction[start:end]),
        power[start:end],          # P(t)
        power[start - 1:end - 1],  # P(t-1)
        power[start - 2:end - 2],  # P(t-2)
    ))

    target = power[start + 1:end + 1]  # P(t+1)
    times = data.index[start + 1:end + 1]

    return features, target, times


def split_train_test(features, target, times, test_fraction=0.2):
    """
    Split the data chronologically into training and test datasets.

    The data are not shuffled: the first part of the time series is
    used for training and the last part for testing.

    Parameters
    ----------
    features : numpy.ndarray
        Input features.
    target : numpy.ndarray
        Target values.
    times : pandas.DatetimeIndex
        Time of the target values.
    test_fraction : float, optional
        Fraction of the data used for testing (between 0 and 1).

    Returns
    -------
    tuple
        (x_train, x_test, y_train, y_test, times_train, times_test)
    """
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1.")

    n_train = int(len(target) * (1 - test_fraction))

    x_train = features[:n_train]
    x_test = features[n_train:]
    y_train = target[:n_train]
    y_test = target[n_train:]
    times_train = times[:n_train]
    times_test = times[n_train:]

    return x_train, x_test, y_train, y_test, times_train, times_test