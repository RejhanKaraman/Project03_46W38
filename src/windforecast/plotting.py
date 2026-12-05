"""Plotting functions for the site data and the forecasts."""

import matplotlib.pyplot as plt
import pandas as pd

from windforecast.data import load_site_data, build_features


def plot_timeseries(variable_name, site_index, starting_time, ending_time,
                    input_dir="inputs"):
    """
    Plot the time series of a variable for a site within a period.

    Parameters
    ----------
    variable_name : str
        Name of the variable, e.g. "windspeed_100m" or "Power".
    site_index : int
        Index of the site (1, 2, 3 or 4).
    starting_time : str
        Start of the period, e.g. "2021-01-01".
    ending_time : str
        End of the period, e.g. "2021-01-07".
    input_dir : str, optional
        Folder containing the Location[x].csv files.

    Returns
    -------
    matplotlib.figure.Figure
        Figure containing the plot.
    """
    data = load_site_data(site_index, input_dir)

    if variable_name not in data.columns:
        raise ValueError("Unknown variable: " + variable_name)

    selected = data.loc[starting_time:ending_time, variable_name]

    fig, ax = plt.subplots(figsize=(10, 4))

    ax.plot(selected.index, selected.values)
    ax.set_xlabel("Time")
    ax.set_ylabel(variable_name)
    ax.set_title("Site " + str(site_index) + ": " + variable_name)
    ax.grid()
    fig.tight_layout()

    return fig


def plot_prediction(site_index, model, starting_time, ending_time,
                    input_dir="inputs"):
    """
    Plot predicted against real power for a site, a period and a model.

    The period should be chosen within the test dataset, so that the
    model is evaluated on data that were not used for training.

    Parameters
    ----------
    site_index : int
        Index of the site (1, 2, 3 or 4).
    model : ForecastModel
        Trained forecasting model for this site.
    starting_time : str
        Start of the period, e.g. "2021-10-01".
    ending_time : str
        End of the period, e.g. "2021-10-07".
    input_dir : str, optional
        Folder containing the Location[x].csv files.

    Returns
    -------
    matplotlib.figure.Figure
        Figure containing the plot.
    """
    data = load_site_data(site_index, input_dir)
    features, target, times = build_features(data)

    real = pd.Series(target, index=times)
    predicted = pd.Series(model.predict(features), index=times)

    real = real.loc[starting_time:ending_time]
    predicted = predicted.loc[starting_time:ending_time]

    if real.empty:
        raise ValueError("No data in the selected period.")

    fig, ax = plt.subplots(figsize=(10, 4))

    ax.plot(real.index, real.values, color="black", label="Real")
    ax.plot(predicted.index, predicted.values, linestyle="--",
            label=model.name)
    ax.set_xlabel("Time")
    ax.set_ylabel("Normalized power [-]")
    ax.set_title("Site " + str(site_index)
                 + ": real vs. predicted power (" + model.name + ")")
    ax.legend()
    ax.grid()
    fig.tight_layout()

    return fig