"""Plotting functions for the site data and the forecasts."""

import matplotlib.pyplot as plt

from windforecast.data import load_site_data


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