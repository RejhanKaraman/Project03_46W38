"""Loading of the provided site data."""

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