"""
Demonstration of the windforecast package (DTU 46W38, Project 03).

The script shows how the required functions are called for the four
sites:

1. Load and parse the input data.
2. Plot time series of selected variables within a period.
3. Compute MSE, MAE and RMSE of the forecasts.
4. Split the data into training and test datasets.
5. Predict one hour ahead power with the persistence model.
6. Predict one hour ahead power with two ML models (MLP and RF).
7. Plot predicted against real power within a period.

Trained models are saved with pickle in outputs/models and loaded in
later runs, so the models are trained only once.

Run from the project folder with: python examples/main.py
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd

# Make the windforecast package in the src folder importable
PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))

# pylint: disable=wrong-import-position
from windforecast.data import (  # noqa: E402
    load_site_data, build_features, split_train_test)
from windforecast.metrics import mse, mae, rmse  # noqa: E402
from windforecast.models import (  # noqa: E402
    ForecastModel, PersistenceModel, MLPModel, RandomForestModel)
from windforecast.plotting import (  # noqa: E402
    plot_timeseries, plot_prediction)

INPUT_DIR = str(PROJECT_DIR / "inputs")
OUTPUT_DIR = PROJECT_DIR / "outputs"
MODEL_DIR = OUTPUT_DIR / "models"

SITES = [1, 2, 3, 4]
MODEL_CLASSES = [PersistenceModel, MLPModel, RandomForestModel]

# Period for the time series plots
TIMESERIES_START = "2021-01-01"
TIMESERIES_END = "2021-01-07"

# Period for the prediction plots (within the test data, year 2021)
PREDICTION_START = "2021-10-01"
PREDICTION_END = "2021-10-07"


def get_model(model_class, site_index, x_train, y_train):
    """Load a trained model from file, or train it and save it."""
    filename = MODEL_DIR / (model_class.name + "_site"
                            + str(site_index) + ".pkl")

    if filename.exists():
        print("  Loading", model_class.name, "from", filename.name)
        return ForecastModel.load(filename)

    print("  Training", model_class.name)
    model = model_class().fit(x_train, y_train)
    model.save(filename)

    return model


def main():
    """Run all functional requirements for all sites."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    results = []

    for site in SITES:
        print("Site", site)

        # 1. Load and parse the input data
        data = load_site_data(site, INPUT_DIR)
        print("  Loaded", len(data), "hourly records from",
              data.index[0], "to", data.index[-1])

        # 2. Time series of wind speed and power within a period
        for variable in ["windspeed_100m", "Power"]:
            fig = plot_timeseries(variable, site, TIMESERIES_START,
                                  TIMESERIES_END, INPUT_DIR)
            fig.savefig(OUTPUT_DIR / ("timeseries_" + variable + "_site"
                                      + str(site) + ".png"), dpi=150)
            plt.close(fig)

        # 4. Features and chronological split into training and test data
        features, target, times = build_features(data)
        x_train, x_test, y_train, y_test, _, _ = split_train_test(
            features, target, times)

        for model_class in MODEL_CLASSES:
            # 5. and 6. Persistence and ML models, one hour ahead
            model = get_model(model_class, site, x_train, y_train)
            y_pred = model.predict(x_test)

            # 3. Error metrics on the test dataset
            results.append([site, model.name, mse(y_test, y_pred),
                            mae(y_test, y_pred), rmse(y_test, y_pred)])

            # 7. Predicted against real power within a period
            fig = plot_prediction(site, model, PREDICTION_START,
                                  PREDICTION_END, INPUT_DIR)
            fig.savefig(OUTPUT_DIR / ("prediction_" + model.name + "_site"
                                      + str(site) + ".png"), dpi=150)
            plt.close(fig)

    metrics = pd.DataFrame(results,
                           columns=["Site", "Model", "MSE", "MAE", "RMSE"])
    metrics.to_csv(OUTPUT_DIR / "metrics.csv", index=False)

    print()
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()