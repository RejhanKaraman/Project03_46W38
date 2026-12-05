# Project 03 – Wind power forecasting using machine learning

Project 03 for DTU course 46W38 – Scientific Programming for Wind Energy.

## 1. Overview

In this project, I developed the Python package `windforecast` for
short-term wind power forecasting. The package uses the provided hourly
meteorological observations and normalized power of four sites
(2017-01-02 to 2021-12-31).

I predict the power one hour ahead with three models:

- the persistence model, used as the baseline,
- a feedforward neural network (multi-layer perceptron, MLP),
- a random forest regression model.

I evaluate the forecasts with MSE, MAE and RMSE on a test dataset.

## 2. Functional requirements

| # | Requirement | Function / class | File |
|---|---|---|---|
| 1 | Load and parse the input data | `load_site_data` | `src/windforecast/data.py` |
| 2 | Plot a variable for a site within a period | `plot_timeseries` | `src/windforecast/plotting.py` |
| 3 | Compute MSE, MAE and RMSE | `mse`, `mae`, `rmse` | `src/windforecast/metrics.py` |
| 4 | Split into training and test datasets | `split_train_test` | `src/windforecast/data.py` |
| 5 | One hour ahead forecast with the persistence model | `PersistenceModel` | `src/windforecast/models.py` |
| 6 | One hour ahead forecast with two ML models | `MLPModel`, `RandomForestModel` | `src/windforecast/models.py` |
| 7 | Plot predicted against real power for a site, period and model | `plot_prediction` | `src/windforecast/plotting.py` |

Since the training takes some time, the trained models are saved and
loaded with `pickle` (`ForecastModel.save` and `ForecastModel.load`).

## 3. Architecture

I organized the package in four modules, each with one concern:

- `data.py` – loading of the site data, input features and
  chronological train/test split,
- `metrics.py` – error metrics,
- `models.py` – forecasting models,
- `plotting.py` – plots of the time series and of the forecasts.

The data flow from the input files to the results is:

```
 inputs/Location[x].csv
          |
          v
 +------------------+       +-------------------+
 |  load_site_data  |------>|  plot_timeseries  |----> time series plot
 +------------------+       +-------------------+
          |
          v
 +------------------+
 |  build_features  |   features at t:  wind speeds, gusts,
 +------------------+   sin/cos of direction, P(t), P(t-1), P(t-2)
          |             target:          P(t+1)
          v
 +------------------+
 | split_train_test |   first 80 % training, last 20 % test
 +------------------+
          |
          v
 +------------------+       +-------------------+
 |  ForecastModel   |<----->| outputs/models/   |
 |  fit / predict   |       |   *.pkl (pickle)  |
 +------------------+       +-------------------+
          |
          +--------------------------+
          v                          v
 +------------------+       +-------------------+
 | mse / mae / rmse |       |  plot_prediction  |----> prediction plot
 +------------------+       +-------------------+
```

The script `examples/main.py` calls these functions for all four
sites and saves the plots and a table of the error metrics in
`outputs/`.

## 4. Classes

All classes are implemented in `src/windforecast/models.py`. I used
the strategy pattern: all models have the same interface (`fit` and
`predict`), so they can be used interchangeably, for example in one
loop in `main.py`.

```
                    ForecastModel  (abstract base class)
                    fit(), predict(), save(), load()
                     /                        \
          PersistenceModel                SklearnModel
                                          /          \
                                    MLPModel    RandomForestModel
```

- **`ForecastModel`** – abstract base class. It defines the methods
  `fit` and `predict`, which every model must implement, and the
  methods `save` and `load` for saving and loading trained models with
  `pickle`.
- **`PersistenceModel`** – the power one hour ahead equals the current
  power, P(t+1) = P(t). No training is needed.
- **`SklearnModel`** – base class for the scikit-learn models. The
  input features are standardized (`StandardScaler`) before the
  regression.
- **`MLPModel`** – feedforward neural network (`MLPRegressor`) with two
  hidden layers of 32 and 16 neurons.
- **`RandomForestModel`** – random forest (`RandomForestRegressor`)
  with 100 trees and a maximum depth of 12.

## 5. Method

**Input features.** For a forecast issued at time t, I use the wind
speeds at 10 m and 100 m, the wind gusts at 10 m, the wind direction at
100 m converted to radians and encoded with sine and cosine, and the
power at t, t-1 and t-2. I do not use temperature, humidity and dew
point. The target is the power at t+1.

**Training and test datasets.** I split the data chronologically
without shuffling: the first 80 % (2017–2020) are used for training and
the last 20 % (year 2021) for testing. In this way, no future data are
used for training.

**Models.** I train one model for each site.

## 6. Results

Error metrics on the test dataset (year 2021), from
`outputs/metrics.csv`:

| Site | Model | MSE | MAE | RMSE |
|---|---|---:|---:|---:|
| 1 | Persistence | 0.001348 | 0.0262 | 0.0367 |
| 1 | MLP | 0.000165 | 0.0082 | 0.0128 |
| 1 | Random forest | 0.000181 | 0.0077 | 0.0135 |
| 2 | Persistence | 0.000869 | 0.0195 | 0.0295 |
| 2 | MLP | 0.000123 | 0.0068 | 0.0111 |
| 2 | Random forest | 0.000144 | 0.0061 | 0.0120 |
| 3 | Persistence | 0.001148 | 0.0204 | 0.0339 |
| 3 | MLP | 0.000175 | 0.0083 | 0.0132 |
| 3 | Random forest | 0.000221 | 0.0076 | 0.0149 |
| 4 | Persistence | 0.000853 | 0.0205 | 0.0292 |
| 4 | MLP | 0.000126 | 0.0071 | 0.0112 |
| 4 | Random forest | 0.000129 | 0.0061 | 0.0113 |

Both ML models reduce the RMSE by about 60–65 % compared with the
persistence model at all sites. The MLP gives the lowest RMSE, while
the random forest gives the lowest MAE at all 4 sites.

When plotting the data, I noticed that the power time series is mostly
piecewise linear, which indicates that the power was interpolated from
a coarser time resolution. The lagged power inputs P(t), P(t-1) and
P(t-2) allow the ML models to continue this linear trend, which
explains a large part of their improvement over the persistence model.
The largest forecast errors occur at sudden changes of the power.

## 7. Project structure

```
Project03_46W38/
├── examples/
│   └── main.py          Runs all functional requirements for all sites
├── inputs/              Location1.csv to Location4.csv
├── outputs/             Plots, metrics.csv, saved models (not on GitHub)
├── src/
│   └── windforecast/
│       ├── __init__.py
│       ├── data.py
│       ├── metrics.py
│       ├── models.py
│       └── plotting.py
├── tests/               pytest tests
├── .gitignore
├── LICENSE
└── README.md
```

## 8. Running the project

Required packages: NumPy, pandas, Matplotlib, scikit-learn, and pytest
and pytest-cov for the tests.

```bash
pip install numpy pandas matplotlib scikit-learn pytest pytest-cov
```

Run the example from the project folder:

```bash
python examples/main.py
```

The first run trains all models (about 1 minute) and saves them in
`outputs/models/`. Later runs load the saved models and take a few
seconds.

## 9. Tests

```bash
pytest --cov=src tests/
```

16 tests pass with 100 % coverage of `src/`.

## 10. License

MIT License, see `LICENSE`.
