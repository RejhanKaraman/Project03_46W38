"""Forecasting models for one hour ahead wind power."""

from abc import ABC, abstractmethod
import pickle

from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Column of the current power P(t) in the features from build_features
CURRENT_POWER_COLUMN = 5


class ForecastModel(ABC):
    """Base class for all forecasting models."""

    name = "Base"

    @abstractmethod
    def fit(self, x_train, y_train):
        """
        Train the model on the training dataset.

        Parameters
        ----------
        x_train : numpy.ndarray
            Training input features.
        y_train : numpy.ndarray
            Training target values.

        Returns
        -------
        ForecastModel
            The trained model.
        """

    @abstractmethod
    def predict(self, x_data):
        """
        Predict the power one hour ahead.

        Parameters
        ----------
        x_data : numpy.ndarray
            Input features.

        Returns
        -------
        numpy.ndarray
            Predicted power.
        """

    def save(self, filename):
        """
        Save the model to a file using pickle.

        Parameters
        ----------
        filename : str
            Path of the output file, e.g. "outputs/model.pkl".
        """
        with open(filename, "wb") as file:
            pickle.dump(self, file)

    @staticmethod
    def load(filename):
        """
        Load a model saved with the save method.

        Parameters
        ----------
        filename : str
            Path of the saved model.

        Returns
        -------
        ForecastModel
            The loaded model.
        """
        with open(filename, "rb") as file:
            model = pickle.load(file)

        return model

    def __repr__(self):
        return self.__class__.__name__ + "()"


class PersistenceModel(ForecastModel):
    """Persistence model: the power one hour ahead equals the current power."""

    name = "Persistence"

    def fit(self, x_train, y_train):
        """No training is needed for the persistence model."""
        return self

    def predict(self, x_data):
        """Return the current power P(t) as the forecast of P(t+1)."""
        return x_data[:, CURRENT_POWER_COLUMN]


class SklearnModel(ForecastModel):
    """
    Forecasting model based on a scikit-learn regressor.

    The input features are standardized before the regression.

    Parameters
    ----------
    regressor : sklearn estimator
        Regressor with fit and predict methods.
    """

    name = "Sklearn"

    def __init__(self, regressor):
        self.pipeline = make_pipeline(StandardScaler(), regressor)

    def fit(self, x_train, y_train):
        """Train the regressor on the training dataset."""
        self.pipeline.fit(x_train, y_train)
        return self

    def predict(self, x_data):
        """Predict the power one hour ahead."""
        return self.pipeline.predict(x_data)


class MLPModel(SklearnModel):
    """
    Feedforward neural network (multi-layer perceptron).

    Parameters
    ----------
    hidden_layer_sizes : tuple of int, optional
        Number of neurons in each hidden layer.
    random_state : int, optional
        Seed for reproducible results.
    """

    name = "MLP"

    def __init__(self, hidden_layer_sizes=(32, 16), random_state=0):
        regressor = MLPRegressor(
            hidden_layer_sizes=hidden_layer_sizes,
            max_iter=300,
            early_stopping=True,
            random_state=random_state,
        )
        super().__init__(regressor)


class RandomForestModel(SklearnModel):
    """
    Random forest regression model.

    Parameters
    ----------
    n_estimators : int, optional
        Number of trees in the forest.
    max_depth : int, optional
        Maximum depth of each tree.
    random_state : int, optional
        Seed for reproducible results.
    """

    name = "RandomForest"

    def __init__(self, n_estimators=100, max_depth=12, random_state=0):
        regressor = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=5,
            n_jobs=-1,
            random_state=random_state,
        )
        super().__init__(regressor)