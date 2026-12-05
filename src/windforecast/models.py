"""Forecasting models for one hour ahead wind power."""

from abc import ABC, abstractmethod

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
    