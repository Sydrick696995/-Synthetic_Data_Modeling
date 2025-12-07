"""
Modeling Module
Functions for training and using regression models.
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from typing import Tuple, Dict


class RegressionModel:
    """
    Wrapper class for regression modeling.
    """

    def __init__(self, test_size: float = 0.2, random_state: int = 42):
        """
        Initialize the regression model.

        Parameters:
        -----------
        test_size : float
            Proportion of data to use for testing
        random_state : int
            Random seed for reproducibility
        """
        self.model = LinearRegression()
        self.test_size = test_size
        self.random_state = random_state
        self.is_fitted = False

        # Store split data
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None

    def split_data(
        self,
        X: pd.DataFrame,
        y: pd.Series
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Split data into training and testing sets.

        Parameters:
        -----------
        X : pd.DataFrame
            Feature matrix
        y : pd.Series
            Target variable

        Returns:
        --------
        Tuple
            X_train, X_test, y_train, y_test
        """
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y,
            test_size=self.test_size,
            random_state=self.random_state
        )

        return self.X_train, self.X_test, self.y_train, self.y_test

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        """
        Fit the regression model.

        Parameters:
        -----------
        X : pd.DataFrame
            Feature matrix
        y : pd.Series
            Target variable
        """
        # Split data
        self.split_data(X, y)

        # Fit model
        self.model.fit(self.X_train, self.y_train)
        self.is_fitted = True

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions using the fitted model.

        Parameters:
        -----------
        X : pd.DataFrame
            Feature matrix

        Returns:
        --------
        np.ndarray
            Predictions
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")

        return self.model.predict(X)

    def get_coefficients(self) -> Dict[str, float]:
        """
        Get model coefficients.

        Returns:
        --------
        Dict
            Dictionary of feature names and their coefficients
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted first")

        coeffs = {
            'intercept': self.model.intercept_
        }

        for i, col in enumerate(self.X_train.columns):
            coeffs[col] = self.model.coef_[i]

        return coeffs

    def simulate_outcomes(self, n_simulations: int = 1000) -> np.ndarray:
        """
        Generate simulated outcomes using the fitted model.

        Parameters:
        -----------
        n_simulations : int
            Number of simulations to run

        Returns:
        --------
        np.ndarray
            Simulated predictions
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted first")

        # Generate random feature values similar to training data
        X_sim = pd.DataFrame()
        for col in self.X_train.columns:
            mean = self.X_train[col].mean()
            std = self.X_train[col].std()
            X_sim[col] = np.random.normal(mean, std, n_simulations)

        return self.predict(X_sim)
