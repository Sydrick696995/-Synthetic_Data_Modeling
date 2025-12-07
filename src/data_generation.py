"""
Data Generation Module
Generates synthetic datasets with known properties for modeling and simulation.
"""

import numpy as np
import pandas as pd
from sklearn.datasets import make_regression
from typing import Tuple


def generate_synthetic_data(
    n_samples: int = 1000,
    n_features: int = 3,
    noise_level: float = 10.0,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Generate a synthetic regression dataset with known properties.

    Parameters:
    -----------
    n_samples : int
        Number of samples to generate
    n_features : int
        Number of features (predictors)
    noise_level : float
        Standard deviation of Gaussian noise
    random_state : int
        Random seed for reproducibility

    Returns:
    --------
    X : pd.DataFrame
        Feature matrix
    y : pd.Series
        Target variable
    """
    np.random.seed(random_state)

    # Generate base regression data
    X, y = make_regression(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_features,
        noise=noise_level,
        random_state=random_state
    )

    # Create DataFrame with named features
    feature_names = [f'Feature_{i+1}' for i in range(n_features)]
    X_df = pd.DataFrame(X, columns=feature_names)
    y_series = pd.Series(y, name='Target')

    return X_df, y_series


def add_correlation(
    X: pd.DataFrame,
    correlation_strength: float = 0.8,
    random_state: int = 42
) -> pd.DataFrame:
    """
    Add a highly correlated feature to the dataset.

    Parameters:
    -----------
    X : pd.DataFrame
        Original feature matrix
    correlation_strength : float
        Correlation coefficient (0 to 1)
    random_state : int
        Random seed

    Returns:
    --------
    pd.DataFrame
        Feature matrix with additional correlated feature
    """
    np.random.seed(random_state)

    # Create correlated feature based on Feature_1
    noise = np.random.normal(0, 1 - correlation_strength, len(X))
    correlated_feature = correlation_strength * X['Feature_1'] + noise

    X_new = X.copy()
    X_new['Correlated_Feature'] = correlated_feature

    return X_new


def get_data_properties(X: pd.DataFrame, y: pd.Series) -> dict:
    """
    Extract known properties of the generated data.

    Parameters:
    -----------
    X : pd.DataFrame
        Feature matrix
    y : pd.Series
        Target variable

    Returns:
    --------
    dict
        Dictionary containing data properties
    """
    properties = {
        'n_samples': len(X),
        'n_features': len(X.columns),
        'feature_means': X.mean().to_dict(),
        'feature_stds': X.std().to_dict(),
        'target_mean': y.mean(),
        'target_std': y.std(),
        'correlation_matrix': X.corr().to_dict()
    }

    return properties
