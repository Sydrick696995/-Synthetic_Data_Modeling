"""
Demo Datasets Module
Provides pre-configured datasets for algorithm demonstrations.
"""

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification, make_circles, make_moons, make_blobs
from typing import Tuple


def get_demo_dataset(dataset_name: str, n_samples: int = 300, random_state: int = 42) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Generate a demo dataset for algorithm testing.

    Parameters:
    -----------
    dataset_name : str
        Name of the dataset to generate
    n_samples : int
        Number of samples
    random_state : int
        Random seed

    Returns:
    --------
    Tuple[pd.DataFrame, pd.Series]
        (X, y) features and labels
    """
    np.random.seed(random_state)

    if dataset_name == "Linearly Separable":
        X, y = make_classification(
            n_samples=n_samples,
            n_features=2,
            n_redundant=0,
            n_informative=2,
            n_clusters_per_class=1,
            class_sep=2.0,
            random_state=random_state
        )
        feature_names = ['Feature 1', 'Feature 2']

    elif dataset_name == "Circles":
        X, y = make_circles(
            n_samples=n_samples,
            noise=0.1,
            factor=0.5,
            random_state=random_state
        )
        feature_names = ['X', 'Y']

    elif dataset_name == "Moons":
        X, y = make_moons(
            n_samples=n_samples,
            noise=0.15,
            random_state=random_state
        )
        feature_names = ['X', 'Y']

    elif dataset_name == "Blobs (3 classes)":
        X, y = make_blobs(
            n_samples=n_samples,
            n_features=2,
            centers=3,
            cluster_std=1.5,
            random_state=random_state
        )
        feature_names = ['Feature 1', 'Feature 2']

    elif dataset_name == "Overlapping Classes":
        X, y = make_classification(
            n_samples=n_samples,
            n_features=2,
            n_redundant=0,
            n_informative=2,
            n_clusters_per_class=1,
            class_sep=0.5,
            random_state=random_state
        )
        feature_names = ['Feature 1', 'Feature 2']

    elif dataset_name == "High Dimensional":
        X, y = make_classification(
            n_samples=n_samples,
            n_features=10,
            n_informative=8,
            n_redundant=2,
            random_state=random_state
        )
        feature_names = [f'Feature {i+1}' for i in range(10)]

    else:  # Default
        X, y = make_classification(
            n_samples=n_samples,
            n_features=2,
            n_redundant=0,
            n_informative=2,
            random_state=random_state
        )
        feature_names = ['Feature 1', 'Feature 2']

    X_df = pd.DataFrame(X, columns=feature_names)
    y_series = pd.Series(y, name='Class')
    y_series = y_series.map({0: 'Class A', 1: 'Class B', 2: 'Class C'})

    return X_df, y_series


def get_dataset_descriptions() -> dict:
    """
    Get descriptions of available demo datasets.

    Returns:
    --------
    dict
        Dictionary mapping dataset names to descriptions
    """
    return {
        "Linearly Separable": "Two classes that can be separated by a straight line. Ideal for linear classifiers.",
        "Circles": "Non-linear data arranged in concentric circles. Tests algorithm's ability to handle non-linear boundaries.",
        "Moons": "Two interleaving half circles. Classic non-linear classification problem.",
        "Blobs (3 classes)": "Three distinct clusters. Multi-class classification with clear separation.",
        "Overlapping Classes": "Two classes with significant overlap. Tests robustness to ambiguous data.",
        "High Dimensional": "10-dimensional feature space. Tests scalability and curse of dimensionality handling."
    }
