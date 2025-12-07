"""
Classification Data Generator Module
Generates synthetic classification datasets with class-specific parameters.
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple
from sklearn.utils import resample


def generate_class_data(
    feature_configs: Dict[str, Dict[str, float]],
    n_samples: int,
    random_state: int = 42
) -> pd.DataFrame:
    """
    Generate samples for a single class with specified feature distributions.

    Parameters:
    -----------
    feature_configs : Dict[str, Dict[str, float]]
        Dictionary mapping feature names to {'mean': float, 'std': float}
    n_samples : int
        Number of samples to generate
    random_state : int
        Random seed

    Returns:
    --------
    pd.DataFrame
        Generated samples
    """
    np.random.seed(random_state)

    data = {}
    for feature_name, config in feature_configs.items():
        mean = config['mean']
        std = config['std']
        data[feature_name] = np.random.normal(mean, std, n_samples)

    return pd.DataFrame(data)


def generate_classification_dataset(
    classes: List[str],
    features: List[str],
    class_configs: Dict[str, Dict[str, Dict[str, float]]],
    n_samples_per_class: int = 100,
    random_state: int = 42,
    imbalance_ratio: Dict[str, float] = None
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Generate a complete classification dataset.

    Parameters:
    -----------
    classes : List[str]
        List of class names
    features : List[str]
        List of feature names
    class_configs : Dict[str, Dict[str, Dict[str, float]]]
        Nested dict: {class_name: {feature_name: {'mean': x, 'std': y}}}
    n_samples_per_class : int
        Base number of samples per class
    random_state : int
        Random seed
    imbalance_ratio : Dict[str, float]
        Optional class imbalance ratios (defaults to balanced)

    Returns:
    --------
    Tuple[pd.DataFrame, pd.Series]
        (X, y) features and target
    """
    np.random.seed(random_state)

    all_data = []
    all_labels = []

    for class_name in classes:
        # Calculate actual samples for this class
        if imbalance_ratio and class_name in imbalance_ratio:
            n_samples = int(n_samples_per_class * imbalance_ratio[class_name])
        else:
            n_samples = n_samples_per_class

        # Get feature configurations for this class
        feature_configs = class_configs.get(class_name, {})

        # Generate data for this class
        class_data = generate_class_data(
            feature_configs,
            n_samples,
            random_state=random_state + hash(class_name) % 1000
        )

        all_data.append(class_data)
        all_labels.extend([class_name] * n_samples)

    # Combine all data
    X = pd.concat(all_data, ignore_index=True)
    y = pd.Series(all_labels, name='Class')

    # Shuffle the dataset
    shuffle_idx = np.random.permutation(len(X))
    X = X.iloc[shuffle_idx].reset_index(drop=True)
    y = y.iloc[shuffle_idx].reset_index(drop=True)

    return X, y


def get_default_class_config(features: List[str]) -> Dict[str, Dict[str, float]]:
    """
    Generate default configuration for a class.

    Parameters:
    -----------
    features : List[str]
        List of feature names

    Returns:
    --------
    Dict[str, Dict[str, float]]
        Default configuration
    """
    config = {}
    for feature in features:
        config[feature] = {
            'mean': 100.0,
            'std': 10.0
        }
    return config


def apply_imbalance_handling(
    X: pd.DataFrame,
    y: pd.Series,
    method: str = 'none',
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Apply class imbalance handling techniques.

    Parameters:
    -----------
    X : pd.DataFrame
        Features
    y : pd.Series
        Target labels
    method : str
        Method to use: 'none', 'oversample', 'undersample'
    random_state : int
        Random seed

    Returns:
    --------
    Tuple[pd.DataFrame, pd.Series]
        Balanced (X, y)
    """
    if method == 'none':
        return X, y

    # Combine for resampling
    data = pd.concat([X, y], axis=1)

    if method == 'oversample':
        # Oversample minority classes
        max_class_size = y.value_counts().max()
        balanced_data = []

        for class_name in y.unique():
            class_data = data[data['Class'] == class_name]
            upsampled = resample(
                class_data,
                replace=True,
                n_samples=max_class_size,
                random_state=random_state
            )
            balanced_data.append(upsampled)

        data = pd.concat(balanced_data, ignore_index=True)

    elif method == 'undersample':
        # Undersample majority classes
        min_class_size = y.value_counts().min()
        balanced_data = []

        for class_name in y.unique():
            class_data = data[data['Class'] == class_name]
            downsampled = resample(
                class_data,
                replace=False,
                n_samples=min_class_size,
                random_state=random_state
            )
            balanced_data.append(downsampled)

        data = pd.concat(balanced_data, ignore_index=True)

    # Shuffle
    data = data.sample(
        frac=1, random_state=random_state).reset_index(drop=True)

    X_new = data.drop('Class', axis=1)
    y_new = data['Class']

    return X_new, y_new
