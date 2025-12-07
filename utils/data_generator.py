"""
Synthetic data generation module.
Generates medical datasets with customizable features and distributions.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional


def generate_medical_data(
    n_samples: int = 1000,
    random_state: int = 42
) -> pd.DataFrame:
    """
    Generate a basic medical synthetic dataset.

    Args:
        n_samples: Number of samples to generate
        random_state: Random seed for reproducibility

    Returns:
        DataFrame with medical features and disease risk
    """
    np.random.seed(random_state)

    # Generate features with realistic medical distributions
    age = np.random.normal(50, 15, n_samples).clip(18, 90)
    blood_pressure = np.random.normal(120, 20, n_samples).clip(80, 200)
    glucose = np.random.normal(100, 25, n_samples).clip(70, 300)
    bmi = np.random.normal(26, 5, n_samples).clip(15, 50)

    # Create risk score based on features with some noise
    risk_score = (
        0.3 * (age - 18) / 72 +
        0.25 * (blood_pressure - 80) / 120 +
        0.25 * (glucose - 70) / 230 +
        0.2 * (bmi - 15) / 35
    ) * 100

    # Add noise
    risk_score += np.random.normal(0, 5, n_samples)
    risk_score = risk_score.clip(0, 100)

    # Create risk categories
    risk_category = pd.cut(
        risk_score,
        bins=[0, 30, 60, 100],
        labels=['Low', 'Medium', 'High']
    )

    df = pd.DataFrame({
        'Age': age,
        'Blood_Pressure': blood_pressure,
        'Glucose_Level': glucose,
        'BMI': bmi,
        'Risk_Score': risk_score,
        'Risk_Category': risk_category
    })

    return df


def generate_synthetic_data(
    features: List[str],
    classes: List[str],
    class_params: Dict[str, Dict[str, Dict[str, float]]],
    n_samples: int = 1000,
    random_state: int = 42
) -> pd.DataFrame:
    """
    Generate custom synthetic dataset with class-specific feature distributions.

    Args:
        features: List of feature names
        classes: List of class names
        class_params: Dictionary mapping classes to feature parameters
                     Format: {class: {feature: {'mean': x, 'std': y}}}
        n_samples: Total number of samples
        random_state: Random seed

    Returns:
        DataFrame with generated data
    """
    np.random.seed(random_state)

    samples_per_class = n_samples // len(classes)
    data_list = []

    for class_name in classes:
        class_data = {'Class': [class_name] * samples_per_class}

        for feature in features:
            if class_name in class_params and feature in class_params[class_name]:
                params = class_params[class_name][feature]
                mean = params.get('mean', 0)
                std = params.get('std', 1)

                values = np.random.normal(mean, std, samples_per_class)
                class_data[feature] = values
            else:
                # Default random values
                class_data[feature] = np.random.normal(0, 1, samples_per_class)

        data_list.append(pd.DataFrame(class_data))

    df = pd.concat(data_list, ignore_index=True)

    # Shuffle the data
    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)

    return df


def add_noise(data: pd.DataFrame, noise_level: float = 0.1) -> pd.DataFrame:
    """
    Add Gaussian noise to numerical features.

    Args:
        data: Input DataFrame
        noise_level: Standard deviation of noise as fraction of feature std

    Returns:
        DataFrame with added noise
    """
    noisy_data = data.copy()
    numerical_cols = data.select_dtypes(include=[np.number]).columns

    for col in numerical_cols:
        if col != 'Class':
            noise = np.random.normal(
                0, data[col].std() * noise_level, len(data))
            noisy_data[col] += noise

    return noisy_data


def generate_correlated_features(
    n_samples: int,
    correlation_matrix: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
    random_state: int = 42
) -> np.ndarray:
    """
    Generate correlated features using Cholesky decomposition.

    Args:
        n_samples: Number of samples
        correlation_matrix: Desired correlation matrix
        means: Mean values for each feature
        stds: Standard deviations for each feature
        random_state: Random seed

    Returns:
        Array of correlated features
    """
    np.random.seed(random_state)

    # Cholesky decomposition
    L = np.linalg.cholesky(correlation_matrix)

    # Generate uncorrelated standard normal variables
    uncorrelated = np.random.randn(n_samples, len(means))

    # Transform to get correlated variables
    correlated = uncorrelated @ L.T

    # Scale and shift
    for i in range(len(means)):
        correlated[:, i] = correlated[:, i] * stds[i] + means[i]

    return correlated
