"""
Data preprocessing utilities.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, MaxAbsScaler
from sklearn.model_selection import train_test_split
try:
    from imblearn.over_sampling import SMOTE
    from imblearn.under_sampling import RandomUnderSampler
    IMBLEARN_AVAILABLE = True
except ImportError:
    IMBLEARN_AVAILABLE = False
    SMOTE = None
    RandomUnderSampler = None
    print("Warning: imbalanced-learn not installed. Imbalance handling will be disabled.")

from typing import Tuple, Optional


def preprocess_data(
    df: pd.DataFrame,
    target_column: str,
    scaler_type: str = 'standard',
    test_size: float = 0.2,
    random_state: int = 42,
    stratify: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, object]:
    """
    Preprocess data: split and scale.

    Args:
        df: Input DataFrame
        target_column: Name of target column
        scaler_type: Type of scaler ('standard', 'minmax', 'robust', 'maxabs')
        test_size: Proportion of test set
        random_state: Random seed
        stratify: Whether to use stratified split

    Returns:
        X_train, X_test, y_train, y_test, scaler
    """
    # Separate features and target
    X = df.drop(columns=[target_column])
    y = df[target_column]

    # Convert categorical target to numeric if needed
    if y.dtype == 'object' or y.dtype.name == 'category':
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        y = le.fit_transform(y)

    # Split data
    stratify_param = y if stratify else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_param
    )

    # Select and apply scaler
    scalers = {
        'standard': StandardScaler(),
        'minmax': MinMaxScaler(),
        'robust': RobustScaler(),
        'maxabs': MaxAbsScaler()
    }

    scaler = scalers.get(scaler_type.lower(), StandardScaler())

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


def handle_imbalance(
    X: np.ndarray,
    y: np.ndarray,
    method: str = 'none',
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Handle class imbalance.

    Args:
        X: Feature array
        y: Target array
        method: Imbalance handling method ('none', 'smote', 'undersample')
        random_state: Random seed

    Returns:
        Balanced X, y
    """
    if method.lower() == 'none':
        return X, y

    if not IMBLEARN_AVAILABLE:
        print("Warning: imbalanced-learn not available. Returning original data.")
        return X, y

    elif method.lower() == 'smote':
        try:
            smote = SMOTE(random_state=random_state)
            X_balanced, y_balanced = smote.fit_resample(X, y)
            return X_balanced, y_balanced
        except ValueError:
            # SMOTE might fail with too few samples
            return X, y

    elif method.lower() == 'undersample':
        rus = RandomUnderSampler(random_state=random_state)
        X_balanced, y_balanced = rus.fit_resample(X, y)
        return X_balanced, y_balanced

    return X, y


def get_class_weights(y: np.ndarray) -> dict:
    """
    Calculate class weights for imbalanced datasets.

    Args:
        y: Target array

    Returns:
        Dictionary of class weights
    """
    from sklearn.utils.class_weight import compute_class_weight

    classes = np.unique(y)
    weights = compute_class_weight('balanced', classes=classes, y=y)

    return dict(zip(classes, weights))
