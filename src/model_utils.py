"""
Model Utilities Module
Functions for saving, loading, and using trained models.
"""

import pickle
import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple
import streamlit as st


def save_model(model, filename: str = 'model.pkl'):
    """
    Save a trained model to a pickle file.

    Parameters:
    -----------
    model : ClassificationModel
        Trained model
    filename : str
        Output filename

    Returns:
    --------
    bytes
        Pickled model bytes
    """
    return pickle.dumps(model.model)


def save_scaler(scaler, filename: str = 'scaler.pkl'):
    """
    Save a scaler to a pickle file.

    Parameters:
    -----------
    scaler : Scaler
        Fitted scaler
    filename : str
        Output filename

    Returns:
    --------
    bytes
        Pickled scaler bytes
    """
    return pickle.dumps(scaler)


def load_model(file_bytes):
    """
    Load a model from uploaded file.

    Parameters:
    -----------
    file_bytes : bytes
        Pickled model bytes

    Returns:
    --------
    model
        Loaded model
    """
    try:
        return pickle.loads(file_bytes)
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None


def load_scaler(file_bytes):
    """
    Load a scaler from uploaded file.

    Parameters:
    -----------
    file_bytes : bytes
        Pickled scaler bytes

    Returns:
    --------
    scaler
        Loaded scaler
    """
    try:
        return pickle.loads(file_bytes)
    except Exception as e:
        st.error(f"Error loading scaler: {str(e)}")
        return None


def make_prediction(
    model,
    scaler,
    feature_values: Dict[str, float],
    label_encoder=None
) -> Tuple[Any, np.ndarray]:
    """
    Make a prediction using the loaded model and scaler.

    Parameters:
    -----------
    model : sklearn model
        Trained model
    scaler : sklearn scaler
        Fitted scaler
    feature_values : Dict[str, float]
        Dictionary of feature names to values
    label_encoder : LabelEncoder
        Optional label encoder for classification

    Returns:
    --------
    Tuple[Any, np.ndarray]
        (prediction, probabilities)
    """
    # Create DataFrame from feature values
    X_new = pd.DataFrame([feature_values])

    # Scale features
    X_scaled = scaler.transform(X_new)

    # Make prediction
    prediction = model.predict(X_scaled)[0]

    # Get probabilities if available
    probabilities = None
    if hasattr(model, 'predict_proba'):
        probabilities = model.predict_proba(X_scaled)[0]

    # Decode label if encoder provided
    if label_encoder is not None:
        prediction = label_encoder.inverse_transform([prediction])[0]

    return prediction, probabilities


def generate_random_values(feature_names: list, X: pd.DataFrame = None) -> Dict[str, float]:
    """
    Generate random feature values based on training data statistics.

    Parameters:
    -----------
    feature_names : list
        List of feature names
    X : pd.DataFrame
        Training data (optional, for realistic ranges)

    Returns:
    --------
    Dict[str, float]
        Random feature values
    """
    random_values = {}

    if X is not None:
        for feature in feature_names:
            if feature in X.columns:
                mean = X[feature].mean()
                std = X[feature].std()
                random_values[feature] = np.random.normal(mean, std)
            else:
                random_values[feature] = np.random.uniform(0, 100)
    else:
        for feature in feature_names:
            random_values[feature] = np.random.uniform(0, 100)

    return random_values
