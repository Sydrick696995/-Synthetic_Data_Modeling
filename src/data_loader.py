"""
Data Loader Module
Handles loading and validation of custom CSV datasets.
"""

import pandas as pd
import numpy as np
from typing import Tuple, Optional
import streamlit as st


def validate_csv(df: pd.DataFrame) -> Tuple[bool, str]:
    """
    Validate uploaded CSV file for modeling.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Uploaded dataframe
        
    Returns:
    --------
    Tuple[bool, str]
        (is_valid, error_message)
    """
    if df.empty:
        return False, "CSV file is empty"
    
    if len(df.columns) < 2:
        return False, "CSV must have at least 2 columns (features + target)"
    
    if df.isnull().all().any():
        return False, "Some columns contain only null values"
    
    # Check if columns contain numeric data
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) < 2:
        return False, "CSV must have at least 2 numeric columns"
    
    if len(df) < 10:
        return False, "Dataset must have at least 10 rows"
    
    return True, "Valid CSV file"


def load_csv(uploaded_file) -> Optional[pd.DataFrame]:
    """
    Load CSV file from uploaded file object.
    
    Parameters:
    -----------
    uploaded_file : UploadedFile
        Streamlit uploaded file object
        
    Returns:
    --------
    pd.DataFrame or None
        Loaded dataframe or None if error
    """
    try:
        df = pd.read_csv(uploaded_file)
        return df
    except Exception as e:
        st.error(f"Error reading CSV file: {str(e)}")
        return None


def prepare_data_from_csv(
    df: pd.DataFrame,
    target_column: str
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Prepare features and target from uploaded CSV.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Original dataframe
    target_column : str
        Name of target column
        
    Returns:
    --------
    Tuple[pd.DataFrame, pd.Series]
        (X, y) features and target
    """
    # Separate features and target
    y = df[target_column].copy()
    X = df.drop(columns=[target_column]).copy()
    
    # Keep only numeric columns
    X = X.select_dtypes(include=[np.number])
    
    # Handle missing values
    X = X.fillna(X.mean())
    y = y.fillna(y.mean())
    
    # Rename target series
    y.name = 'Target'
    
    return X, y


def get_numeric_columns(df: pd.DataFrame) -> list:
    """
    Get list of numeric column names from dataframe.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
        
    Returns:
    --------
    list
        List of numeric column names
    """
    return df.select_dtypes(include=[np.number]).columns.tolist()


def get_csv_info(df: pd.DataFrame) -> dict:
    """
    Get information about the uploaded CSV.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
        
    Returns:
    --------
    dict
        Dictionary with CSV information
    """
    info = {
        'rows': len(df),
        'columns': len(df.columns),
        'numeric_columns': len(df.select_dtypes(include=[np.number]).columns),
        'missing_values': df.isnull().sum().sum(),
        'memory_usage': df.memory_usage(deep=True).sum() / 1024**2  # MB
    }
    
    return info
