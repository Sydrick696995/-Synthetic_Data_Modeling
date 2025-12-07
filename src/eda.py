"""
Exploratory Data Analysis Module
Functions for analyzing and visualizing synthetic data.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple


def plot_distributions(X: pd.DataFrame, y: pd.Series) -> plt.Figure:
    """
    Plot distributions of features and target variable.

    Parameters:
    -----------
    X : pd.DataFrame
        Feature matrix
    y : pd.Series
        Target variable

    Returns:
    --------
    plt.Figure
        Matplotlib figure object
    """
    n_features = len(X.columns)
    n_cols = 3
    n_rows = (n_features + 1 + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, n_rows * 4))
    axes = axes.flatten()

    # Plot feature distributions
    for i, col in enumerate(X.columns):
        axes[i].hist(X[col], bins=30, edgecolor='black', alpha=0.7)
        axes[i].set_title(f'Distribution of {col}')
        axes[i].set_xlabel(col)
        axes[i].set_ylabel('Frequency')

    # Plot target distribution
    axes[n_features].hist(y, bins=30, edgecolor='black',
                          alpha=0.7, color='orange')
    axes[n_features].set_title('Distribution of Target')
    axes[n_features].set_xlabel('Target')
    axes[n_features].set_ylabel('Frequency')

    # Hide unused subplots
    for i in range(n_features + 1, len(axes)):
        axes[i].axis('off')

    plt.tight_layout()
    return fig


def plot_correlation_heatmap(X: pd.DataFrame) -> plt.Figure:
    """
    Plot correlation heatmap of features.

    Parameters:
    -----------
    X : pd.DataFrame
        Feature matrix

    Returns:
    --------
    plt.Figure
        Matplotlib figure object
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    corr_matrix = X.corr()
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt='.2f',
        cmap='coolwarm',
        center=0,
        square=True,
        ax=ax
    )

    ax.set_title('Feature Correlation Heatmap', fontsize=16, pad=20)
    plt.tight_layout()
    return fig


def plot_feature_target_relationships(X: pd.DataFrame, y: pd.Series) -> plt.Figure:
    """
    Plot scatter plots of features vs target.

    Parameters:
    -----------
    X : pd.DataFrame
        Feature matrix
    y : pd.Series
        Target variable

    Returns:
    --------
    plt.Figure
        Matplotlib figure object
    """
    n_features = len(X.columns)
    n_cols = 3
    n_rows = (n_features + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, n_rows * 4))
    axes = axes.flatten()

    for i, col in enumerate(X.columns):
        axes[i].scatter(X[col], y, alpha=0.5)
        axes[i].set_xlabel(col)
        axes[i].set_ylabel('Target')
        axes[i].set_title(f'{col} vs Target')

        # Add correlation coefficient
        corr = np.corrcoef(X[col], y)[0, 1]
        axes[i].text(0.05, 0.95, f'r = {corr:.3f}',
                     transform=axes[i].transAxes,
                     verticalalignment='top',
                     bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    # Hide unused subplots
    for i in range(n_features, len(axes)):
        axes[i].axis('off')

    plt.tight_layout()
    return fig


def generate_summary_statistics(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """
    Generate summary statistics for the dataset.

    Parameters:
    -----------
    X : pd.DataFrame
        Feature matrix
    y : pd.Series
        Target variable

    Returns:
    --------
    pd.DataFrame
        Summary statistics
    """
    # Combine features and target
    data = X.copy()
    data['Target'] = y

    summary = data.describe().T
    summary['skewness'] = data.skew()
    summary['kurtosis'] = data.kurtosis()

    return summary
