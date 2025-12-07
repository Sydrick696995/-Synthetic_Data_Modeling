"""
Exploratory Data Analysis module.
Provides functions for visualizing and analyzing datasets.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
try:
    import plotly.express as px
    import plotly.graph_objects as go
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False
    print("Warning: Plotly not installed. Some interactive visualizations will be disabled.")

from typing import List, Tuple, Optional
import streamlit as st


def perform_eda(df: pd.DataFrame) -> dict:
    """
    Perform comprehensive EDA on the dataset.

    Args:
        df: Input DataFrame

    Returns:
        Dictionary containing EDA results
    """
    results = {
        'shape': df.shape,
        'dtypes': df.dtypes,
        'missing': df.isnull().sum(),
        'describe': df.describe(),
        'correlations': df.select_dtypes(include=[np.number]).corr()
    }

    return results


def plot_distributions(df: pd.DataFrame, features: List[str] = None) -> plt.Figure:
    """
    Plot distributions of numerical features.

    Args:
        df: Input DataFrame
        features: List of features to plot (None = all numerical)

    Returns:
        Matplotlib figure
    """
    if features is None:
        features = df.select_dtypes(include=[np.number]).columns.tolist()

    n_features = len(features)
    n_cols = 3
    n_rows = (n_features + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
    axes = axes.flatten() if n_features > 1 else [axes]

    for idx, feature in enumerate(features):
        if feature in df.columns:
            axes[idx].hist(df[feature].dropna(), bins=30,
                           edgecolor='black', alpha=0.7)
            axes[idx].set_title(f'Distribution of {feature}')
            axes[idx].set_xlabel(feature)
            axes[idx].set_ylabel('Frequency')
            axes[idx].grid(alpha=0.3)

    # Hide empty subplots
    for idx in range(n_features, len(axes)):
        axes[idx].set_visible(False)

    plt.tight_layout()
    return fig


def plot_correlations(df: pd.DataFrame) -> plt.Figure:
    """
    Plot correlation heatmap.

    Args:
        df: Input DataFrame

    Returns:
        Matplotlib figure
    """
    numerical_df = df.select_dtypes(include=[np.number])

    fig, ax = plt.subplots(figsize=(10, 8))

    corr = numerical_df.corr()
    sns.heatmap(
        corr,
        annot=True,
        fmt='.2f',
        cmap='coolwarm',
        center=0,
        square=True,
        ax=ax,
        cbar_kws={'label': 'Correlation'}
    )

    ax.set_title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
    plt.tight_layout()

    return fig


def plot_class_distribution(df: pd.DataFrame, class_column: str = 'Class') -> go.Figure:
    """
    Plot class distribution using Plotly.

    Args:
        df: Input DataFrame
        class_column: Name of the class column

    Returns:
        Plotly figure
    """
    if not PLOTLY_AVAILABLE:
        return None

    if class_column not in df.columns:
        return None

    class_counts = df[class_column].value_counts()

    fig = go.Figure(data=[
        go.Bar(
            x=class_counts.index,
            y=class_counts.values,
            text=class_counts.values,
            textposition='auto',
            marker=dict(
                color=class_counts.values,
                colorscale='Viridis',
                showscale=True
            )
        )
    ])

    fig.update_layout(
        title='Class Distribution',
        xaxis_title='Class',
        yaxis_title='Count',
        showlegend=False,
        height=400
    )

    return fig


def plot_feature_by_class(
    df: pd.DataFrame,
    feature: str,
    class_column: str = 'Class'
) -> go.Figure:
    """
    Plot feature distribution by class using box plots.

    Args:
        df: Input DataFrame
        feature: Feature to plot
        class_column: Name of the class column

    Returns:
        Plotly figure
    """
    if not PLOTLY_AVAILABLE:
        return None

    if feature not in df.columns or class_column not in df.columns:
        return None

    fig = px.box(
        df,
        x=class_column,
        y=feature,
        color=class_column,
        title=f'{feature} Distribution by Class',
        labels={class_column: 'Class', feature: feature}
    )

    fig.update_layout(height=400, showlegend=True)

    return fig


def plot_pairplot(df: pd.DataFrame, class_column: str = 'Class') -> plt.Figure:
    """
    Create a pairplot for numerical features.

    Args:
        df: Input DataFrame
        class_column: Name of the class column

    Returns:
        Matplotlib figure
    """
    numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    # Limit to first 5 numerical columns for performance
    cols_to_plot = numerical_cols[:5]

    if class_column in df.columns:
        cols_to_plot.append(class_column)

    plot_df = df[cols_to_plot]

    if class_column in df.columns:
        g = sns.pairplot(plot_df, hue=class_column,
                         diag_kind='kde', corner=True)
    else:
        g = sns.pairplot(plot_df, diag_kind='kde', corner=True)

    return g.fig


def generate_summary_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate comprehensive summary statistics.

    Args:
        df: Input DataFrame

    Returns:
        DataFrame with summary statistics
    """
    numerical_df = df.select_dtypes(include=[np.number])

    summary = pd.DataFrame({
        'Mean': numerical_df.mean(),
        'Median': numerical_df.median(),
        'Std': numerical_df.std(),
        'Min': numerical_df.min(),
        'Max': numerical_df.max(),
        'Skewness': numerical_df.skew(),
        'Kurtosis': numerical_df.kurtosis()
    })

    return summary.round(3)
