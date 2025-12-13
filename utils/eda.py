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
    go = None  # Define go as None when plotly is not available
    px = None  # Define px as None when plotly is not available
    print("Warning: Plotly not installed. Some interactive visualizations will be disabled.")

from typing import List, Tuple, Optional, TYPE_CHECKING
import streamlit as st

if TYPE_CHECKING:
    from plotly.graph_objects import Figure as PlotlyFigure
else:
    PlotlyFigure = 'PlotlyFigure'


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


def plot_class_distribution(df: pd.DataFrame, class_column: str = 'Class') -> Optional[PlotlyFigure]:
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
) -> Optional[PlotlyFigure]:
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


def plot_2d_features(
    df: pd.DataFrame,
    x_feature: str,
    y_feature: str,
    class_column: str = 'Class'
) -> Optional[PlotlyFigure]:
    """
    Create a 2D scatter plot of two features colored by class.

    Args:
        df: Input DataFrame
        x_feature: Feature for x-axis
        y_feature: Feature for y-axis
        class_column: Name of the class column

    Returns:
        Plotly figure
    """
    if not PLOTLY_AVAILABLE:
        return None

    if x_feature not in df.columns or y_feature not in df.columns:
        return None

    if class_column not in df.columns:
        return None

    fig = px.scatter(
        df,
        x=x_feature,
        y=y_feature,
        color=class_column,
        title=f'2D Visualization of {x_feature} vs {y_feature}',
        labels={x_feature: x_feature, y_feature: y_feature, class_column: 'Class'},
        color_discrete_sequence=px.colors.qualitative.Set1
    )

    fig.update_traces(marker=dict(size=8, opacity=0.7, line=dict(width=0.5, color='white')))
    
    fig.update_layout(
        height=500,
        hovermode='closest',
        legend=dict(
            title=dict(text='Class'),
            orientation="v",
            yanchor="top",
            y=1,
            xanchor="left",
            x=1.02
        )
    )

    return fig


def plot_3d_features(
    df: pd.DataFrame,
    x_feature: str,
    y_feature: str,
    z_feature: str,
    class_column: str = 'Class'
) -> Optional[PlotlyFigure]:
    """
    Create an interactive 3D scatter plot of three features colored by class.

    Args:
        df: Input DataFrame
        x_feature: Feature for x-axis
        y_feature: Feature for y-axis
        z_feature: Feature for z-axis
        class_column: Name of the class column

    Returns:
        Plotly figure with 3D visualization
    """
    if not PLOTLY_AVAILABLE:
        return None

    if x_feature not in df.columns or y_feature not in df.columns or z_feature not in df.columns:
        return None

    if class_column not in df.columns:
        return None

    # Get unique classes and assign colors
    unique_classes = sorted(df[class_column].unique())
    colors = px.colors.qualitative.Set1[:len(unique_classes)]
    
    fig = go.Figure()

    # Add a trace for each class
    for idx, class_name in enumerate(unique_classes):
        class_data = df[df[class_column] == class_name]
        
        fig.add_trace(go.Scatter3d(
            x=class_data[x_feature],
            y=class_data[y_feature],
            z=class_data[z_feature],
            mode='markers',
            name=str(class_name),
            marker=dict(
                size=6,
                color=colors[idx % len(colors)],
                opacity=0.7,
                line=dict(width=0.5, color='white')
            ),
            hovertemplate=f'<b>{class_name}</b><br>' +
                         f'{x_feature}: %{{x:.2f}}<br>' +
                         f'{y_feature}: %{{y:.2f}}<br>' +
                         f'{z_feature}: %{{z:.2f}}<br>' +
                         '<extra></extra>'
        ))

    fig.update_layout(
        title=f'3D Visualization of {x_feature} vs {y_feature} vs {z_feature}',
        scene=dict(
            xaxis=dict(title=x_feature, backgroundcolor="rgb(230, 230,230)", gridcolor="white"),
            yaxis=dict(title=y_feature, backgroundcolor="rgb(230, 230,230)", gridcolor="white"),
            zaxis=dict(title=z_feature, backgroundcolor="rgb(230, 230,230)", gridcolor="white"),
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=1.3)
            )
        ),
        height=600,
        showlegend=True,
        legend=dict(
            title=dict(text='Class'),
            orientation="v",
            yanchor="top",
            y=1,
            xanchor="left",
            x=1.02,
            bgcolor="rgba(255, 255, 255, 0.8)",
            bordercolor="rgba(0, 0, 0, 0.2)",
            borderwidth=1
        ),
        hovermode='closest'
    )

    return fig
