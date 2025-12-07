"""
Algorithm Demo Module
Handles interactive demonstrations of classification algorithms.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from src.classification_modeling import ClassificationModel
from typing import Tuple, Dict


def visualize_decision_boundary(
    model,
    X: pd.DataFrame,
    y: pd.Series,
    title: str = "Decision Boundary"
) -> plt.Figure:
    """
    Visualize decision boundary for 2D data.

    Parameters:
    -----------
    model : ClassificationModel
        Trained classification model
    X : pd.DataFrame
        Features (must be 2D)
    y : pd.Series
        Labels
    title : str
        Plot title

    Returns:
    --------
    plt.Figure
        Matplotlib figure
    """
    if len(X.columns) != 2:
        # For high-dimensional data, show feature importance instead
        return None

    fig, ax = plt.subplots(figsize=(10, 8))

    # Create mesh
    h = 0.02  # step size in the mesh
    x_min, x_max = X.iloc[:, 0].min() - 1, X.iloc[:, 0].max() + 1
    y_min, y_max = X.iloc[:, 1].min() - 1, X.iloc[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))

    # Predict on mesh
    mesh_data = pd.DataFrame(np.c_[xx.ravel(), yy.ravel()], columns=X.columns)
    Z = model.predict(mesh_data)

    # Convert labels to numeric for plotting
    unique_labels = sorted(y.unique())
    label_to_num = {label: i for i, label in enumerate(unique_labels)}
    Z_numeric = np.array([label_to_num[label] for label in Z])
    Z_numeric = Z_numeric.reshape(xx.shape)

    # Plot decision boundary
    ax.contourf(xx, yy, Z_numeric, alpha=0.3, cmap='viridis')

    # Plot training points
    for i, label in enumerate(unique_labels):
        mask = y == label
        ax.scatter(X[mask].iloc[:, 0], X[mask].iloc[:, 1],
                   label=label, edgecolors='k', s=50)

    ax.set_xlabel(X.columns[0], fontsize=12)
    ax.set_ylabel(X.columns[1], fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)

    return fig


def run_demo(
    algorithm: str,
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.3,
    random_state: int = 42,
    **model_params
) -> Dict:
    """
    Run a complete algorithm demonstration.

    Parameters:
    -----------
    algorithm : str
        Algorithm name
    X : pd.DataFrame
        Features
    y : pd.Series
        Labels
    test_size : float
        Test set proportion
    random_state : int
        Random seed
    **model_params
        Additional model parameters

    Returns:
    --------
    Dict
        Results including model, metrics, and visualizations
    """
    # Train model
    model = ClassificationModel(
        algorithm=algorithm,
        test_size=test_size,
        random_state=random_state,
        **model_params
    )
    model.fit(X, y)

    # Get metrics
    metrics = model.evaluate()

    # Create visualization if 2D
    fig = None
    if len(X.columns) == 2:
        fig = visualize_decision_boundary(
            model, X, y,
            title=f"{algorithm} Decision Boundary"
        )

    return {
        'model': model,
        'metrics': metrics,
        'figure': fig
    }


def compare_on_dataset(
    algorithms: list,
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.3,
    random_state: int = 42
) -> pd.DataFrame:
    """
    Compare multiple algorithms on the same dataset.

    Parameters:
    -----------
    algorithms : list
        List of algorithm names
    X : pd.DataFrame
        Features
    y : pd.Series
        Labels
    test_size : float
        Test set proportion
    random_state : int
        Random seed

    Returns:
    --------
    pd.DataFrame
        Comparison results
    """
    results = []

    for algo in algorithms:
        try:
            model = ClassificationModel(
                algorithm=algo,
                test_size=test_size,
                random_state=random_state
            )
            model.fit(X, y)
            metrics = model.evaluate()

            results.append({
                'Algorithm': algo,
                'Train Accuracy': metrics['train_accuracy'],
                'Test Accuracy': metrics['test_accuracy'],
                'Precision': metrics['precision'],
                'Recall': metrics['recall'],
                'F1-Score': metrics['f1_score']
            })
        except Exception as e:
            results.append({
                'Algorithm': algo,
                'Train Accuracy': None,
                'Test Accuracy': None,
                'Precision': None,
                'Recall': None,
                'F1-Score': None,
                'Error': str(e)
            })

    return pd.DataFrame(results)
