"""
Model training and evaluation module.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score, cross_validate
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
from typing import Dict, Tuple, Any, List
import matplotlib.pyplot as plt
import seaborn as sns
from .algorithms import get_model_instance


def train_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    algorithms: List[str],
    class_weight: Dict = None,
    n_estimators: int = 100,
    max_iter: int = 1000
) -> Dict[str, Any]:
    """
    Train multiple classification models.

    Args:
        X_train: Training features
        y_train: Training labels
        algorithms: List of algorithm names to train
        class_weight: Class weights for imbalanced data
        n_estimators: Number of estimators for ensemble methods
        max_iter: Maximum iterations for iterative methods

    Returns:
        Dictionary of trained models
    """
    models = {}

    for algo_name in algorithms:
        try:
            # Get model instance with appropriate parameters
            if 'Random Forest' in algo_name or 'Extra Trees' in algo_name or 'AdaBoost' in algo_name:
                model = get_model_instance(
                    algo_name, n_estimators=n_estimators)
            elif 'Linear SVC' in algo_name or 'MLP' in algo_name:
                model = get_model_instance(algo_name, max_iter=max_iter)
            else:
                model = get_model_instance(algo_name)

            # Set class weights if supported and provided
            if class_weight and hasattr(model, 'class_weight'):
                model.class_weight = class_weight

            # Train model
            model.fit(X_train, y_train)
            models[algo_name] = model

        except Exception as e:
            print(f"Error training {algo_name}: {str(e)}")

    return models


def evaluate_model(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_name: str = "Model"
) -> Dict[str, Any]:
    """
    Evaluate a trained model.

    Args:
        model: Trained model
        X_test: Test features
        y_test: Test labels
        model_name: Name of the model

    Returns:
        Dictionary containing evaluation metrics
    """
    # Make predictions
    y_pred = model.predict(X_test)

    # Get probability predictions if available
    y_pred_proba = None
    if hasattr(model, 'predict_proba'):
        y_pred_proba = model.predict_proba(X_test)

    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)

    # Handle multi-class metrics
    n_classes = len(np.unique(y_test))
    average = 'binary' if n_classes == 2 else 'weighted'

    precision = precision_score(
        y_test, y_pred, average=average, zero_division=0)
    recall = recall_score(y_test, y_pred, average=average, zero_division=0)
    f1 = f1_score(y_test, y_pred, average=average, zero_division=0)

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    # Classification report
    report = classification_report(
        y_test, y_pred, output_dict=True, zero_division=0)

    # ROC AUC for binary classification
    roc_auc = None
    if n_classes == 2 and y_pred_proba is not None:
        try:
            roc_auc = roc_auc_score(y_test, y_pred_proba[:, 1])
        except:
            pass

    return {
        'model_name': model_name,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'confusion_matrix': cm,
        'classification_report': report,
        'roc_auc': roc_auc,
        'predictions': y_pred,
        'probabilities': y_pred_proba
    }


def cross_validate_model(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    cv: int = 5
) -> Dict[str, Any]:
    """
    Perform cross-validation on a model.

    Args:
        model: Model to validate
        X: Features
        y: Labels
        cv: Number of folds

    Returns:
        Dictionary containing CV results
    """
    scoring = ['accuracy', 'precision_weighted',
               'recall_weighted', 'f1_weighted']

    cv_results = cross_validate(
        model, X, y,
        cv=cv,
        scoring=scoring,
        return_train_score=True
    )

    results = {
        'test_accuracy': {
            'mean': cv_results['test_accuracy'].mean(),
            'std': cv_results['test_accuracy'].std()
        },
        'test_precision': {
            'mean': cv_results['test_precision_weighted'].mean(),
            'std': cv_results['test_precision_weighted'].std()
        },
        'test_recall': {
            'mean': cv_results['test_recall_weighted'].mean(),
            'std': cv_results['test_recall_weighted'].std()
        },
        'test_f1': {
            'mean': cv_results['test_f1_weighted'].mean(),
            'std': cv_results['test_f1_weighted'].std()
        }
    }

    return results


def plot_confusion_matrix(cm: np.ndarray, class_names: List[str] = None) -> plt.Figure:
    """
    Plot confusion matrix.

    Args:
        cm: Confusion matrix
        class_names: List of class names

    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    if class_names is None:
        class_names = [f'Class {i}' for i in range(len(cm))]

    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax
    )

    ax.set_ylabel('True Label')
    ax.set_xlabel('Predicted Label')
    ax.set_title('Confusion Matrix')

    plt.tight_layout()
    return fig


def plot_roc_curve(y_test: np.ndarray, y_pred_proba: np.ndarray) -> plt.Figure:
    """
    Plot ROC curve for binary classification.

    Args:
        y_test: True labels
        y_pred_proba: Predicted probabilities

    Returns:
        Matplotlib figure
    """
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba[:, 1])
    roc_auc = roc_auc_score(y_test, y_pred_proba[:, 1])

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.plot(fpr, tpr, color='darkorange', lw=2,
            label=f'ROC curve (AUC = {roc_auc:.2f})')
    ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('Receiver Operating Characteristic (ROC) Curve')
    ax.legend(loc='lower right')
    ax.grid(alpha=0.3)

    plt.tight_layout()
    return fig


def compare_models(results: Dict[str, Dict]) -> pd.DataFrame:
    """
    Compare multiple model results.

    Args:
        results: Dictionary of model evaluation results

    Returns:
        DataFrame comparing models
    """
    comparison = []

    for model_name, result in results.items():
        comparison.append({
            'Model': model_name,
            'Accuracy': result['accuracy'],
            'Precision': result['precision'],
            'Recall': result['recall'],
            'F1-Score': result['f1_score'],
            'ROC-AUC': result.get('roc_auc', 'N/A')
        })

    df = pd.DataFrame(comparison)
    df = df.sort_values('Accuracy', ascending=False)

    return df
