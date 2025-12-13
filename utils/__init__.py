"""
Utility modules for synthetic data analysis.
"""

from .data_generator import generate_synthetic_data, generate_medical_data
from .eda import perform_eda, plot_distributions, plot_correlations, plot_2d_features, plot_3d_features
from .modeling import train_models, evaluate_model
from .algorithms import get_algorithm_info, get_all_algorithms
from .preprocessing import preprocess_data, handle_imbalance

__all__ = [
    'generate_synthetic_data',
    'generate_medical_data',
    'perform_eda',
    'plot_distributions',
    'plot_correlations',
    'plot_2d_features',
    'plot_3d_features',
    'train_models',
    'evaluate_model',
    'get_algorithm_info',
    'get_all_algorithms',
    'preprocess_data',
    'handle_imbalance'
]
