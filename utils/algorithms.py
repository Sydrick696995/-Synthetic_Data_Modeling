"""
Machine learning algorithm definitions and information.
"""

from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.svm import LinearSVC, SVC
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, AdaBoostClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import RidgeClassifier
from typing import Dict, Any

ALGORITHMS = {
    'Gaussian Naive Bayes': {
        'model': GaussianNB,
        'description': 'A probabilistic classifier based on Bayes\' theorem with strong independence assumptions between features. Assumes features follow a Gaussian (normal) distribution.',
        'advantages': [
            'Fast training and prediction',
            'Works well with small datasets',
            'Handles continuous data naturally',
            'Probabilistic predictions'
        ],
        'use_cases': [
            'Text classification',
            'Medical diagnosis',
            'Spam filtering',
            'Real-time prediction'
        ],
        'formula': r'P(y|X) = \frac{P(X|y) \cdot P(y)}{P(X)}',
        'parameters': {
            'var_smoothing': {
                'default': 1e-9,
                'description': 'Portion of the largest variance of all features added to variances for stability',
                'range': '1e-12 to 1e-6'
            }
        },
        'hyperparams': {}
    },

    'Linear Support Vector Classification': {
        'model': LinearSVC,
        'description': 'Linear Support Vector Machine for classification. Uses a linear kernel and is more efficient for large datasets than kernel SVM.',
        'advantages': [
            'Effective in high-dimensional spaces',
            'Memory efficient',
            'Fast for large datasets',
            'Works well with clear margin of separation'
        ],
        'use_cases': [
            'Text categorization',
            'Image classification',
            'Bioinformatics',
            'Face detection'
        ],
        'formula': r'w^T x + b = 0',
        'parameters': {
            'C': {
                'default': 1.0,
                'description': 'Regularization parameter',
                'range': '0.001 to 1000'
            },
            'max_iter': {
                'default': 1000,
                'description': 'Maximum iterations',
                'range': '100 to 10000'
            }
        },
        'hyperparams': {'max_iter': 2000}
    },

    'Support Vector Classification': {
        'model': SVC,
        'description': 'Support Vector Machine with kernel trick. Can use various kernels (RBF, polynomial) for non-linear classification.',
        'advantages': [
            'Effective in high dimensions',
            'Versatile with different kernels',
            'Good for complex decision boundaries',
            'Robust to overfitting in high dimensions'
        ],
        'use_cases': [
            'Image recognition',
            'Handwriting recognition',
            'Protein classification',
            'Face detection'
        ],
        'formula': r'K(x_i, x_j) = \exp(-\gamma ||x_i - x_j||^2)',
        'parameters': {
            'C': {
                'default': 1.0,
                'description': 'Regularization parameter',
                'range': '0.1 to 100'
            },
            'kernel': {
                'default': 'rbf',
                'description': 'Kernel type',
                'range': 'linear, poly, rbf, sigmoid'
            },
            'gamma': {
                'default': 'scale',
                'description': 'Kernel coefficient',
                'range': '0.001 to 10'
            }
        },
        'hyperparams': {'probability': True}
    },

    'Multi-layer Perceptron': {
        'model': MLPClassifier,
        'description': 'Feed-forward artificial neural network with multiple hidden layers. Uses backpropagation for training.',
        'advantages': [
            'Can learn complex non-linear relationships',
            'Supports multiple hidden layers',
            'Good for large-scale problems',
            'Flexible architecture'
        ],
        'use_cases': [
            'Image recognition',
            'Speech recognition',
            'Time series prediction',
            'Natural language processing'
        ],
        'formula': r'y = f(W_2 \cdot f(W_1 \cdot x + b_1) + b_2)',
        'parameters': {
            'hidden_layer_sizes': {
                'default': (100,),
                'description': 'Number of neurons in hidden layers',
                'range': '(50,) to (200, 100, 50)'
            },
            'activation': {
                'default': 'relu',
                'description': 'Activation function',
                'range': 'identity, logistic, tanh, relu'
            },
            'max_iter': {
                'default': 200,
                'description': 'Maximum iterations',
                'range': '100 to 1000'
            }
        },
        'hyperparams': {'max_iter': 500}
    },

    'Random Forest Classifier': {
        'model': RandomForestClassifier,
        'description': 'Ensemble of decision trees using bagging. Each tree is trained on a random subset of data and features.',
        'advantages': [
            'Handles non-linear relationships',
            'Robust to outliers and noise',
            'Feature importance ranking',
            'Low overfitting risk with enough trees'
        ],
        'use_cases': [
            'Credit scoring',
            'Medical diagnosis',
            'Stock market analysis',
            'Customer segmentation'
        ],
        'formula': r'\hat{y} = mode\{h_1(x), h_2(x), ..., h_B(x)\}',
        'parameters': {
            'n_estimators': {
                'default': 100,
                'description': 'Number of trees',
                'range': '50 to 500'
            },
            'max_depth': {
                'default': None,
                'description': 'Maximum tree depth',
                'range': '5 to 50 or None'
            },
            'min_samples_split': {
                'default': 2,
                'description': 'Minimum samples to split',
                'range': '2 to 20'
            }
        },
        'hyperparams': {'n_estimators': 100}
    },

    'Extra Trees Classifier': {
        'model': ExtraTreesClassifier,
        'description': 'Extremely Randomized Trees. Similar to Random Forest but with more randomization in splitting.',
        'advantages': [
            'Faster than Random Forest',
            'Less overfitting due to randomization',
            'Good feature importance',
            'Handles high-dimensional data'
        ],
        'use_cases': [
            'Feature selection',
            'Ensemble methods',
            'Large datasets',
            'High-dimensional problems'
        ],
        'formula': r'\hat{y} = mode\{h_1(x), h_2(x), ..., h_B(x)\}',
        'parameters': {
            'n_estimators': {
                'default': 100,
                'description': 'Number of trees',
                'range': '50 to 500'
            },
            'max_features': {
                'default': 'sqrt',
                'description': 'Number of features for splitting',
                'range': 'sqrt, log2, or int'
            }
        },
        'hyperparams': {'n_estimators': 100}
    },

    'K-Nearest Neighbors': {
        'model': KNeighborsClassifier,
        'description': 'Instance-based learning that classifies based on the majority class of K nearest neighbors.',
        'advantages': [
            'Simple and intuitive',
            'No training phase',
            'Naturally handles multi-class',
            'Adapts to new data easily'
        ],
        'use_cases': [
            'Recommendation systems',
            'Pattern recognition',
            'Anomaly detection',
            'Gene expression analysis'
        ],
        'formula': r'\hat{y} = mode\{y_1, y_2, ..., y_k\}',
        'parameters': {
            'n_neighbors': {
                'default': 5,
                'description': 'Number of neighbors',
                'range': '3 to 20'
            },
            'weights': {
                'default': 'uniform',
                'description': 'Weight function',
                'range': 'uniform, distance'
            },
            'metric': {
                'default': 'minkowski',
                'description': 'Distance metric',
                'range': 'euclidean, manhattan, minkowski'
            }
        },
        'hyperparams': {}
    },

    'Ridge Classifier': {
        'model': RidgeClassifier,
        'description': 'Linear classifier with L2 regularization. Converts classification to regression problem.',
        'advantages': [
            'Fast training',
            'Handles multicollinearity',
            'Good for high-dimensional data',
            'Regularization prevents overfitting'
        ],
        'use_cases': [
            'Text classification',
            'Gene expression classification',
            'Large-scale problems',
            'Linear separable data'
        ],
        'formula': r'min ||Xw - y||^2 + \alpha ||w||^2',
        'parameters': {
            'alpha': {
                'default': 1.0,
                'description': 'Regularization strength',
                'range': '0.1 to 10'
            }
        },
        'hyperparams': {}
    },

    'Multinomial Naive Bayes': {
        'model': MultinomialNB,
        'description': 'Naive Bayes for multinomially distributed data. Commonly used for text classification with word counts.',
        'advantages': [
            'Very fast training',
            'Works well with sparse data',
            'Good for text classification',
            'Scalable to large datasets'
        ],
        'use_cases': [
            'Text classification',
            'Spam detection',
            'Sentiment analysis',
            'Document categorization'
        ],
        'formula': r'P(x_i | y) = \frac{N_{yi} + \alpha}{N_y + \alpha n}',
        'parameters': {
            'alpha': {
                'default': 1.0,
                'description': 'Additive smoothing parameter',
                'range': '0.01 to 10'
            }
        },
        'hyperparams': {}
    },

    'AdaBoost Classifier': {
        'model': AdaBoostClassifier,
        'description': 'Adaptive Boosting ensemble method. Combines weak learners by focusing on misclassified samples.',
        'advantages': [
            'High accuracy',
            'Less prone to overfitting',
            'Feature importance',
            'Works with weak classifiers'
        ],
        'use_cases': [
            'Face detection',
            'Medical diagnosis',
            'Fraud detection',
            'Customer churn prediction'
        ],
        'formula': r'H(x) = sign(\sum_{t=1}^T \alpha_t h_t(x))',
        'parameters': {
            'n_estimators': {
                'default': 50,
                'description': 'Number of weak learners',
                'range': '50 to 500'
            },
            'learning_rate': {
                'default': 1.0,
                'description': 'Weight of each classifier',
                'range': '0.01 to 2.0'
            }
        },
        'hyperparams': {'n_estimators': 100}
    }
}


def get_algorithm_info(algorithm_name: str) -> Dict[str, Any]:
    """Get information about a specific algorithm."""
    return ALGORITHMS.get(algorithm_name, {})


def get_all_algorithms() -> Dict[str, Dict[str, Any]]:
    """Get information about all algorithms."""
    return ALGORITHMS


def get_model_instance(algorithm_name: str, **kwargs) -> Any:
    """
    Get an instance of the specified algorithm.

    Args:
        algorithm_name: Name of the algorithm
        **kwargs: Additional parameters for the model

    Returns:
        Model instance
    """
    algo_info = ALGORITHMS.get(algorithm_name)
    if not algo_info:
        raise ValueError(f"Unknown algorithm: {algorithm_name}")

    model_class = algo_info['model']
    hyperparams = algo_info.get('hyperparams', {})
    hyperparams.update(kwargs)

    return model_class(**hyperparams)
