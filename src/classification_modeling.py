"""
Classification Modeling Module
Handles training and evaluation of classification models.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, MaxAbsScaler, LabelEncoder
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.svm import SVC, LinearSVC
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, AdaBoostClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
from typing import Tuple, Dict, Any


ALGORITHM_INFO = {
    'Gaussian Naive Bayes': {
        'description': 'A probabilistic classifier based on Bayes theorem with Gaussian distribution assumptions.',
        'advantages': [
            'Fast training and prediction',
            'Works well with small datasets',
            'Handles multi-class classification naturally',
            'Not sensitive to irrelevant features'
        ],
        'use_cases': [
            'Text classification',
            'Spam filtering',
            'Medical diagnosis',
            'Real-time prediction'
        ],
        'formula': 'P(y|X) = P(X|y) * P(y) / P(X)',
        'params': {
            'var_smoothing': 'Portion of the largest variance added to variances for stability'
        }
    },
    'Linear Support Vector Classification': {
        'description': 'Linear SVM classifier optimized for large-scale datasets.',
        'advantages': [
            'Efficient for large datasets',
            'Memory efficient',
            'Fast training',
            'Good for high-dimensional data'
        ],
        'use_cases': [
            'Text classification',
            'Image classification',
            'Bioinformatics',
            'Sentiment analysis'
        ],
        'formula': 'min ||w||² subject to y_i(w·x_i + b) ≥ 1',
        'params': {
            'C': 'Regularization parameter',
            'max_iter': 'Maximum iterations'
        }
    },
    'Support Vector Classification': {
        'description': 'SVM with kernel trick for non-linear classification.',
        'advantages': [
            'Effective in high dimensions',
            'Works well with clear margin of separation',
            'Versatile with different kernel functions',
            'Memory efficient'
        ],
        'use_cases': [
            'Face detection',
            'Handwriting recognition',
            'Gene classification',
            'Protein classification'
        ],
        'formula': 'K(x, x\') = kernel function (RBF, poly, etc.)',
        'params': {
            'C': 'Regularization parameter',
            'kernel': 'Kernel type (rbf, linear, poly)',
            'gamma': 'Kernel coefficient'
        }
    },
    'Multi-layer Perceptron': {
        'description': 'Feed-forward artificial neural network with multiple hidden layers.',
        'advantages': [
            'Learns non-linear models',
            'Works with large feature sets',
            'Supports multi-output problems',
            'Partial fit for online learning'
        ],
        'use_cases': [
            'Image recognition',
            'Speech recognition',
            'Natural language processing',
            'Complex pattern recognition'
        ],
        'formula': 'y = σ(W_n...σ(W_2σ(W_1x + b_1) + b_2)... + b_n)',
        'params': {
            'hidden_layer_sizes': 'Number of neurons in each hidden layer',
            'activation': 'Activation function',
            'learning_rate_init': 'Initial learning rate',
            'max_iter': 'Maximum iterations'
        }
    },
    'Random Forest Classifier': {
        'description': 'Ensemble of decision trees using bagging and random feature selection.',
        'advantages': [
            'High accuracy',
            'Handles missing values',
            'No need for feature scaling',
            'Provides feature importance'
        ],
        'use_cases': [
            'Customer churn prediction',
            'Fraud detection',
            'Medical diagnosis',
            'Stock market prediction'
        ],
        'formula': 'Prediction = Mode(Tree_1, Tree_2, ..., Tree_n)',
        'params': {
            'n_estimators': 'Number of trees',
            'max_depth': 'Maximum depth of trees',
            'min_samples_split': 'Minimum samples to split node'
        }
    },
    'Extra Trees Classifier': {
        'description': 'Extremely randomized trees with random threshold selection.',
        'advantages': [
            'Faster than Random Forest',
            'Less overfitting',
            'Better variance reduction',
            'Good for high-dimensional data'
        ],
        'use_cases': [
            'Feature selection',
            'Anomaly detection',
            'Time series classification',
            'Large-scale classification'
        ],
        'formula': 'More random splits than Random Forest',
        'params': {
            'n_estimators': 'Number of trees',
            'max_features': 'Number of features for best split',
            'min_samples_leaf': 'Minimum samples in leaf'
        }
    },
    'K-Nearest Neighbors': {
        'description': 'Instance-based learning that classifies based on closest training examples.',
        'advantages': [
            'Simple and intuitive',
            'No training phase',
            'Naturally handles multi-class',
            'Effective for small datasets'
        ],
        'use_cases': [
            'Recommendation systems',
            'Pattern recognition',
            'Credit rating',
            'Image classification'
        ],
        'formula': 'y = mode(k nearest neighbors)',
        'params': {
            'n_neighbors': 'Number of neighbors to use',
            'weights': 'Weight function',
            'metric': 'Distance metric'
        }
    },
    'Ridge Classifier': {
        'description': 'Linear classifier using ridge regression for classification.',
        'advantages': [
            'Fast and efficient',
            'Built-in regularization',
            'Good for high-dimensional data',
            'Handles multicollinearity'
        ],
        'use_cases': [
            'Text classification',
            'Gene expression analysis',
            'Credit scoring',
            'Quality control'
        ],
        'formula': 'min ||Xw - y||² + α||w||²',
        'params': {
            'alpha': 'Regularization strength'
        }
    },
    'Multinomial Naive Bayes': {
        'description': 'Naive Bayes variant for multinomially distributed data.',
        'advantages': [
            'Fast and scalable',
            'Works well with sparse data',
            'Good for text classification',
            'Simple to implement'
        ],
        'use_cases': [
            'Document classification',
            'Spam detection',
            'Sentiment analysis',
            'Topic modeling'
        ],
        'formula': 'P(x_i|y) = (count(x_i, y) + α) / (count(y) + αn)',
        'params': {
            'alpha': 'Additive smoothing parameter'
        }
    },
    'AdaBoost Classifier': {
        'description': 'Boosting ensemble method that combines weak learners.',
        'advantages': [
            'High accuracy',
            'Less prone to overfitting',
            'Works with various base estimators',
            'No need for parameter tuning'
        ],
        'use_cases': [
            'Face detection',
            'Object recognition',
            'Customer behavior prediction',
            'Medical diagnosis'
        ],
        'formula': 'F(x) = sign(Σ α_t h_t(x))',
        'params': {
            'n_estimators': 'Maximum number of estimators',
            'learning_rate': 'Weight applied to each classifier'
        }
    }
}


class ClassificationModel:
    """Wrapper for classification models with preprocessing and evaluation."""

    def __init__(
        self,
        algorithm: str = 'Random Forest Classifier',
        test_size: float = 0.2,
        random_state: int = 42,
        scaler_type: str = 'Standard Scaler',
        stratified: bool = True,
        cv_folds: int = None,
        **model_params
    ):
        """Initialize classification model with configuration."""
        self.algorithm = algorithm
        self.test_size = test_size
        self.random_state = random_state
        self.scaler_type = scaler_type
        self.stratified = stratified
        self.cv_folds = cv_folds
        self.model_params = model_params

        self.model = self._create_model()
        self.scaler = self._create_scaler()
        self.label_encoder = LabelEncoder()

        self.is_fitted = False
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.cv_scores = None

    def _create_model(self):
        """Create model instance based on algorithm selection."""
        params = self.model_params

        models = {
            'Gaussian Naive Bayes': GaussianNB(**params),
            'Linear Support Vector Classification': LinearSVC(random_state=self.random_state, **params),
            'Support Vector Classification': SVC(random_state=self.random_state, **params),
            'Multi-layer Perceptron': MLPClassifier(random_state=self.random_state, **params),
            'Random Forest Classifier': RandomForestClassifier(random_state=self.random_state, **params),
            'Extra Trees Classifier': ExtraTreesClassifier(random_state=self.random_state, **params),
            'K-Nearest Neighbors': KNeighborsClassifier(**params),
            'Ridge Classifier': RidgeClassifier(random_state=self.random_state, **params),
            'Multinomial Naive Bayes': MultinomialNB(**params),
            'AdaBoost Classifier': AdaBoostClassifier(random_state=self.random_state, **params)
        }

        return models.get(self.algorithm, RandomForestClassifier(random_state=self.random_state))

    def _create_scaler(self):
        """Create scaler instance based on selection."""
        scalers = {
            'Standard Scaler': StandardScaler(),
            'Min-Max Scaler': MinMaxScaler(),
            'Robust Scaler': RobustScaler(),
            'Max-Abs Scaler': MaxAbsScaler()
        }
        return scalers.get(self.scaler_type, StandardScaler())

    def fit(self, X: pd.DataFrame, y: pd.Series):
        """Train the model with preprocessing."""
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)

        # Split data
        if self.stratified:
            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
                X, y_encoded, test_size=self.test_size, random_state=self.random_state, stratify=y_encoded
            )
        else:
            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
                X, y_encoded, test_size=self.test_size, random_state=self.random_state
            )

        # Scale features
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)

        # Train model
        self.model.fit(self.X_train_scaled, self.y_train)

        # Cross-validation if enabled
        if self.cv_folds and self.cv_folds > 1:
            cv = StratifiedKFold(n_splits=self.cv_folds,
                                 shuffle=True, random_state=self.random_state)
            self.cv_scores = cross_val_score(
                self.model, self.X_train_scaled, self.y_train, cv=cv)

        self.is_fitted = True

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted first")

        X_scaled = self.scaler.transform(X)
        predictions = self.model.predict(X_scaled)
        return self.label_encoder.inverse_transform(predictions)

    def evaluate(self) -> Dict[str, Any]:
        """Evaluate model performance."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted first")

        y_train_pred = self.model.predict(self.X_train_scaled)
        y_test_pred = self.model.predict(self.X_test_scaled)

        # Decode labels for display
        y_train_labels = self.label_encoder.inverse_transform(self.y_train)
        y_test_labels = self.label_encoder.inverse_transform(self.y_test)
        y_train_pred_labels = self.label_encoder.inverse_transform(
            y_train_pred)
        y_test_pred_labels = self.label_encoder.inverse_transform(y_test_pred)

        metrics = {
            'train_accuracy': accuracy_score(self.y_train, y_train_pred),
            'test_accuracy': accuracy_score(self.y_test, y_test_pred),
            'confusion_matrix': confusion_matrix(y_test_labels, y_test_pred_labels),
            'classification_report': classification_report(y_test_labels, y_test_pred_labels),
            'cv_scores': self.cv_scores
        }

        # Add precision, recall, f1
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test_labels, y_test_pred_labels, average='weighted'
        )
        metrics['precision'] = precision
        metrics['recall'] = recall
        metrics['f1_score'] = f1

        return metrics
