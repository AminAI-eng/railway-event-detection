"""
Configuration settings for the Railway Event Detection framework.

This module contains all configurable parameters including:
- Feature definitions
- Algorithm configurations with hyperparameter grids
- Feature selection settings
- Preprocessing parameters
- Evaluation settings
"""

from dataclasses import dataclass, field
from typing import Dict, List, Any


@dataclass
class FeatureConfig:
    """Configuration for feature extraction."""
    
    # Statistical features
    statistical_features: List[str] = field(default_factory=lambda: [
        'mean', 'std', 'max', 'min', 'range', 'variance', 'skewness', 'kurtosis'
    ])
    
    # Amplitude features
    amplitude_features: List[str] = field(default_factory=lambda: [
        'rms', 'crest_factor'
    ])
    
    # Spectral features
    spectral_features: List[str] = field(default_factory=lambda: [
        'dominant_freq', 'spectral_energy', 'spectral_centroid', 
        'spectral_bandwidth', 'spectral_flatness'
    ])
    
    # Event detection features
    event_features: List[str] = field(default_factory=lambda: [
        'zero_crossings'
    ])
    
    # Target column name
    target_column: str = 'event'
    
    @property
    def all_features(self) -> List[str]:
        """Get all feature names."""
        return (
            self.statistical_features + 
            self.amplitude_features + 
            self.spectral_features + 
            self.event_features
        )


@dataclass
class PreprocessingConfig:
    """Configuration for data preprocessing."""
    
    # Sampling parameters
    original_sampling_rate: int = 51200  # Hz
    target_sampling_rate: int = 25600  # Hz (after downsampling)
    
    # Filter parameters
    filter_type: str = 'butterworth'
    filter_order: int = 2
    low_freq: float = 1.0  # Hz
    high_freq: float = 8000.0  # Hz
    
    # Windowing parameters
    tukey_window_duration: float = 2.0  # seconds
    segment_duration: float = 1.0  # seconds
    
    # Scaling
    use_standard_scaler: bool = True
    
    # Missing value handling
    fill_missing_strategy: str = 'median'  # 'median', 'mean', 'zero'


@dataclass
class FeatureSelectionConfig:
    """Configuration for feature selection methods."""
    
    # Variance Threshold
    variance_threshold: float = 0.01
    
    # SelectKBest
    select_k_best_k: int = 10
    
    # RFE
    rfe_n_features: int = 8
    rfe_step: int = 1
    
    # L1 Selection
    l1_regularization_c: float = 1.0
    
    # Tree-based selection
    tree_n_estimators: int = 100
    tree_threshold: str = 'mean'  # 'mean', 'median', or float
    
    # Methods to use
    methods: List[str] = field(default_factory=lambda: [
        'VarianceThreshold',
        'SelectKBest', 
        'RFE',
        'L1_Selection',
        'Tree_Selection'
    ])


@dataclass
class ModelConfig:
    """Configuration for machine learning models."""
    
    # Random state for reproducibility
    random_state: int = 42
    
    # Cross-validation settings
    cv_folds: int = 5
    cv_shuffle: bool = True
    
    # GridSearchCV settings
    n_jobs: int = -1  # Use all CPU cores
    verbose: int = 0
    
    # Scoring metric
    scoring: str = 'accuracy'
    
    @staticmethod
    def get_algorithm_configs() -> Dict[str, Dict[str, Any]]:
        """
        Get algorithm configurations with hyperparameter grids.
        
        Returns:
            Dictionary mapping algorithm names to their configurations.
        """
        from sklearn.ensemble import (
            RandomForestClassifier, ExtraTreesClassifier,
            GradientBoostingClassifier, AdaBoostClassifier
        )
        from sklearn.svm import SVC
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.tree import DecisionTreeClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.neural_network import MLPClassifier
        from sklearn.naive_bayes import GaussianNB
        from sklearn.discriminant_analysis import (
            LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
        )
        from xgboost import XGBClassifier
        
        return {
            'RandomForest': {
                'model': RandomForestClassifier(random_state=42),
                'params': {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [None, 10, 20],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4]
                }
            },
            'ExtraTrees': {
                'model': ExtraTreesClassifier(random_state=42),
                'params': {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [None, 10, 20],
                    'min_samples_split': [2, 5],
                    'min_samples_leaf': [1, 2]
                }
            },
            'XGBoost': {
                'model': XGBClassifier(random_state=42, eval_metric='logloss'),
                'params': {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [3, 6, 9],
                    'learning_rate': [0.01, 0.1, 0.2],
                    'subsample': [0.8, 0.9, 1.0]
                }
            },
            'GradientBoosting': {
                'model': GradientBoostingClassifier(random_state=42),
                'params': {
                    'n_estimators': [50, 100, 200],
                    'learning_rate': [0.01, 0.1, 0.2],
                    'max_depth': [3, 5, 7],
                    'subsample': [0.8, 0.9, 1.0]
                }
            },
            'DecisionTree': {
                'model': DecisionTreeClassifier(random_state=42),
                'params': {
                    'max_depth': [None, 5, 10, 15, 20],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4],
                    'criterion': ['gini', 'entropy']
                }
            },
            'AdaBoost': {
                'model': AdaBoostClassifier(random_state=42, algorithm='SAMME'),
                'params': {
                    'n_estimators': [50, 100, 200],
                    'learning_rate': [0.01, 0.1, 0.5, 1.0]
                }
            },
            'SVC': {
                'model': SVC(probability=True, random_state=42),
                'params': {
                    'C': [0.1, 1, 10, 100],
                    'kernel': ['rbf', 'linear', 'poly'],
                    'gamma': ['scale', 'auto', 0.001, 0.01]
                }
            },
            'KNN': {
                'model': KNeighborsClassifier(),
                'params': {
                    'n_neighbors': [3, 5, 7, 9, 11],
                    'weights': ['uniform', 'distance'],
                    'metric': ['euclidean', 'manhattan', 'minkowski']
                }
            },
            'LogisticRegression': {
                'model': LogisticRegression(random_state=42, max_iter=1000),
                'params': {
                    'C': [0.01, 0.1, 1, 10, 100],
                    'penalty': ['l1', 'l2'],
                    'solver': ['liblinear', 'saga']
                }
            },
            'MLPClassifier': {
                'model': MLPClassifier(random_state=42, max_iter=1000),
                'params': {
                    'hidden_layer_sizes': [(50,), (100,), (50, 50), (100, 50)],
                    'activation': ['relu', 'tanh', 'logistic'],
                    'alpha': [0.0001, 0.001, 0.01],
                    'learning_rate': ['constant', 'adaptive']
                }
            },
            'NaiveBayes': {
                'model': GaussianNB(),
                'params': {
                    'var_smoothing': [1e-9, 1e-8, 1e-7, 1e-6]
                }
            },
            'LDA': {
                'model': LinearDiscriminantAnalysis(),
                # 'svd' does not support shrinkage, so the grid is split into
                # two blocks rather than a single cross-product.
                'params': [
                    {'solver': ['svd']},
                    {
                        'solver': ['lsqr', 'eigen'],
                        'shrinkage': [None, 'auto', 0.1, 0.5, 0.9]
                    }
                ]
            },
            'QDA': {
                'model': QuadraticDiscriminantAnalysis(),
                'params': {
                    'reg_param': [0.0, 0.01, 0.1, 0.5]
                }
            }
        }
    
    @staticmethod
    def get_quick_configs() -> Dict[str, Dict[str, Any]]:
        """
        Get reduced algorithm configurations for faster testing.
        
        Returns:
            Dictionary with simplified hyperparameter grids.
        """
        from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
        from sklearn.svm import SVC
        from sklearn.linear_model import LogisticRegression
        from sklearn.neural_network import MLPClassifier
        from xgboost import XGBClassifier
        
        return {
            'RandomForest': {
                'model': RandomForestClassifier(random_state=42),
                'params': {
                    'n_estimators': [100, 200],
                    'max_depth': [10, 20, None]
                }
            },
            'XGBoost': {
                'model': XGBClassifier(random_state=42, eval_metric='logloss'),
                'params': {
                    'n_estimators': [100, 200],
                    'max_depth': [6, 9],
                    'learning_rate': [0.1, 0.2]
                }
            },
            'SVC': {
                'model': SVC(probability=True, random_state=42),
                'params': {
                    'C': [1, 10, 100],
                    'kernel': ['rbf', 'linear'],
                    'gamma': ['scale', 'auto']
                }
            },
            'LogisticRegression': {
                'model': LogisticRegression(random_state=42, max_iter=1000),
                'params': {
                    'C': [0.1, 1, 10],
                    'penalty': ['l1', 'l2'],
                    'solver': ['liblinear']
                }
            },
            'MLPClassifier': {
                'model': MLPClassifier(random_state=42, max_iter=1000),
                'params': {
                    'hidden_layer_sizes': [(50,), (100,), (50, 50)],
                    'activation': ['relu', 'tanh'],
                    'alpha': [0.001, 0.01]
                }
            }
        }


@dataclass
class VisualizationConfig:
    """Configuration for visualization settings."""
    
    # Figure settings
    figure_dpi: int = 300
    figure_format: str = 'png'  # 'png', 'pdf', 'svg'
    
    # Style settings
    style: str = 'seaborn-v0_8-whitegrid'
    palette: str = 'husl'
    
    # Font settings
    font_family: str = 'serif'
    font_size: int = 12
    title_size: int = 14
    label_size: int = 12
    tick_size: int = 10
    legend_size: int = 10
    
    # Color settings
    n_colors: int = 12
    cmap_heatmap: str = 'RdYlBu_r'
    cmap_ranking: str = 'RdYlGn_r'
    
    # Figure sizes (width, height) in inches
    heatmap_size: tuple = (14, 10)
    comparison_size: tuple = (16, 12)
    feature_size: tuple = (16, 6)
    summary_size: tuple = (16, 12)


@dataclass
class SensorConfig:
    """Configuration for sensor analysis."""
    
    # Sensor names
    sensors: List[str] = field(default_factory=lambda: ['m1ai1', 'm1ai2', 'm1ai0'])
    
    # Cross-validation for sensor analysis
    cv_folds: int = 5
    
    # Algorithms for sensor comparison (subset for speed)
    comparison_algorithms: List[str] = field(default_factory=lambda: [
        'RandomForest', 'XGBoost', 'SVC', 'LogisticRegression', 'MLPClassifier'
    ])


# Default configuration instance
DEFAULT_FEATURE_CONFIG = FeatureConfig()
DEFAULT_PREPROCESSING_CONFIG = PreprocessingConfig()
DEFAULT_FEATURE_SELECTION_CONFIG = FeatureSelectionConfig()
DEFAULT_MODEL_CONFIG = ModelConfig()
DEFAULT_VISUALIZATION_CONFIG = VisualizationConfig()
DEFAULT_SENSOR_CONFIG = SensorConfig()


def get_default_config() -> Dict[str, Any]:
    """
    Get all default configurations as a dictionary.
    
    Returns:
        Dictionary containing all configuration objects.
    """
    return {
        'features': DEFAULT_FEATURE_CONFIG,
        'preprocessing': DEFAULT_PREPROCESSING_CONFIG,
        'feature_selection': DEFAULT_FEATURE_SELECTION_CONFIG,
        'models': DEFAULT_MODEL_CONFIG,
        'visualization': DEFAULT_VISUALIZATION_CONFIG,
        'sensors': DEFAULT_SENSOR_CONFIG
    }
