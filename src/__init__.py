"""
Railway Event Detection using Machine Learning.

A comprehensive framework for detecting critical events in railway infrastructure
using vibration signals from trackside accelerometers.

This package provides:
- Five feature selection methods plus an unselected baseline
- Thirteen classification algorithms with hyperparameter optimization
- Five-fold stratified cross-validation
- Cross-sensor transferability analysis
- Publication-ready visualizations

Example:
    >>> from src.models import VibrationAnalysisPipeline
    >>> from src.visualization import ResultsVisualizer
    >>> 
    >>> # Run analysis
    >>> pipeline = VibrationAnalysisPipeline()
    >>> results = pipeline.run_analysis(['data/sensor1.csv', 'data/sensor2.csv'])
    >>> 
    >>> # Generate visualizations
    >>> visualizer = ResultsVisualizer(pipeline.summary_df)
    >>> visualizer.generate_all_figures(save_path='results/')

Reference:
    Amin, M.A., Najeh, T., Sridharan, N.V., Ghoul, A., & Karim, R. (2026).
    Enhancing railway infrastructure monitoring with AI: A machine learning
    approach for event detection. Transportation Engineering, 23, 100414.
    https://doi.org/10.1016/j.treng.2025.100414
"""

__version__ = "1.0.0"
__author__ = "Mohammad Adoul Amin"
__email__ = "mohammed.amin.adoul@associated.ltu.se"
__license__ = "MIT"

from .config import (
    FeatureConfig,
    PreprocessingConfig,
    FeatureSelectionConfig,
    ModelConfig,
    VisualizationConfig,
    SensorConfig,
    get_default_config
)

from .models import VibrationAnalysisPipeline
from .feature_selection import FeatureSelector, compare_feature_selection_methods
from .visualization import ResultsVisualizer
from .sensor_analysis import SensorComparisonAnalysis

__all__ = [
    # Configuration
    'FeatureConfig',
    'PreprocessingConfig',
    'FeatureSelectionConfig',
    'ModelConfig',
    'VisualizationConfig',
    'SensorConfig',
    'get_default_config',
    
    # Main classes
    'VibrationAnalysisPipeline',
    'FeatureSelector',
    'ResultsVisualizer',
    'SensorComparisonAnalysis',
    
    # Utility functions
    'compare_feature_selection_methods',
]
