"""
Machine Learning Models and Training Pipeline for Railway Event Detection.

This module provides:
- VibrationAnalysisPipeline: Main class for running the complete ML analysis
- Model training with hyperparameter optimization
- Cross-validation evaluation
- Results aggregation and export
"""

import os
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    cross_validate, GridSearchCV, StratifiedKFold
)
from sklearn.preprocessing import StandardScaler, LabelEncoder
from tqdm import tqdm

from .config import (
    ModelConfig, FeatureConfig,
    DEFAULT_MODEL_CONFIG, DEFAULT_FEATURE_CONFIG
)
from .feature_selection import FeatureSelector


class VibrationAnalysisPipeline:
    """
    Complete pipeline for vibration-based event detection using ML.
    
    This class handles:
    - Data loading and preprocessing
    - Feature selection
    - Model training with hyperparameter optimization
    - Cross-validation evaluation
    - Results aggregation
    
    Attributes:
        feature_config: Configuration for features
        model_config: Configuration for models
        results: Dictionary storing all analysis results
        summary_df: DataFrame with summary of all experiments
    
    Example:
        >>> pipeline = VibrationAnalysisPipeline()
        >>> results = pipeline.run_analysis(['data/sensor1.csv', 'data/sensor2.csv'])
        >>> print(pipeline.get_best_model())
    """
    
    def __init__(
        self,
        feature_config: Optional[FeatureConfig] = None,
        model_config: Optional[ModelConfig] = None,
        use_quick_configs: bool = False,
        verbose: bool = True
    ):
        """
        Initialize the analysis pipeline.
        
        Args:
            feature_config: Feature configuration object
            model_config: Model configuration object
            use_quick_configs: Use reduced hyperparameter grids for faster execution
            verbose: Print progress messages
        """
        self.feature_config = feature_config or DEFAULT_FEATURE_CONFIG
        self.model_config = model_config or DEFAULT_MODEL_CONFIG
        self.use_quick_configs = use_quick_configs
        self.verbose = verbose
        
        self.results = {}
        self.summary_df = None
        self.feature_selector = FeatureSelector()
        self.scaler = StandardScaler()
        
        # Get algorithm configurations
        if use_quick_configs:
            self.algorithms = ModelConfig.get_quick_configs()
        else:
            self.algorithms = ModelConfig.get_algorithm_configs()
    
    def _log(self, message: str):
        """Print message if verbose mode is enabled."""
        if self.verbose:
            print(message)
    
    def load_data(
        self,
        file_paths: Union[str, List[str]],
        add_source_feature: bool = True
    ) -> pd.DataFrame:
        """
        Load and combine data from multiple CSV files.
        
        Args:
            file_paths: Single path or list of paths to CSV files
            add_source_feature: Add source file as an encoded feature
            
        Returns:
            Combined DataFrame with all data
            
        Raises:
            ValueError: If no data files could be loaded
        """
        if isinstance(file_paths, str):
            file_paths = [file_paths]
        
        combined_data = []
        
        for file_path in file_paths:
            try:
                df = pd.read_csv(file_path)
                if add_source_feature:
                    df['source_file'] = os.path.basename(file_path)
                combined_data.append(df)
                self._log(f"Loaded {file_path}: {df.shape}")
            except Exception as e:
                self._log(f"Error loading {file_path}: {e}")
        
        if not combined_data:
            raise ValueError("No data files could be loaded")
        
        combined_df = pd.concat(combined_data, ignore_index=True)
        self._log(f"Combined dataset shape: {combined_df.shape}")
        
        return combined_df
    
    def preprocess_data(
        self,
        df: pd.DataFrame,
        fit_scaler: bool = True
    ) -> Tuple[pd.DataFrame, pd.Series, StandardScaler]:
        """
        Preprocess the data for ML training.
        
        Args:
            df: Input DataFrame
            fit_scaler: Whether to fit the scaler (True for training)
            
        Returns:
            Tuple of (scaled features, target, scaler)
        """
        # Handle missing values
        df = df.fillna(df.median(numeric_only=True))
        
        # Get available features
        feature_columns = [
            col for col in self.feature_config.all_features
            if col in df.columns
        ]
        
        # Handle source file encoding if present
        if 'source_file' in df.columns:
            le = LabelEncoder()
            df['source_file_encoded'] = le.fit_transform(df['source_file'])
            feature_columns.append('source_file_encoded')
        
        # Separate features and target
        X = df[feature_columns].copy()
        y = df[self.feature_config.target_column].copy()
        
        # Scale features
        if fit_scaler:
            X_scaled = self.scaler.fit_transform(X)
        else:
            X_scaled = self.scaler.transform(X)
        
        X_scaled = pd.DataFrame(X_scaled, columns=feature_columns)
        
        return X_scaled, y, self.scaler
    
    def evaluate_model(
        self,
        model,
        X: pd.DataFrame,
        y: pd.Series,
        cv_folds: int = 5
    ) -> Dict[str, float]:
        """
        Evaluate model using cross-validation.
        
        Args:
            model: Fitted sklearn model
            X: Feature matrix
            y: Target vector
            cv_folds: Number of CV folds
            
        Returns:
            Dictionary with evaluation metrics
        """
        cv = StratifiedKFold(
            n_splits=cv_folds,
            shuffle=True,
            random_state=self.model_config.random_state
        )

        # A single cross_validate pass yields all four metrics from the same
        # folds; scoring them separately would refit every model four times.
        scores = cross_validate(
            model, X, y, cv=cv,
            scoring=('accuracy', 'f1_weighted',
                     'precision_weighted', 'recall_weighted')
        )

        return {
            'cv_accuracy_mean': scores['test_accuracy'].mean(),
            'cv_accuracy_std': scores['test_accuracy'].std(),
            'cv_f1_mean': scores['test_f1_weighted'].mean(),
            'cv_f1_std': scores['test_f1_weighted'].std(),
            'cv_precision_mean': scores['test_precision_weighted'].mean(),
            'cv_precision_std': scores['test_precision_weighted'].std(),
            'cv_recall_mean': scores['test_recall_weighted'].mean(),
            'cv_recall_std': scores['test_recall_weighted'].std()
        }
    
    def train_model(
        self,
        alg_config: Dict[str, Any],
        X: np.ndarray,
        y: np.ndarray
    ) -> Dict[str, Any]:
        """
        Train a single model with hyperparameter optimization.

        Args:
            alg_config: Algorithm configuration with model and params
            X: Feature matrix
            y: Target vector

        Returns:
            Dictionary with training results
        """
        cv = StratifiedKFold(
            n_splits=self.model_config.cv_folds,
            shuffle=self.model_config.cv_shuffle,
            random_state=self.model_config.random_state
        )
        
        grid_search = GridSearchCV(
            alg_config['model'],
            alg_config['params'],
            cv=cv,
            scoring=self.model_config.scoring,
            n_jobs=self.model_config.n_jobs,
            verbose=self.model_config.verbose
        )
        
        try:
            grid_search.fit(X, y)
            best_model = grid_search.best_estimator_
            evaluation = self.evaluate_model(best_model, X, y)
            
            return {
                'best_params': grid_search.best_params_,
                'best_score': grid_search.best_score_,
                'evaluation': evaluation,
                'model': best_model,
                'success': True
            }
        except Exception as e:
            return {
                'error': str(e),
                'success': False
            }
    
    def run_analysis(
        self,
        file_paths: Union[str, List[str]],
        algorithms: Optional[List[str]] = None,
        feature_selection_methods: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Run the complete analysis pipeline.
        
        Args:
            file_paths: Paths to data files
            algorithms: List of algorithm names to evaluate (None for all)
            feature_selection_methods: List of FS methods to use (None for all)
            
        Returns:
            Dictionary with all results
        """
        self._log("=" * 60)
        self._log("Starting Comprehensive Vibration Analysis")
        self._log("=" * 60)
        
        # Load and preprocess data
        self._log("\n1. Loading and preprocessing data...")
        df = self.load_data(file_paths)
        X, y, scaler = self.preprocess_data(df)
        
        self._log(f"\nDataset info:")
        self._log(f"  - Features: {X.shape[1]}")
        self._log(f"  - Samples: {X.shape[0]}")
        self._log(f"  - Target distribution: {dict(y.value_counts())}")
        
        # Apply feature selection
        self._log("\n2. Applying feature selection methods...")
        feature_methods = self.feature_selector.apply_all_methods(
            X, y, methods=feature_selection_methods
        )
        
        # Filter algorithms if specified
        if algorithms:
            active_algorithms = {
                name: config for name, config in self.algorithms.items()
                if name in algorithms
            }
        else:
            active_algorithms = self.algorithms
        
        # Evaluate without feature selection
        self._log("\n3. Evaluating models WITHOUT feature selection...")
        self.results['No_Feature_Selection'] = {}
        
        for alg_name, alg_config in tqdm(
            active_algorithms.items(),
            desc="Training models",
            disable=not self.verbose
        ):
            self._log(f"  Processing {alg_name}...")
            result = self.train_model(alg_config, X.values, y.values)
            
            if result['success']:
                self.results['No_Feature_Selection'][alg_name] = {
                    'best_params': result['best_params'],
                    'best_score': result['best_score'],
                    'evaluation': result['evaluation'],
                    'n_features': X.shape[1]
                }
            else:
                self.results['No_Feature_Selection'][alg_name] = {
                    'error': result['error']
                }
        
        # Evaluate with feature selection
        self._log("\n4. Evaluating models WITH feature selection...")
        
        for fs_method, fs_data in feature_methods.items():
            self._log(f"\n  Feature Selection: {fs_method}")
            self._log(f"  Selected features: {fs_data['n_features']}")
            
            self.results[fs_method] = {}
            X_selected = fs_data['X_selected']
            
            for alg_name, alg_config in tqdm(
                active_algorithms.items(),
                desc=f"  {fs_method}",
                disable=not self.verbose
            ):
                self._log(f"    Processing {alg_name}...")
                result = self.train_model(alg_config, X_selected, y.values)
                
                if result['success']:
                    self.results[fs_method][alg_name] = {
                        'best_params': result['best_params'],
                        'best_score': result['best_score'],
                        'evaluation': result['evaluation'],
                        'n_features': fs_data['n_features'],
                        'selected_features': fs_data['selected_features']
                    }
                else:
                    self.results[fs_method][alg_name] = {
                        'error': result['error']
                    }
        
        # Generate summary
        self._generate_summary()
        
        self._log("\n" + "=" * 60)
        self._log("Analysis completed successfully!")
        self._log("=" * 60)
        
        return self.results
    
    def _generate_summary(self):
        """Generate summary DataFrame from results."""
        summary_data = []
        
        for fs_method, algorithms in self.results.items():
            for alg_name, result in algorithms.items():
                if 'error' not in result:
                    summary_data.append({
                        'Feature_Selection': fs_method,
                        'Algorithm': alg_name,
                        'N_Features': result['n_features'],
                        'Best_CV_Score': result['best_score'],
                        'CV_Accuracy_Mean': result['evaluation']['cv_accuracy_mean'],
                        'CV_Accuracy_Std': result['evaluation']['cv_accuracy_std'],
                        'CV_F1_Mean': result['evaluation']['cv_f1_mean'],
                        'CV_F1_Std': result['evaluation']['cv_f1_std'],
                        'CV_Precision_Mean': result['evaluation']['cv_precision_mean'],
                        'CV_Recall_Mean': result['evaluation']['cv_recall_mean']
                    })
        
        self.summary_df = pd.DataFrame(summary_data)
        if not self.summary_df.empty:
            self.summary_df = self.summary_df.sort_values(
                'CV_Accuracy_Mean', ascending=False
            )
    
    def get_best_model(self) -> Dict[str, Any]:
        """
        Get the best performing model configuration.
        
        Returns:
            Dictionary with best model information
        """
        if self.summary_df is None or self.summary_df.empty:
            return {}
        
        best = self.summary_df.iloc[0]
        return {
            'algorithm': best['Algorithm'],
            'feature_selection': best['Feature_Selection'],
            'n_features': best['N_Features'],
            'cv_accuracy': best['CV_Accuracy_Mean'],
            'cv_accuracy_std': best['CV_Accuracy_Std'],
            'cv_f1': best['CV_F1_Mean']
        }
    
    def get_top_models(self, n: int = 10) -> pd.DataFrame:
        """
        Get top N performing model configurations.
        
        Args:
            n: Number of top models to return
            
        Returns:
            DataFrame with top models
        """
        if self.summary_df is None:
            return pd.DataFrame()
        return self.summary_df.head(n)
    
    def save_results(
        self,
        output_path: str,
        include_timestamp: bool = True
    ) -> str:
        """
        Save results to CSV file.
        
        Args:
            output_path: Path for output file
            include_timestamp: Add timestamp to filename
            
        Returns:
            Path to saved file
        """
        if self.summary_df is None:
            raise ValueError("No results to save. Run analysis first.")
        
        if include_timestamp:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            base, ext = os.path.splitext(output_path)
            output_path = f"{base}_{timestamp}{ext}"
        
        self.summary_df.to_csv(output_path, index=False)
        self._log(f"Results saved to: {output_path}")
        
        return output_path
    
    def print_summary(self):
        """Print formatted summary of results."""
        if self.summary_df is None or self.summary_df.empty:
            print("No results available. Run analysis first.")
            return
        
        print("\n" + "=" * 80)
        print("COMPREHENSIVE RESULTS SUMMARY")
        print("=" * 80)
        
        # Top 10 models
        print("\nTop 10 Best Performing Models:")
        print("-" * 80)
        for idx, row in self.summary_df.head(10).iterrows():
            print(f"{row['Algorithm']} + {row['Feature_Selection']}: "
                  f"Accuracy={row['CV_Accuracy_Mean']:.4f}+/-{row['CV_Accuracy_Std']:.4f}, "
                  f"F1={row['CV_F1_Mean']:.4f}, Features={row['N_Features']}")
        
        # Best model
        best = self.get_best_model()
        print("\nBEST MODEL:")
        print(f"   Algorithm: {best['algorithm']}")
        print(f"   Feature Selection: {best['feature_selection']}")
        print(f"   CV Accuracy: {best['cv_accuracy']:.4f} +/- {best['cv_accuracy_std']:.4f}")
        print(f"   Number of Features: {best['n_features']}")

        # Feature selection impact
        print("\nFEATURE SELECTION IMPACT:")
        print("-" * 50)
        fs_stats = self.summary_df.groupby('Feature_Selection').agg({
            'CV_Accuracy_Mean': ['mean', 'std']
        }).round(4)
        fs_stats.columns = ['Mean', 'Std']
        fs_stats = fs_stats.sort_values('Mean', ascending=False)
        
        for method, row in fs_stats.iterrows():
            n_exps = len(self.summary_df[
                self.summary_df['Feature_Selection'] == method
            ])
            print(f"{method}: {row['Mean']:.4f}+/-{row['Std']:.4f} (n={n_exps})")

        # Algorithm performance
        print("\nALGORITHM PERFORMANCE:")
        print("-" * 50)
        alg_stats = self.summary_df.groupby('Algorithm').agg({
            'CV_Accuracy_Mean': ['mean', 'std']
        }).round(4)
        alg_stats.columns = ['Mean', 'Std']
        alg_stats = alg_stats.sort_values('Mean', ascending=False)
        
        for alg, row in alg_stats.iterrows():
            n_exps = len(self.summary_df[self.summary_df['Algorithm'] == alg])
            print(f"{alg}: {row['Mean']:.4f}+/-{row['Std']:.4f} (n={n_exps})")
