"""
Sensor Comparison Analysis Module for Railway Event Detection.

This module provides functionality for:
- Individual sensor performance analysis
- Cross-sensor validation
- Feature importance analysis across sensors
- Statistical comparison between sensors
"""

import os
from typing import Dict, List, Any, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from sklearn.model_selection import (
    cross_validate, GridSearchCV, StratifiedKFold
)
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

from .config import (
    FeatureConfig, SensorConfig,
    DEFAULT_FEATURE_CONFIG, DEFAULT_SENSOR_CONFIG
)


class SensorComparisonAnalysis:
    """
    Comprehensive sensor comparison analysis for railway vibration data.
    
    This class enables:
    - Individual sensor performance evaluation
    - Cross-sensor model transferability testing
    - Feature importance comparison across sensors
    - Statistical significance testing
    
    Attributes:
        feature_config: Feature configuration
        sensor_config: Sensor configuration
        sensor_data: Dictionary storing data for each sensor
        individual_results: Results from individual sensor analysis
        cross_validation_matrix: Cross-sensor validation results
        feature_importance_results: Feature importance rankings
    
    Example:
        >>> analyzer = SensorComparisonAnalysis()
        >>> results = analyzer.run_analysis(['sensor1.csv', 'sensor2.csv'])
        >>> analyzer.create_visualizations('figures/')
    """
    
    def __init__(
        self,
        feature_config: Optional[FeatureConfig] = None,
        sensor_config: Optional[SensorConfig] = None,
        verbose: bool = True
    ):
        """
        Initialize the sensor comparison analysis.
        
        Args:
            feature_config: Feature configuration
            sensor_config: Sensor configuration
            verbose: Print progress messages
        """
        self.feature_config = feature_config or DEFAULT_FEATURE_CONFIG
        self.sensor_config = sensor_config or DEFAULT_SENSOR_CONFIG
        self.verbose = verbose
        
        self.sensor_data = {}
        self.individual_results = {}
        self.cross_validation_matrix = {}
        self.feature_importance_results = {}
        self.statistical_results = {}
    
    def _log(self, message: str):
        """Print message if verbose mode is enabled."""
        if self.verbose:
            print(message)
    
    def load_sensor_data(
        self,
        file_paths: List[str],
        sensor_mapping: Optional[Dict[str, str]] = None
    ) -> Dict[str, pd.DataFrame]:
        """
        Load data for each sensor from CSV files.
        
        Args:
            file_paths: List of paths to sensor data files
            sensor_mapping: Optional mapping of file patterns to sensor names
            
        Returns:
            Dictionary mapping sensor names to DataFrames
        """
        # Default sensor mapping based on filename patterns
        default_mapping = {
            'm1ai1': 'm1ai1',
            'm1ai2': 'm1ai2',
            'm2ai0': 'm1ai0',  # Map m2ai0 to m1ai0 for consistency
            'm1ai0': 'm1ai0'
        }
        sensor_mapping = sensor_mapping or default_mapping
        
        for file_path in file_paths:
            sensor_name = None
            
            # Determine sensor name from file path
            for pattern, name in sensor_mapping.items():
                if pattern in file_path.lower():
                    sensor_name = name
                    break
            
            if sensor_name is None:
                self._log(f"Could not determine sensor for {file_path}, skipping")
                continue
            
            try:
                df = pd.read_csv(file_path)
                self._log(f"Loaded {sensor_name}: {df.shape}")
                self._log(f"  Target distribution: {dict(df[self.feature_config.target_column].value_counts())}")
                self.sensor_data[sensor_name] = df
            except Exception as e:
                self._log(f"Error loading {sensor_name} from {file_path}: {e}")
        
        return self.sensor_data
    
    def preprocess_sensor_data(
        self,
        df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.Series, StandardScaler, List[str]]:
        """
        Preprocess individual sensor data.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Tuple of (scaled features, target, scaler, feature names)
        """
        df = df.fillna(df.median(numeric_only=True))
        
        available_features = [
            col for col in self.feature_config.all_features
            if col in df.columns
        ]
        
        X = df[available_features]
        y = df[self.feature_config.target_column]
        
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        X_scaled = pd.DataFrame(X_scaled, columns=available_features)
        
        return X_scaled, y, scaler, available_features
    
    def get_algorithms(self) -> Dict[str, Dict[str, Any]]:
        """
        Get algorithms for sensor comparison.

        Only the algorithms listed in the sensor configuration's
        ``comparison_algorithms`` are returned.

        Returns:
            Dictionary of algorithm configurations
        """
        available = {
            'RandomForest': {
                'model': RandomForestClassifier(random_state=42),
                'params': {
                    'n_estimators': [100, 200],
                    'max_depth': [10, 20, None],
                    'min_samples_split': [2, 5]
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

        selected = {
            name: config for name, config in available.items()
            if name in self.sensor_config.comparison_algorithms
        }

        if not selected:
            raise ValueError(
                "None of the configured comparison_algorithms "
                f"{self.sensor_config.comparison_algorithms} are available. "
                f"Choose from: {sorted(available)}"
            )

        return selected

    def evaluate_model_cv(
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
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)

        # One pass over the folds for all four metrics, rather than four
        # separate passes that would each refit the model.
        scores = cross_validate(
            model, X, y, cv=cv,
            scoring=('accuracy', 'f1_weighted',
                     'precision_weighted', 'recall_weighted')
        )

        return {
            'accuracy_mean': scores['test_accuracy'].mean(),
            'accuracy_std': scores['test_accuracy'].std(),
            'f1_mean': scores['test_f1_weighted'].mean(),
            'f1_std': scores['test_f1_weighted'].std(),
            'precision_mean': scores['test_precision_weighted'].mean(),
            'precision_std': scores['test_precision_weighted'].std(),
            'recall_mean': scores['test_recall_weighted'].mean(),
            'recall_std': scores['test_recall_weighted'].std()
        }
    
    def analyze_individual_sensors(self) -> Dict[str, Dict[str, Any]]:
        """
        Analyze each sensor individually.
        
        Returns:
            Dictionary with results for each sensor
        """
        self._log("\n" + "=" * 60)
        self._log("INDIVIDUAL SENSOR ANALYSIS")
        self._log("=" * 60)
        
        algorithms = self.get_algorithms()
        
        for sensor in self.sensor_config.sensors:
            if sensor not in self.sensor_data:
                continue
            
            self._log(f"\nAnalyzing sensor: {sensor}")
            df = self.sensor_data[sensor]
            X, y, scaler, features = self.preprocess_sensor_data(df)
            
            self._log(f"  Dataset: {X.shape[0]} samples, {X.shape[1]} features")
            
            sensor_results = {}
            
            for alg_name, alg_config in algorithms.items():
                self._log(f"  Testing {alg_name}...")

                cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
                grid_search = GridSearchCV(
                    alg_config['model'],
                    alg_config['params'],
                    cv=cv,
                    scoring='accuracy',
                    n_jobs=-1,
                    verbose=0
                )
                
                try:
                    grid_search.fit(X, y)
                    best_model = grid_search.best_estimator_
                    evaluation = self.evaluate_model_cv(best_model, X, y)
                    
                    sensor_results[alg_name] = {
                        'best_params': grid_search.best_params_,
                        'best_score': grid_search.best_score_,
                        'evaluation': evaluation,
                        'model': best_model,
                        'scaler': scaler,
                        'features': features
                    }
                    
                    self._log(f"    Accuracy: {evaluation['accuracy_mean']:.4f}")

                except Exception as e:
                    self._log(f"    Error: {e}")
                    sensor_results[alg_name] = {'error': str(e)}
            
            self.individual_results[sensor] = sensor_results
        
        return self.individual_results
    
    def cross_sensor_validation(self) -> Dict[str, Dict[str, float]]:
        """
        Perform cross-sensor validation.
        
        Tests models trained on one sensor against data from other sensors.
        
        Returns:
            Matrix of cross-sensor validation results
        """
        self._log("\n" + "=" * 60)
        self._log("CROSS-SENSOR VALIDATION")
        self._log("=" * 60)
        
        # Get best model for each sensor
        best_models = {}
        for sensor, results in self.individual_results.items():
            best_acc = 0
            best_model_info = None
            
            for alg_name, result in results.items():
                if 'error' not in result and result['evaluation']['accuracy_mean'] > best_acc:
                    best_acc = result['evaluation']['accuracy_mean']
                    best_model_info = {
                        'name': alg_name,
                        'model': result['model'],
                        'scaler': result['scaler'],
                        'features': result['features']
                    }
            
            if best_model_info:
                best_models[sensor] = best_model_info
                self._log(f"Best model for {sensor}: {best_model_info['name']} (Accuracy: {best_acc:.4f})")
        
        # Cross-validation matrix
        for train_sensor, train_info in best_models.items():
            self.cross_validation_matrix[train_sensor] = {}
            
            for test_sensor in self.sensor_data.keys():
                # Get test data
                test_df = self.sensor_data[test_sensor]

                # The scaler and model were fitted on the training sensor's
                # feature list, in that exact order, so the test frame is
                # reindexed to match rather than intersected. A feature the
                # test sensor lacks becomes NaN and is filled below; dropping
                # or reordering columns here would silently misalign the
                # scaler's per-column statistics.
                train_features = train_info['features']
                X_test = test_df.reindex(columns=train_features)
                X_test = X_test.fillna(X_test.median())
                # A feature missing from the test sensor entirely stays NaN
                # after a median fill, so fall back to zero (the training mean
                # after standardisation).
                X_test = X_test.fillna(0.0)
                y_test = test_df[self.feature_config.target_column]

                try:
                    X_test_scaled = train_info['scaler'].transform(X_test)
                    y_pred = train_info['model'].predict(X_test_scaled)
                    accuracy = accuracy_score(y_test, y_pred)
                except Exception as e:
                    accuracy = np.nan
                    self._log(f"  Error testing {train_sensor} -> {test_sensor}: {e}")

                self.cross_validation_matrix[train_sensor][test_sensor] = accuracy
                self._log(f"  Train: {train_sensor} -> Test: {test_sensor}: {accuracy:.4f}")
        
        return self.cross_validation_matrix
    
    def analyze_sensor_features(self) -> Dict[str, pd.DataFrame]:
        """
        Analyze feature importance for each sensor.
        
        Returns:
            Dictionary mapping sensors to feature importance DataFrames
        """
        self._log("\n" + "=" * 60)
        self._log("SENSOR FEATURE IMPORTANCE ANALYSIS")
        self._log("=" * 60)
        
        for sensor in self.sensor_data.keys():
            self._log(f"\nAnalyzing features for sensor: {sensor}")
            
            df = self.sensor_data[sensor]
            X, y, scaler, features = self.preprocess_sensor_data(df)
            
            # Use ExtraTrees for feature importance
            model = ExtraTreesClassifier(n_estimators=100, random_state=42)
            model.fit(X, y)
            
            importance_df = pd.DataFrame({
                'feature': features,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            self.feature_importance_results[sensor] = importance_df
            
            self._log(f"  Top 5 features for {sensor}:")
            for _, row in importance_df.head(5).iterrows():
                self._log(f"    {row['feature']}: {row['importance']:.4f}")
        
        return self.feature_importance_results
    
    def statistical_comparison(self) -> Dict[str, Any]:
        """
        Perform statistical comparison between sensors.
        
        Returns:
            Dictionary with statistical test results
        """
        self._log("\n" + "=" * 60)
        self._log("STATISTICAL COMPARISON")
        self._log("=" * 60)
        
        # Get accuracy scores for each sensor
        sensor_accuracies = {}
        
        for sensor, results in self.individual_results.items():
            accuracies = []
            for alg_name, result in results.items():
                if 'error' not in result:
                    accuracies.append(result['evaluation']['accuracy_mean'])
            sensor_accuracies[sensor] = accuracies
        
        # Perform pairwise t-tests
        self._log("\nPairwise t-test results (p-values):")
        
        sensors = list(sensor_accuracies.keys())
        pairwise_results = {}
        
        for i, sensor1 in enumerate(sensors):
            for j, sensor2 in enumerate(sensors):
                if i < j:
                    # A t-test needs at least two observations per group;
                    # with fewer, scipy returns NaN rather than erroring, so
                    # skip the pair explicitly instead of reporting "ns".
                    if (len(sensor_accuracies[sensor1]) < 2 or
                            len(sensor_accuracies[sensor2]) < 2):
                        self._log(f"  {sensor1} vs {sensor2}: too few "
                                  f"successful models to test")
                        continue

                    t_stat, p_value = stats.ttest_ind(
                        sensor_accuracies[sensor1],
                        sensor_accuracies[sensor2]
                    )


                    significance = "***" if p_value < 0.001 else \
                                  "**" if p_value < 0.01 else \
                                  "*" if p_value < 0.05 else "ns"
                    
                    pairwise_results[f"{sensor1}_vs_{sensor2}"] = {
                        't_statistic': t_stat,
                        'p_value': p_value,
                        'significance': significance
                    }
                    
                    self._log(f"  {sensor1} vs {sensor2}: p={p_value:.4f} {significance}")
        
        self.statistical_results = {
            'sensor_accuracies': sensor_accuracies,
            'pairwise_tests': pairwise_results
        }
        
        return self.statistical_results
    
    def create_visualizations(
        self,
        save_path: Optional[str] = None
    ) -> Dict[str, plt.Figure]:
        """
        Create visualizations for sensor comparison.
        
        Args:
            save_path: Directory to save figures
            
        Returns:
            Dictionary of figure objects
        """
        figures = {}

        if save_path:
            os.makedirs(save_path, exist_ok=True)

        # 1. Individual sensor performance comparison
        fig1, ax1 = plt.subplots(figsize=(12, 6))
        
        sensors = []
        accuracies = []
        f1_scores = []
        
        for sensor, results in self.individual_results.items():
            for alg_name, result in results.items():
                if 'error' not in result:
                    sensors.append(f"{sensor}\n({alg_name})")
                    accuracies.append(result['evaluation']['accuracy_mean'])
                    f1_scores.append(result['evaluation']['f1_mean'])
        
        x = np.arange(len(sensors))
        width = 0.35
        
        ax1.bar(x - width/2, accuracies, width, label='Accuracy', alpha=0.8)
        ax1.bar(x + width/2, f1_scores, width, label='F1-Score', alpha=0.8)
        
        ax1.set_ylabel('Score')
        ax1.set_title('Individual Sensor Performance Comparison')
        ax1.set_xticks(x)
        ax1.set_xticklabels(sensors, rotation=45, ha='right')
        ax1.legend()
        # Zoom on the observed range instead of a fixed floor, which would
        # clip any bar that falls below it.
        lowest = min(accuracies + f1_scores) if accuracies else 0.0
        ax1.set_ylim(max(0.0, lowest - 0.05), 1.02)
        ax1.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        figures['individual_performance'] = fig1
        
        if save_path:
            fig1.savefig(os.path.join(save_path, 'sensor_individual_performance.png'),
                        dpi=300, bbox_inches='tight')
        
        # 2. Cross-sensor validation heatmap
        if self.cross_validation_matrix:
            fig2, ax2 = plt.subplots(figsize=(10, 8))
            
            sensors = list(self.cross_validation_matrix.keys())
            matrix = np.full((len(sensors), len(sensors)), np.nan)

            for i, train_sensor in enumerate(sensors):
                for j, test_sensor in enumerate(sensors):
                    matrix[i, j] = self.cross_validation_matrix.get(
                        train_sensor, {}
                    ).get(test_sensor, np.nan)

            # Scale the colour map to the observed accuracies; a fixed vmin
            # would saturate every cell below it to the same colour.
            finite = matrix[np.isfinite(matrix)]
            vmin = float(finite.min()) if finite.size else 0.0
            sns.heatmap(
                matrix, annot=True, fmt='.3f',
                xticklabels=sensors, yticklabels=sensors,
                cmap='RdYlGn', vmin=vmin, vmax=1.0,
                ax=ax2
            )
            ax2.set_xlabel('Test Sensor')
            ax2.set_ylabel('Train Sensor')
            ax2.set_title('Cross-Sensor Validation Matrix')
            
            plt.tight_layout()
            figures['cross_validation'] = fig2
            
            if save_path:
                fig2.savefig(os.path.join(save_path, 'cross_sensor_validation.png'),
                            dpi=300, bbox_inches='tight')
        
        # 3. Feature importance comparison
        if self.feature_importance_results:
            fig3, axes = plt.subplots(1, len(self.feature_importance_results),
                                      figsize=(5 * len(self.feature_importance_results), 8))
            
            if len(self.feature_importance_results) == 1:
                axes = [axes]
            
            for ax, (sensor, importance_df) in zip(axes, self.feature_importance_results.items()):
                top_features = importance_df.head(10)
                
                ax.barh(top_features['feature'], top_features['importance'], alpha=0.8)
                ax.set_xlabel('Importance')
                ax.set_title(f'{sensor}\nTop 10 Features')
                ax.invert_yaxis()
            
            plt.suptitle('Feature Importance Comparison Across Sensors', fontsize=14)
            plt.tight_layout()
            figures['feature_importance'] = fig3
            
            if save_path:
                fig3.savefig(os.path.join(save_path, 'feature_importance_comparison.png'),
                            dpi=300, bbox_inches='tight')
        
        return figures
    
    def generate_summary_tables(self) -> Dict[str, pd.DataFrame]:
        """
        Generate summary tables for the paper.
        
        Returns:
            Dictionary of summary DataFrames
        """
        tables = {}
        
        # Table 1: Individual Sensor Performance
        performance_data = []
        for sensor, results in self.individual_results.items():
            best_acc = 0
            best_result = None
            best_alg = None
            
            for alg_name, result in results.items():
                if 'error' not in result and result['evaluation']['accuracy_mean'] > best_acc:
                    best_acc = result['evaluation']['accuracy_mean']
                    best_result = result['evaluation']
                    best_alg = alg_name
            
            if best_result:
                performance_data.append({
                    'Sensor': sensor,
                    'Accuracy': best_result['accuracy_mean'],
                    'F1-Score': best_result['f1_mean'],
                    'Precision': best_result['precision_mean'],
                    'Recall': best_result['recall_mean'],
                    'Best Algorithm': best_alg
                })
        
        tables['individual_performance'] = pd.DataFrame(performance_data)
        
        # Table 2: Cross-Sensor Validation
        if self.cross_validation_matrix:
            cross_val_data = []
            sensors = list(self.cross_validation_matrix.keys())
            
            for train_sensor in sensors:
                row = {'Train Sensor': train_sensor}
                for test_sensor in sensors:
                    row[test_sensor] = self.cross_validation_matrix.get(
                        train_sensor, {}
                    ).get(test_sensor, np.nan)
                cross_val_data.append(row)
            
            tables['cross_validation'] = pd.DataFrame(cross_val_data)
        
        # Table 3: Top Features per Sensor
        if self.feature_importance_results:
            feature_data = []
            max_features = 5
            
            for rank in range(max_features):
                row = {'Rank': rank + 1}
                for sensor, importance_df in self.feature_importance_results.items():
                    if rank < len(importance_df):
                        row[sensor] = importance_df.iloc[rank]['feature']
                    else:
                        row[sensor] = 'N/A'
                feature_data.append(row)
            
            tables['top_features'] = pd.DataFrame(feature_data)
        
        return tables
    
    def run_complete_analysis(
        self,
        file_paths: List[str],
        save_path: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Run the complete sensor comparison analysis.
        
        Args:
            file_paths: Paths to sensor data files
            save_path: Directory to save outputs
            
        Returns:
            Dictionary with all analysis results
        """
        self._log("=" * 80)
        self._log("Starting Comprehensive Sensor Comparison Analysis")
        self._log("=" * 80)
        
        # Load data
        self._log("\nLoading sensor data...")
        self.load_sensor_data(file_paths)
        
        if not self.sensor_data:
            self._log("No data loaded. Please check file paths.")
            return {}
        
        self._log(f"Successfully loaded {len(self.sensor_data)} sensor datasets")
        
        # Run analyses
        individual_results = self.analyze_individual_sensors()
        cross_validation_matrix = self.cross_sensor_validation()
        feature_importance = self.analyze_sensor_features()
        statistical_results = self.statistical_comparison()
        
        # Generate outputs
        if save_path:
            os.makedirs(save_path, exist_ok=True)
            figures = self.create_visualizations(save_path)
            
            # Save summary tables
            tables = self.generate_summary_tables()
            for name, df in tables.items():
                df.to_csv(os.path.join(save_path, f'{name}.csv'), index=False)
        else:
            figures = self.create_visualizations()
            tables = self.generate_summary_tables()
        
        self._log("\nAnalysis completed successfully!")
        
        return {
            'individual_results': individual_results,
            'cross_validation_matrix': cross_validation_matrix,
            'feature_importance': feature_importance,
            'statistical_results': statistical_results,
            'tables': tables
        }


def main():
    """Example usage of sensor comparison analysis."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Sensor Comparison Analysis')
    parser.add_argument('--data-dir', type=str, required=True,
                       help='Directory containing sensor data files')
    parser.add_argument('--output-dir', type=str, default='results/sensors',
                       help='Directory for output files')
    
    args = parser.parse_args()
    
    import glob
    file_paths = glob.glob(os.path.join(args.data_dir, '*.csv'))
    
    if not file_paths:
        print(f"No CSV files found in {args.data_dir}")
        return
    
    analyzer = SensorComparisonAnalysis()
    results = analyzer.run_complete_analysis(file_paths, args.output_dir)
    
    # Print summary tables
    print("\n" + "=" * 80)
    print("SUMMARY TABLES")
    print("=" * 80)
    
    for name, df in results['tables'].items():
        print(f"\n{name.upper().replace('_', ' ')}:")
        print(df.to_string(index=False))


if __name__ == '__main__':
    main()
