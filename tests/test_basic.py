"""
Unit tests for the Railway Event Detection package.

Run with: pytest tests/ -v
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


class TestConfig:
    """Test configuration classes."""

    def test_feature_config(self):
        """Test FeatureConfig initialization."""
        from src.config import FeatureConfig

        config = FeatureConfig()

        assert len(config.statistical_features) == 8
        assert len(config.amplitude_features) == 2
        assert len(config.spectral_features) == 5
        assert len(config.event_features) == 1
        assert len(config.all_features) == 16
        assert config.target_column == 'event'

    def test_model_config(self):
        """Test ModelConfig initialization."""
        from src.config import ModelConfig

        config = ModelConfig()

        assert config.random_state == 42
        assert config.cv_folds == 5
        assert config.scoring == 'accuracy'

    def test_algorithm_configs(self):
        """Test algorithm configurations."""
        from src.config import ModelConfig

        configs = ModelConfig.get_algorithm_configs()

        assert len(configs) == 13
        assert 'RandomForest' in configs
        assert 'MLPClassifier' in configs
        assert 'SVC' in configs
        assert 'NaiveBayes' in configs

    def test_lda_grid_has_no_invalid_combinations(self):
        """LDA's 'svd' solver rejects shrinkage, so the two must not combine.

        A single cross-product grid would generate svd+shrinkage candidates
        that GridSearchCV scores as NaN, silently degrading the search.
        """
        from sklearn.model_selection import ParameterGrid

        from src.config import ModelConfig

        grid = ModelConfig.get_algorithm_configs()['LDA']['params']

        for candidate in ParameterGrid(grid):
            if candidate.get('solver') == 'svd':
                assert candidate.get('shrinkage') is None


class TestFeatureSelector:
    """Test feature selection methods."""

    @pytest.fixture
    def sample_data(self):
        """Generate sample data for testing."""
        rng = np.random.default_rng(42)
        n_samples = 100
        n_features = 16

        X = pd.DataFrame(
            rng.normal(size=(n_samples, n_features)),
            columns=[f'feature_{i}' for i in range(n_features)]
        )
        y = pd.Series(rng.integers(0, 2, n_samples))

        return X, y

    def test_variance_threshold(self, sample_data):
        """Test variance threshold feature selection."""
        from src.feature_selection import FeatureSelector

        X, y = sample_data
        selector = FeatureSelector()

        result = selector.apply_variance_threshold(X, y, threshold=0.0)

        assert 'selector' in result
        assert 'X_selected' in result
        assert 'selected_features' in result
        assert result['n_features'] <= X.shape[1]

    def test_zero_threshold_is_honoured(self, sample_data):
        """threshold=0.0 must be used, not treated as 'unset'.

        A falsy-value fallback would substitute the configured default (0.01)
        and drop features the caller asked to keep.
        """
        from src.feature_selection import FeatureSelector

        X, y = sample_data
        selector = FeatureSelector()

        result = selector.apply_variance_threshold(X, y, threshold=0.0)

        assert result['selector'].threshold == 0.0

    def test_select_k_best(self, sample_data):
        """Test SelectKBest feature selection."""
        from src.feature_selection import FeatureSelector

        X, y = sample_data
        selector = FeatureSelector()

        result = selector.apply_select_k_best(X, y, k=5)

        assert result['n_features'] == 5
        assert len(result['selected_features']) == 5

    def test_tree_importances_match_selection(self, sample_data):
        """Reported importances must come from the selector's own estimator."""
        from src.feature_selection import FeatureSelector

        X, y = sample_data
        selector = FeatureSelector()

        result = selector.apply_tree_selection(X, y)
        importance = result['feature_importance']

        selected = set(result['selected_features'])
        flagged = set(importance.loc[importance['selected'], 'feature'])

        assert selected == flagged

    def test_apply_all_methods_resets_between_calls(self, sample_data):
        """A narrower second call must not report the first call's methods."""
        from src.feature_selection import FeatureSelector

        X, y = sample_data
        selector = FeatureSelector()

        selector.apply_all_methods(X, y, methods=['VarianceThreshold', 'RFE'])
        second = selector.apply_all_methods(X, y, methods=['RFE'])

        assert set(second) == {'RFE'}


class TestVisualization:
    """Test visualization functions."""

    @pytest.fixture
    def sample_results(self):
        """Generate sample results DataFrame."""
        rng = np.random.default_rng(0)
        data = []
        algorithms = ['RandomForest', 'SVC', 'MLPClassifier']
        fs_methods = ['No_Feature_Selection', 'RFE', 'SelectKBest']

        for alg in algorithms:
            for fs in fs_methods:
                data.append({
                    'Algorithm': alg,
                    'Feature_Selection': fs,
                    'N_Features': int(rng.integers(6, 17)),
                    'CV_Accuracy_Mean': rng.uniform(0.9, 0.99),
                    'CV_Accuracy_Std': rng.uniform(0.01, 0.03),
                    'CV_F1_Mean': rng.uniform(0.9, 0.99),
                    'CV_Precision_Mean': rng.uniform(0.9, 0.99),
                    'CV_Recall_Mean': rng.uniform(0.9, 0.99)
                })

        return pd.DataFrame(data)

    def test_visualizer_init(self, sample_results):
        """Test ResultsVisualizer initialization."""
        from src.visualization import ResultsVisualizer

        visualizer = ResultsVisualizer(sample_results)

        assert visualizer.summary_df is not None
        assert len(visualizer.summary_df) == 9

    def test_summary_table(self, sample_results):
        """Test summary table generation."""
        from src.visualization import ResultsVisualizer

        visualizer = ResultsVisualizer(sample_results)
        summary = visualizer.create_summary_table(top_n=5)

        assert len(summary) <= 5
        assert 'Rank' in summary.columns

    def test_summary_table_leaves_source_untouched(self, sample_results):
        """Renaming the summary's columns must not mutate the input frame."""
        from src.visualization import ResultsVisualizer

        visualizer = ResultsVisualizer(sample_results)
        original_columns = list(visualizer.summary_df.columns)

        visualizer.create_summary_table(top_n=5)

        assert list(visualizer.summary_df.columns) == original_columns

    def test_palette_cycles_when_short(self, sample_results):
        """More series than palette colours must still yield one colour each."""
        from src.visualization import ResultsVisualizer

        visualizer = ResultsVisualizer(sample_results)
        n = visualizer.config.n_colors + 5

        assert len(visualizer._palette(n)) == n


class TestSensorAnalysis:
    """Test the cross-sensor comparison module."""

    def test_log_accepts_a_single_message(self):
        """_log takes only a message; extra print kwargs would raise."""
        from src.sensor_analysis import SensorComparisonAnalysis

        analyzer = SensorComparisonAnalysis(verbose=True)
        analyzer._log('progress message')


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
