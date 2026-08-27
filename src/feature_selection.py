"""
Feature Selection Methods for Railway Event Detection.

This module provides various feature selection techniques:
- Variance Threshold
- SelectKBest (F-test)
- Recursive Feature Elimination (RFE)
- L1-based Selection (Lasso)
- Tree-based Selection

All methods are wrapped in a unified interface for easy comparison.
"""

from typing import Dict, List, Any, Optional
import numpy as np
import pandas as pd

from sklearn.feature_selection import (
    VarianceThreshold,
    SelectKBest,
    f_classif,
    RFE,
    SelectFromModel
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier

from .config import (
    FeatureSelectionConfig,
    DEFAULT_FEATURE_SELECTION_CONFIG
)


class FeatureSelector:
    """
    Unified interface for feature selection methods.
    
    This class provides methods to apply various feature selection
    techniques and compare their effectiveness.
    
    Attributes:
        config: FeatureSelectionConfig object with settings
        selection_results: Dictionary storing results from each method
        
    Example:
        >>> selector = FeatureSelector()
        >>> methods = selector.apply_all_methods(X, y)
        >>> print(selector.get_feature_ranking())
    """
    
    def __init__(self, config: Optional[FeatureSelectionConfig] = None):
        """
        Initialize the feature selector.
        
        Args:
            config: Feature selection configuration object
        """
        self.config = config or DEFAULT_FEATURE_SELECTION_CONFIG
        self.selection_results = {}
        self._fitted_selectors = {}
    
    def apply_variance_threshold(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        threshold: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Apply variance threshold feature selection.
        
        Removes features with variance below the threshold.
        
        Args:
            X: Feature matrix
            y: Target vector (not used but kept for consistent interface)
            threshold: Variance threshold (default from config)
            
        Returns:
            Dictionary with selector, transformed data, and selected features
        """
        if threshold is None:
            threshold = self.config.variance_threshold

        selector = VarianceThreshold(threshold=threshold)
        X_selected = selector.fit_transform(X)
        selected_features = X.columns[selector.get_support()].tolist()
        
        self._fitted_selectors['VarianceThreshold'] = selector
        
        return {
            'selector': selector,
            'X_selected': X_selected,
            'selected_features': selected_features,
            'n_features': len(selected_features),
            'method': 'VarianceThreshold'
        }
    
    def apply_select_k_best(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        k: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Apply SelectKBest feature selection using F-test.
        
        Selects the k highest scoring features based on univariate
        statistical tests.
        
        Args:
            X: Feature matrix
            y: Target vector
            k: Number of features to select (default from config)
            
        Returns:
            Dictionary with selector, transformed data, and selected features
        """
        if k is None:
            k = self.config.select_k_best_k
        k = min(k, X.shape[1])  # Ensure k doesn't exceed available features
        
        selector = SelectKBest(score_func=f_classif, k=k)
        X_selected = selector.fit_transform(X, y)
        selected_features = X.columns[selector.get_support()].tolist()
        
        # Store feature scores
        feature_scores = pd.DataFrame({
            'feature': X.columns,
            'score': selector.scores_,
            'pvalue': selector.pvalues_
        }).sort_values('score', ascending=False)
        
        self._fitted_selectors['SelectKBest'] = selector
        
        return {
            'selector': selector,
            'X_selected': X_selected,
            'selected_features': selected_features,
            'n_features': len(selected_features),
            'feature_scores': feature_scores,
            'method': 'SelectKBest'
        }
    
    def apply_rfe(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        n_features: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Apply Recursive Feature Elimination.
        
        Recursively removes features using a base estimator and
        selects the specified number of features.
        
        Args:
            X: Feature matrix
            y: Target vector
            n_features: Number of features to select (default from config)
            
        Returns:
            Dictionary with selector, transformed data, and selected features
        """
        if n_features is None:
            n_features = self.config.rfe_n_features
        n_features = min(n_features, X.shape[1])
        
        # Use Logistic Regression as base estimator
        estimator = LogisticRegression(
            random_state=42,
            max_iter=1000,
            solver='liblinear'
        )
        
        selector = RFE(
            estimator=estimator,
            n_features_to_select=n_features,
            step=self.config.rfe_step
        )
        X_selected = selector.fit_transform(X, y)
        selected_features = X.columns[selector.get_support()].tolist()
        
        # Store feature rankings
        feature_ranking = pd.DataFrame({
            'feature': X.columns,
            'ranking': selector.ranking_,
            'selected': selector.support_
        }).sort_values('ranking')
        
        self._fitted_selectors['RFE'] = selector
        
        return {
            'selector': selector,
            'X_selected': X_selected,
            'selected_features': selected_features,
            'n_features': len(selected_features),
            'feature_ranking': feature_ranking,
            'method': 'RFE'
        }
    
    def apply_l1_selection(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        C: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Apply L1-based (Lasso) feature selection.
        
        Uses L1 regularization to select features with non-zero
        coefficients.
        
        Args:
            X: Feature matrix
            y: Target vector
            C: Regularization parameter (default from config)
            
        Returns:
            Dictionary with selector, transformed data, and selected features
        """
        if C is None:
            C = self.config.l1_regularization_c

        # Use L1-regularized Logistic Regression
        estimator = LogisticRegression(
            penalty='l1',
            solver='liblinear',
            C=C,
            random_state=42,
            max_iter=1000
        )

        selector = SelectFromModel(estimator)
        X_selected = selector.fit_transform(X, y)
        selected_features = X.columns[selector.get_support()].tolist()

        # Coefficients are read from the estimator SelectFromModel already
        # fitted, so the reported importances match the selection exactly.
        coefficients = np.abs(selector.estimator_.coef_).max(axis=0)
        feature_importance = pd.DataFrame({
            'feature': X.columns,
            'coefficient': coefficients,
            'selected': selector.get_support()
        }).sort_values('coefficient', ascending=False)
        
        self._fitted_selectors['L1_Selection'] = selector
        
        return {
            'selector': selector,
            'X_selected': X_selected,
            'selected_features': selected_features,
            'n_features': len(selected_features),
            'feature_importance': feature_importance,
            'method': 'L1_Selection'
        }
    
    def apply_tree_selection(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        n_estimators: Optional[int] = None,
        threshold: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Apply tree-based feature selection.
        
        Uses ExtraTreesClassifier to rank features by importance
        and selects features above a threshold.
        
        Args:
            X: Feature matrix
            y: Target vector
            n_estimators: Number of trees (default from config)
            threshold: Selection threshold (default from config)
            
        Returns:
            Dictionary with selector, transformed data, and selected features
        """
        if n_estimators is None:
            n_estimators = self.config.tree_n_estimators
        if threshold is None:
            threshold = self.config.tree_threshold

        estimator = ExtraTreesClassifier(
            n_estimators=n_estimators,
            random_state=42
        )

        selector = SelectFromModel(estimator, threshold=threshold)
        X_selected = selector.fit_transform(X, y)
        selected_features = X.columns[selector.get_support()].tolist()

        # Importances come from the estimator SelectFromModel already fitted,
        # so the reported ranking matches the selection exactly.
        feature_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': selector.estimator_.feature_importances_,
            'selected': selector.get_support()
        }).sort_values('importance', ascending=False)
        
        self._fitted_selectors['Tree_Selection'] = selector
        
        return {
            'selector': selector,
            'X_selected': X_selected,
            'selected_features': selected_features,
            'n_features': len(selected_features),
            'feature_importance': feature_importance,
            'method': 'Tree_Selection'
        }
    
    def apply_all_methods(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        methods: Optional[List[str]] = None
    ) -> Dict[str, Dict[str, Any]]:
        """
        Apply all specified feature selection methods.
        
        Args:
            X: Feature matrix
            y: Target vector
            methods: List of method names to apply (default: all from config)
            
        Returns:
            Dictionary mapping method names to their results
        """
        if methods is None:
            methods = self.config.methods

        # Reset so a second call cannot leave stale results from a previous one.
        self.selection_results = {}

        method_functions = {
            'VarianceThreshold': self.apply_variance_threshold,
            'SelectKBest': self.apply_select_k_best,
            'RFE': self.apply_rfe,
            'L1_Selection': self.apply_l1_selection,
            'Tree_Selection': self.apply_tree_selection
        }
        
        for method_name in methods:
            if method_name in method_functions:
                print(f"Applying {method_name}...")
                self.selection_results[method_name] = method_functions[method_name](X, y)
        
        return self.selection_results
    
    def get_feature_ranking(
        self,
        method: str = 'Tree_Selection'
    ) -> pd.DataFrame:
        """
        Get feature importance ranking from a specific method.
        
        Args:
            method: Name of the feature selection method
            
        Returns:
            DataFrame with feature rankings
        """
        if method not in self.selection_results:
            raise ValueError(f"Method {method} not found in results")
        
        result = self.selection_results[method]
        
        if 'feature_importance' in result:
            return result['feature_importance']
        elif 'feature_ranking' in result:
            return result['feature_ranking']
        elif 'feature_scores' in result:
            return result['feature_scores']
        else:
            return pd.DataFrame({
                'feature': result['selected_features'],
                'selected': [True] * len(result['selected_features'])
            })
    
    def get_common_features(
        self,
        min_methods: int = 3
    ) -> List[str]:
        """
        Get features selected by at least min_methods methods.
        
        Args:
            min_methods: Minimum number of methods that must select a feature
            
        Returns:
            List of commonly selected features
        """
        if not self.selection_results:
            return []
        
        feature_counts = {}

        for result in self.selection_results.values():
            for feature in result['selected_features']:
                feature_counts[feature] = feature_counts.get(feature, 0) + 1
        
        common_features = [
            feature for feature, count in feature_counts.items()
            if count >= min_methods
        ]
        
        return common_features
    
    def get_summary(self) -> pd.DataFrame:
        """
        Get summary of all feature selection methods.
        
        Returns:
            DataFrame summarizing each method's results
        """
        if not self.selection_results:
            return pd.DataFrame()
        
        summary_data = []
        for method_name, result in self.selection_results.items():
            summary_data.append({
                'Method': method_name,
                'N_Features_Selected': result['n_features'],
                'Features': ', '.join(result['selected_features'][:5]) + 
                           ('...' if len(result['selected_features']) > 5 else '')
            })
        
        return pd.DataFrame(summary_data)
    
    def transform(
        self,
        X: pd.DataFrame,
        method: str
    ) -> np.ndarray:
        """
        Transform new data using a fitted selector.
        
        Args:
            X: Feature matrix to transform
            method: Name of the fitted method to use
            
        Returns:
            Transformed feature matrix
        """
        if method not in self._fitted_selectors:
            raise ValueError(f"Method {method} has not been fitted")
        
        return self._fitted_selectors[method].transform(X)


def compare_feature_selection_methods(
    X: pd.DataFrame,
    y: pd.Series,
    methods: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    Compare feature selection methods and return summary statistics.
    
    Args:
        X: Feature matrix
        y: Target vector
        methods: List of methods to compare (None for all)
        
    Returns:
        DataFrame with comparison results
    """
    selector = FeatureSelector()
    results = selector.apply_all_methods(X, y, methods)
    
    comparison_data = []
    
    for method, result in results.items():
        comparison_data.append({
            'Method': method,
            'N_Features': result['n_features'],
            'Feature_Reduction_%': (1 - result['n_features'] / X.shape[1]) * 100,
            'Top_Features': ', '.join(result['selected_features'][:3])
        })
    
    return pd.DataFrame(comparison_data).sort_values('N_Features')
