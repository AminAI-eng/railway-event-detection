"""
Visualization Module for Railway Event Detection Results.

This module provides publication-ready visualizations including:
- Performance heatmaps
- Feature selection impact analysis
- Algorithm comparison charts
- Statistical significance analysis
- Feature importance plots
"""

import os
from typing import Dict, Optional, Union

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Rectangle

from .config import VisualizationConfig, DEFAULT_VISUALIZATION_CONFIG


class ResultsVisualizer:
    """
    Generate publication-ready visualizations from analysis results.
    
    Attributes:
        summary_df: DataFrame with analysis results
        config: Visualization configuration
        colors: Color palette for plots
    """
    
    def __init__(
        self,
        results: Union[pd.DataFrame, str, Dict],
        config: Optional[VisualizationConfig] = None
    ):
        """
        Initialize the visualizer.
        
        Args:
            results: DataFrame, path to CSV, or results dictionary
            config: Visualization configuration
        """
        self.config = config or DEFAULT_VISUALIZATION_CONFIG
        
        if isinstance(results, pd.DataFrame):
            self.summary_df = results
        elif isinstance(results, str):
            self.summary_df = pd.read_csv(results)
        elif isinstance(results, dict):
            self.summary_df = self._dict_to_dataframe(results)
        else:
            raise ValueError("Results must be DataFrame, CSV path, or dict")
        
        self._setup_style()
        print(f"Loaded results: {len(self.summary_df)} experiments")
    
    def _setup_style(self):
        """Setup matplotlib style for publication-quality plots."""
        try:
            plt.style.use(self.config.style)
        except OSError:
            # Seaborn style names were renamed in matplotlib 3.6; fall back
            # rather than aborting figure generation over cosmetics.
            print(f"Style '{self.config.style}' unavailable, using default.")
            plt.style.use('default')
        self.colors = sns.color_palette(
            self.config.palette,
            self.config.n_colors
        )
        
        plt.rcParams.update({
            'font.size': self.config.font_size,
            'axes.titlesize': self.config.title_size,
            'axes.labelsize': self.config.label_size,
            'xtick.labelsize': self.config.tick_size,
            'ytick.labelsize': self.config.tick_size,
            'legend.fontsize': self.config.legend_size,
            'font.family': self.config.font_family
        })
    
    def _palette(self, n: int) -> list:
        """Return n colors, cycling the palette when more are needed.

        Slicing the palette directly returns fewer colors than requested once
        n exceeds its length, which matplotlib rejects as a length mismatch.
        """
        return [self.colors[i % len(self.colors)] for i in range(n)]

    def _dict_to_dataframe(self, results: Dict) -> pd.DataFrame:
        """Convert results dictionary to DataFrame."""
        data = []
        for fs_method, algorithms in results.items():
            for alg_name, result in algorithms.items():
                if 'error' not in result:
                    data.append({
                        'Feature_Selection': fs_method,
                        'Algorithm': alg_name,
                        'N_Features': result.get('n_features', 0),
                        'CV_Accuracy_Mean': result['evaluation']['cv_accuracy_mean'],
                        'CV_Accuracy_Std': result['evaluation']['cv_accuracy_std'],
                        'CV_F1_Mean': result['evaluation']['cv_f1_mean'],
                        'CV_Precision_Mean': result['evaluation']['cv_precision_mean'],
                        'CV_Recall_Mean': result['evaluation']['cv_recall_mean']
                    })
        return pd.DataFrame(data)
    
    def create_performance_heatmap(
        self,
        save_path: Optional[str] = None,
        highlight_best: bool = True
    ) -> plt.Figure:
        """Create performance heatmap: Algorithm vs Feature Selection Methods."""
        pivot_data = self.summary_df.pivot(
            index='Algorithm',
            columns='Feature_Selection',
            values='CV_Accuracy_Mean'
        )
        
        fig, ax = plt.subplots(figsize=self.config.heatmap_size)
        
        heatmap = sns.heatmap(
            pivot_data,
            annot=True,
            fmt='.4f',
            cmap=self.config.cmap_heatmap,
            center=pivot_data.mean().mean(),
            square=True,
            linewidths=0.5,
            cbar_kws={"shrink": 0.8, "label": "Cross-Validation Accuracy"},
            ax=ax
        )
        
        ax.set_title(
            'Cross-Validation Accuracy Heatmap\nAlgorithm Performance Across Feature Selection Methods',
            fontsize=self.config.title_size,
            fontweight='bold',
            pad=20
        )
        ax.set_xlabel('Feature Selection Methods', fontweight='bold')
        ax.set_ylabel('Machine Learning Algorithms', fontweight='bold')
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
        ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
        
        if highlight_best:
            best_idx = self.summary_df.loc[
                self.summary_df['CV_Accuracy_Mean'].idxmax()
            ]
            best_row = list(pivot_data.index).index(best_idx['Algorithm'])
            best_col = list(pivot_data.columns).index(best_idx['Feature_Selection'])
            
            rect = Rectangle(
                (best_col, best_row), 1, 1,
                linewidth=3, edgecolor='red', facecolor='none'
            )
            ax.add_patch(rect)
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=self.config.figure_dpi, bbox_inches='tight')
        
        return fig
    
    def create_feature_selection_impact(
        self,
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """Create feature selection impact analysis figure."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=self.config.feature_size)
        
        order = self.summary_df.groupby('Feature_Selection')[
            'CV_Accuracy_Mean'
        ].mean().sort_values(ascending=False).index
        
        sns.boxplot(
            data=self.summary_df,
            x='Feature_Selection',
            y='CV_Accuracy_Mean',
            order=order,
            ax=ax1
        )
        
        ax1.set_title('A) Accuracy Distribution by Feature Selection Method',
                      fontweight='bold')
        ax1.set_xlabel('Feature Selection Methods', fontweight='bold')
        ax1.set_ylabel('Cross-Validation Accuracy', fontweight='bold')
        ax1.tick_params(axis='x', rotation=45)
        
        overall_mean = self.summary_df['CV_Accuracy_Mean'].mean()
        ax1.axhline(
            y=overall_mean, color='red', linestyle='--', alpha=0.7,
            label=f'Overall Mean: {overall_mean:.4f}'
        )
        ax1.legend()
        
        feature_counts = self.summary_df.groupby('Feature_Selection')['N_Features'].first()
        accuracy_means = self.summary_df.groupby('Feature_Selection')['CV_Accuracy_Mean'].mean()
        
        ax2.scatter(
            feature_counts, accuracy_means,
            s=100, alpha=0.7, c=self._palette(len(feature_counts))
        )
        
        z = np.polyfit(feature_counts, accuracy_means, 1)
        p = np.poly1d(z)
        x_line = np.linspace(feature_counts.min(), feature_counts.max(), 100)
        ax2.plot(x_line, p(x_line), "r--", alpha=0.5, label=f'Trend: slope={z[0]:.4f}')
        
        for fs_method, n_features in feature_counts.items():
            ax2.annotate(fs_method, (n_features, accuracy_means[fs_method]), fontsize=9)
        
        ax2.set_title('B) Feature Count vs Average Accuracy', fontweight='bold')
        ax2.set_xlabel('Number of Selected Features', fontweight='bold')
        ax2.set_ylabel('Average Cross-Validation Accuracy', fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.suptitle('Feature Selection Methods Impact Analysis',
                    fontsize=self.config.title_size, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=self.config.figure_dpi, bbox_inches='tight')
        
        return fig
    
    def create_algorithm_comparison(
        self,
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """Create comprehensive algorithm comparison figure."""
        fig = plt.figure(figsize=self.config.comparison_size)
        
        alg_stats = self.summary_df.groupby('Algorithm').agg({
            'CV_Accuracy_Mean': ['mean', 'std'],
            'CV_F1_Mean': 'mean',
            'CV_Precision_Mean': 'mean',
            'CV_Recall_Mean': 'mean'
        }).round(4)
        
        alg_stats.columns = ['Accuracy_Mean', 'Accuracy_Std', 'F1_Mean', 
                            'Precision_Mean', 'Recall_Mean']
        alg_stats = alg_stats.sort_values('Accuracy_Mean', ascending=True)
        
        # A) Bar chart
        ax1 = fig.add_subplot(2, 2, 1)
        y_pos = np.arange(len(alg_stats))
        bars = ax1.barh(y_pos, alg_stats['Accuracy_Mean'],
                       xerr=alg_stats['Accuracy_Std'], capsize=3, alpha=0.7)
        
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(alg_stats.index)
        # Derive the lower bound from the data; a fixed 0.8 floor hides any
        # algorithm scoring below it.
        lower = (alg_stats['Accuracy_Mean'] - alg_stats['Accuracy_Std']).min()
        ax1.set_xlim(max(0.0, lower - 0.05),
                     min(1.02, alg_stats['Accuracy_Mean'].max() + 0.05))
        ax1.set_xlabel('Cross-Validation Accuracy', fontweight='bold')
        ax1.set_title('A) Algorithm Accuracy Comparison', fontweight='bold')
        ax1.grid(axis='x', alpha=0.3)
        
        mean_acc = alg_stats['Accuracy_Mean'].mean()
        for bar, (_, row) in zip(bars, alg_stats.iterrows()):
            bar.set_color('green' if row['Accuracy_Mean'] > mean_acc else 'orange')
            bar.set_alpha(0.7)
        
        # B) Radar chart
        ax2 = fig.add_subplot(2, 2, 2, projection='polar')
        top_5_algs = alg_stats.tail(5).index.tolist()
        metrics = ['Accuracy_Mean', 'F1_Mean', 'Precision_Mean', 'Recall_Mean']
        
        angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
        angles += angles[:1]
        
        for i, alg in enumerate(top_5_algs):
            values = alg_stats.loc[alg, metrics].tolist()
            values += values[:1]
            ax2.plot(angles, values, 'o-', linewidth=2, label=alg, alpha=0.7)
            ax2.fill(angles, values, alpha=0.1)
        
        ax2.set_xticks(angles[:-1])
        ax2.set_xticklabels(['Accuracy', 'F1-Score', 'Precision', 'Recall'])
        ax2.set_ylim(0, 1)
        ax2.set_title('B) Top 5 Algorithms - Multi-Metric', fontweight='bold', pad=20)
        ax2.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        
        # C) Performance vs Consistency
        ax3 = fig.add_subplot(2, 2, 3)
        ax3.scatter(alg_stats['Accuracy_Mean'], alg_stats['Accuracy_Std'],
                   s=100, alpha=0.7, c=self._palette(len(alg_stats)))
        
        for alg in alg_stats.index:
            x = alg_stats.loc[alg, 'Accuracy_Mean']
            y = alg_stats.loc[alg, 'Accuracy_Std']
            ax3.annotate(alg, (x, y), fontsize=9)
        
        ax3.set_xlabel('Mean Accuracy', fontweight='bold')
        ax3.set_ylabel('Accuracy Standard Deviation', fontweight='bold')
        ax3.set_title('C) Performance vs Consistency Trade-off', fontweight='bold')
        ax3.grid(True, alpha=0.3)
        ax3.axvline(x=mean_acc, color='red', linestyle='--', alpha=0.5)
        ax3.axhline(y=alg_stats['Accuracy_Std'].mean(), color='red', linestyle='--', alpha=0.5)
        
        # D) Rankings heatmap
        ax4 = fig.add_subplot(2, 2, 4)
        
        ranking_data = []
        for fs_method in self.summary_df['Feature_Selection'].unique():
            fs_data = self.summary_df[self.summary_df['Feature_Selection'] == fs_method]
            fs_data_sorted = fs_data.sort_values('CV_Accuracy_Mean', ascending=False)
            for rank, (_, row) in enumerate(fs_data_sorted.iterrows(), 1):
                ranking_data.append({
                    'Algorithm': row['Algorithm'],
                    'Feature_Selection': fs_method,
                    'Rank': rank
                })
        
        ranking_df = pd.DataFrame(ranking_data)
        ranking_pivot = ranking_df.pivot(index='Algorithm', columns='Feature_Selection', values='Rank')
        
        sns.heatmap(ranking_pivot, annot=True, fmt='d', cmap=self.config.cmap_ranking,
                   ax=ax4, cbar_kws={"label": "Rank (1=Best)"})
        ax4.set_title('D) Algorithm Rankings', fontweight='bold')
        ax4.set_xlabel('Feature Selection Methods', fontweight='bold')
        ax4.set_ylabel('Algorithms', fontweight='bold')
        
        plt.suptitle('Comprehensive Algorithm Performance Analysis',
                    fontsize=self.config.title_size, fontweight='bold', y=0.98)
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=self.config.figure_dpi, bbox_inches='tight')
        
        return fig
    
    def create_statistical_analysis(
        self,
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """Create statistical significance and stability analysis figure."""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=self.config.summary_size)
        
        # A) Confidence intervals
        top_10 = self.summary_df.nlargest(10, 'CV_Accuracy_Mean')
        
        for i, (_, row) in enumerate(top_10.iterrows()):
            mean_acc = row['CV_Accuracy_Mean']
            std_acc = row['CV_Accuracy_Std']
            ci_lower = mean_acc - 1.96 * std_acc
            ci_upper = mean_acc + 1.96 * std_acc
            ax1.barh(i, ci_upper - ci_lower, left=ci_lower, alpha=0.3,
                    color=self.colors[i % len(self.colors)])
            ax1.plot([mean_acc], [i], 'ko', markersize=8)
        
        ax1.set_yticks(range(len(top_10)))
        labels = [f"{r['Algorithm']}\n({r['Feature_Selection']})" for _, r in top_10.iterrows()]
        ax1.set_yticklabels(labels, fontsize=9)
        ax1.set_xlabel('Cross-Validation Accuracy', fontweight='bold')
        ax1.set_title('A) 95% Confidence Intervals - Top 10 Models', fontweight='bold')
        ax1.grid(axis='x', alpha=0.3)
        
        # B) Box plot comparison
        top_fs = self.summary_df.groupby('Feature_Selection')['CV_Accuracy_Mean'].mean().nlargest(5).index
        comparison_data = [
            self.summary_df[self.summary_df['Feature_Selection'] == m]['CV_Accuracy_Mean'].values
            for m in top_fs
        ]
        
        # The boxplot `labels` keyword was renamed in matplotlib 3.9; setting
        # the tick labels afterwards works across versions.
        bp = ax2.boxplot(comparison_data, patch_artist=True)
        ax2.set_xticklabels(list(top_fs))
        for patch, color in zip(bp['boxes'], self._palette(len(top_fs))):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)


        ax2.set_title('B) Distribution - Top 5 Feature Selection Methods', fontweight='bold')
        ax2.set_xlabel('Feature Selection Methods', fontweight='bold')
        ax2.set_ylabel('Cross-Validation Accuracy', fontweight='bold')
        ax2.tick_params(axis='x', rotation=45)
        ax2.grid(axis='y', alpha=0.3)
        
        # C) Effect size analysis
        no_fs = self.summary_df[self.summary_df['Feature_Selection'] == 'No_Feature_Selection']
        with_fs = self.summary_df[self.summary_df['Feature_Selection'] != 'No_Feature_Selection']
        
        if len(no_fs) > 0 and len(with_fs) > 0:
            no_fs_scores = no_fs['CV_Accuracy_Mean'].values
            with_fs_scores = with_fs['CV_Accuracy_Mean'].values
            
            pooled_std = np.sqrt(
                ((len(no_fs_scores) - 1) * np.var(no_fs_scores, ddof=1) +
                 (len(with_fs_scores) - 1) * np.var(with_fs_scores, ddof=1)) /
                (len(no_fs_scores) + len(with_fs_scores) - 2)
            )
            cohens_d = (np.mean(with_fs_scores) - np.mean(no_fs_scores)) / pooled_std
            
            ax3.violinplot([no_fs_scores, with_fs_scores], positions=[1, 2],
                           showmeans=True, showmedians=True)
            ax3.set_xticks([1, 2])
            ax3.set_xticklabels(['No Feature\nSelection', 'With Feature\nSelection'])
            ax3.set_ylabel('Cross-Validation Accuracy', fontweight='bold')

            # Cohen's conventional bands: <0.2 negligible, 0.2-0.5 small,
            # 0.5-0.8 medium, >=0.8 large.
            magnitude = abs(cohens_d)
            if magnitude < 0.2:
                effect = "Negligible"
            elif magnitude < 0.5:
                effect = "Small"
            elif magnitude < 0.8:
                effect = "Medium"
            else:
                effect = "Large"
            ax3.set_title(f"C) Effect Size Analysis\nCohen's d = {cohens_d:.3f} ({effect})",
                         fontweight='bold')
        else:
            ax3.text(0.5, 0.5, 'No comparison available', transform=ax3.transAxes,
                    ha='center', va='center')
            ax3.set_title('C) Effect Size Analysis', fontweight='bold')
        
        ax3.grid(axis='y', alpha=0.3)
        
        # D) Algorithm stability
        stability_data = []
        for alg in self.summary_df['Algorithm'].unique():
            alg_data = self.summary_df[self.summary_df['Algorithm'] == alg]
            if len(alg_data) > 1:
                stability_data.append({
                    'Algorithm': alg,
                    'Stability': alg_data['CV_Accuracy_Mean'].std(),
                    'Mean_Performance': alg_data['CV_Accuracy_Mean'].mean()
                })
        
        if stability_data:
            stability_df = pd.DataFrame(stability_data)
            ax4.scatter(stability_df['Mean_Performance'], stability_df['Stability'],
                       s=100, alpha=0.7, c=self._palette(len(stability_df)))
            
            for _, row in stability_df.iterrows():
                ax4.annotate(row['Algorithm'], (row['Mean_Performance'], row['Stability']),
                           fontsize=9)
            
            ax4.set_xlabel('Mean Performance', fontweight='bold')
            ax4.set_ylabel('Performance Variability (Std Dev)', fontweight='bold')
            ax4.set_title('D) Algorithm Stability Analysis', fontweight='bold')
            ax4.grid(True, alpha=0.3)
            
            ax4.axvline(x=stability_df['Mean_Performance'].mean(), color='red',
                       linestyle='--', alpha=0.5)
            ax4.axhline(y=stability_df['Stability'].mean(), color='red',
                       linestyle='--', alpha=0.5)
        
        plt.suptitle('Statistical Significance and Stability Analysis',
                    fontsize=self.config.title_size, fontweight='bold', y=0.98)
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=self.config.figure_dpi, bbox_inches='tight')
        
        return fig
    
    def create_summary_table(self, top_n: int = 15) -> pd.DataFrame:
        """Create comprehensive summary table."""
        summary = self.summary_df.nlargest(top_n, 'CV_Accuracy_Mean').copy()
        summary['Rank'] = range(1, len(summary) + 1)
        summary['CV_Accuracy'] = summary.apply(
            lambda x: f"{x['CV_Accuracy_Mean']:.4f} +/- {x['CV_Accuracy_Std']:.4f}", axis=1
        )
        
        result = summary[['Rank', 'Algorithm', 'Feature_Selection', 'N_Features',
                          'CV_Accuracy', 'CV_F1_Mean', 'CV_Precision_Mean',
                          'CV_Recall_Mean']].copy()
        result.columns = ['Rank', 'Algorithm', 'Feature Selection', 'Features',
                          'CV Accuracy', 'F1-Score', 'Precision', 'Recall']

        return result.round(4)
    
    def generate_all_figures(
        self,
        save_path: Optional[str] = None,
        show: bool = False,
        image_format: Optional[str] = None
    ) -> Dict[str, plt.Figure]:
        """Generate all figures for the paper.

        Args:
            save_path: Directory to write the figures into (created if needed)
            show: Display each figure interactively as it is produced
            image_format: File extension to save as ('png', 'pdf', 'svg');
                defaults to the visualization config's format

        Returns:
            Dictionary mapping figure names to matplotlib Figure objects
        """
        figures = {}
        ext = image_format or self.config.figure_format

        if save_path:
            os.makedirs(save_path, exist_ok=True)

        def _path(name: str) -> Optional[str]:
            return os.path.join(save_path, f'{name}.{ext}') if save_path else None

        print("Generating Figure 1: Performance Heatmap...")
        figures['heatmap'] = self.create_performance_heatmap(_path('fig1_heatmap'))
        if show:
            plt.show()

        print("Generating Figure 2: Feature Selection Impact...")
        figures['feature_impact'] = self.create_feature_selection_impact(
            _path('fig2_feature_impact')
        )
        if show:
            plt.show()

        print("Generating Figure 3: Algorithm Comparison...")
        figures['algorithm_comparison'] = self.create_algorithm_comparison(
            _path('fig3_algorithm_comparison')
        )
        if show:
            plt.show()

        print("Generating Figure 4: Statistical Analysis...")
        figures['statistical_analysis'] = self.create_statistical_analysis(
            _path('fig4_statistical_analysis')
        )
        if show:
            plt.show()

        print("\nSummary Table:")
        print("=" * 100)
        summary = self.create_summary_table()
        print(summary.to_string(index=False))
        
        print("\nAll figures generated successfully!")
        
        return figures
