"""
Main entry point for Railway Event Detection analysis.

This script provides a command-line interface for running the complete
analysis pipeline, including model training, evaluation, and visualization.

Usage:
    python -m src.main --data-dir data/ --output-dir results/
    python -m src.main --data-dir data/ --quick  # Fast mode
    python -m src.main --visualize-only --results-csv results.csv
"""

import argparse
import os
import glob
import sys
from datetime import datetime


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Railway Event Detection ML Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run full analysis
  python -m src.main --data-dir data/ --output-dir results/
  
  # Quick analysis with reduced hyperparameters
  python -m src.main --data-dir data/ --output-dir results/ --quick
  
  # Specify algorithms
  python -m src.main --data-dir data/ --algorithms MLPClassifier SVC RandomForest

  # Generate visualizations from existing results
  python -m src.main --visualize-only --results-csv results/analysis.csv
  
  # Run sensor comparison analysis
  python -m src.main --data-dir data/ --sensor-analysis
        """
    )
    
    # Data options
    parser.add_argument(
        '--data-dir', type=str,
        help='Directory containing data files (CSV format)'
    )
    parser.add_argument(
        '--output-dir', type=str, default='results',
        help='Directory for output files (default: results/)'
    )
    
    # Analysis options
    parser.add_argument(
        '--quick', action='store_true',
        help='Use reduced hyperparameter grids for faster execution'
    )
    parser.add_argument(
        '--algorithms', nargs='+', type=str,
        help='Specific algorithms to evaluate, by their config key '
             '(e.g. MLPClassifier SVC RandomForest). Default: all'
    )
    parser.add_argument(
        '--feature-selection', nargs='+', type=str,
        help='Specific feature selection methods (default: all)'
    )
    
    # Visualization options
    parser.add_argument(
        '--visualize-only', action='store_true',
        help='Only generate visualizations from existing results'
    )
    parser.add_argument(
        '--results-csv', type=str,
        help='Path to existing results CSV for visualization'
    )
    parser.add_argument(
        '--no-show', action='store_true',
        help='Do not display figures (just save them)'
    )
    
    # Sensor analysis
    parser.add_argument(
        '--sensor-analysis', action='store_true',
        help='Run sensor comparison analysis'
    )
    
    # General options
    parser.add_argument(
        '--quiet', action='store_true',
        help='Suppress progress messages (they are printed by default)'
    )
    
    return parser.parse_args()


def run_full_analysis(args):
    """Run the full ML analysis pipeline."""
    from .models import VibrationAnalysisPipeline
    from .visualization import ResultsVisualizer
    
    # Find data files
    file_paths = glob.glob(os.path.join(args.data_dir, '*.csv'))
    
    if not file_paths:
        print(f"Error: No CSV files found in {args.data_dir}")
        sys.exit(1)
    
    print(f"Found {len(file_paths)} data files")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Initialize pipeline
    verbose = not args.quiet
    pipeline = VibrationAnalysisPipeline(
        use_quick_configs=args.quick,
        verbose=verbose
    )
    
    # Run analysis
    results = pipeline.run_analysis(
        file_paths=file_paths,
        algorithms=args.algorithms,
        feature_selection_methods=args.feature_selection
    )
    
    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_path = os.path.join(args.output_dir, f'analysis_results_{timestamp}.csv')
    pipeline.save_results(results_path, include_timestamp=False)
    
    # Print summary
    pipeline.print_summary()
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    figures_dir = os.path.join(args.output_dir, 'figures')
    os.makedirs(figures_dir, exist_ok=True)
    
    visualizer = ResultsVisualizer(pipeline.summary_df)
    visualizer.generate_all_figures(
        save_path=figures_dir,
        show=not args.no_show
    )
    
    print(f"\nResults saved to: {args.output_dir}")
    print(f"Figures saved to: {figures_dir}")
    
    return pipeline, results


def run_visualization_only(args):
    """Generate visualizations from existing results."""
    from .visualization import ResultsVisualizer
    
    if not args.results_csv:
        print("Error: --results-csv is required for --visualize-only mode")
        sys.exit(1)
    
    if not os.path.exists(args.results_csv):
        print(f"Error: Results file not found: {args.results_csv}")
        sys.exit(1)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    figures_dir = os.path.join(args.output_dir, 'figures')
    os.makedirs(figures_dir, exist_ok=True)
    
    # Load and visualize
    visualizer = ResultsVisualizer(args.results_csv)
    visualizer.generate_all_figures(
        save_path=figures_dir,
        show=not args.no_show
    )
    
    print(f"\nFigures saved to: {figures_dir}")
    
    return visualizer


def run_sensor_analysis(args):
    """Run sensor comparison analysis."""
    from .sensor_analysis import SensorComparisonAnalysis
    
    # Find data files
    file_paths = glob.glob(os.path.join(args.data_dir, '*.csv'))
    
    if not file_paths:
        print(f"Error: No CSV files found in {args.data_dir}")
        sys.exit(1)
    
    print(f"Found {len(file_paths)} data files for sensor analysis")
    
    # Create output directory
    sensor_output = os.path.join(args.output_dir, 'sensor_analysis')
    os.makedirs(sensor_output, exist_ok=True)
    
    # Run analysis
    verbose = not args.quiet
    analyzer = SensorComparisonAnalysis(verbose=verbose)
    results = analyzer.run_complete_analysis(file_paths, sensor_output)
    
    print(f"\nSensor analysis results saved to: {sensor_output}")
    
    return analyzer, results


def main():
    """Main entry point."""
    args = parse_args()
    
    print("=" * 70)
    print("Railway Event Detection - Machine Learning Pipeline")
    print("=" * 70)
    
    if args.visualize_only:
        print("\nMode: Visualization Only")
        run_visualization_only(args)
    
    elif args.sensor_analysis:
        print("\nMode: Sensor Comparison Analysis")
        if not args.data_dir:
            print("Error: --data-dir is required for sensor analysis")
            sys.exit(1)
        run_sensor_analysis(args)
    
    else:
        print("\nMode: Full Analysis Pipeline")
        if not args.data_dir:
            print("Error: --data-dir is required for full analysis")
            sys.exit(1)
        run_full_analysis(args)
    
    print("\n" + "=" * 70)
    print("Analysis completed successfully!")
    print("=" * 70)


if __name__ == '__main__':
    main()
