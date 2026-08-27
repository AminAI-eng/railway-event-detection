# Railway Infrastructure Event Detection using Machine Learning

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.treng.2025.100414-green.svg)](https://doi.org/10.1016/j.treng.2025.100414)

Machine learning framework for detecting critical events in railway infrastructure from vibration signals recorded by trackside accelerometers. This repository accompanies the paper:

> **Enhancing railway infrastructure monitoring with AI: A machine learning approach for event detection**
> Mohammad Adoul Amin, Taoufik Najeh, Naveen Venkatesh Sridharan, Abdelhamid Ghoul, Ramin Karim
> *Transportation Engineering* 23, 100414 (2026)
> DOI: [10.1016/j.treng.2025.100414](https://doi.org/10.1016/j.treng.2025.100414)

## Overview

The framework takes per-segment vibration features and runs a full benchmarking pipeline:

- **Feature selection**: five methods plus an unselected baseline
- **Model training**: thirteen classification algorithms with GridSearchCV hyperparameter optimisation
- **Evaluation**: five-fold stratified cross-validation on accuracy, precision, recall and F1
- **Cross-sensor validation**: transferability of a model trained on one accelerometer to the others
- **Visualisation**: publication-ready figures for the performance analysis

### Key results

- **98.89 % cross-validation accuracy** with MLPClassifier on the full 17-feature set
- **98.67 % accuracy** using only 8 features selected by RFE, a 47 % dimensionality reduction
- `crest_factor` and `kurtosis` emerge as the dominant discriminative features across all sensors

## Repository structure

```
railway-event-detection/
├── src/
│   ├── __init__.py
│   ├── config.py              # Feature, model, and visualisation configuration
│   ├── feature_selection.py   # Five feature selection methods
│   ├── models.py              # Training pipeline and cross-validation
│   ├── visualization.py       # Publication-ready figures
│   ├── sensor_analysis.py     # Cross-sensor comparison
│   └── main.py                # Command-line interface
├── notebooks/
│   └── 02_model_comparison.ipynb
├── data/
│   └── sample/                # Expected input format (no data files included)
├── tests/
│   └── test_basic.py
├── requirements.txt
├── requirements-dev.txt
├── setup.py
└── README.md
```

## Installation

```bash
git clone <repository-url>
cd railway-event-detection

python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

pip install -r requirements.txt
pip install -e .
```

## Usage

### Python API

```python
from src.models import VibrationAnalysisPipeline
from src.visualization import ResultsVisualizer

pipeline = VibrationAnalysisPipeline()
results = pipeline.run_analysis(
    file_paths=[
        'data/sensor_m1ai1.csv',
        'data/sensor_m1ai2.csv',
        'data/sensor_m1ai0.csv',
    ]
)
pipeline.print_summary()

visualizer = ResultsVisualizer(pipeline.summary_df)
visualizer.generate_all_figures(save_path='results/figures/', image_format='pdf')
```

### Command line

```bash
# Full analysis
python -m src.main --data-dir data/ --output-dir results/

# Reduced hyperparameter grids for a fast run
python -m src.main --data-dir data/ --output-dir results/ --quick

# Restrict to specific algorithms (use the config keys)
python -m src.main --data-dir data/ --algorithms MLPClassifier SVC RandomForest

# Cross-sensor comparison
python -m src.main --data-dir data/ --sensor-analysis

# Figures only, from a previously saved results CSV
python -m src.main --visualize-only --results-csv results/analysis_results.csv
```

## Data

**No experimental data is included in this repository.** The vibration recordings from the LTU switching and crossing test rig are available from the corresponding author on reasonable request. `data/sample/README.md` documents the expected input format so the pipeline can be run on equivalent data.

Each sensor CSV contains one row per one-second signal segment:

| Column | Type | Description |
|--------|------|-------------|
| `mean` | float | Mean amplitude |
| `std` | float | Standard deviation |
| `max` | float | Maximum amplitude |
| `min` | float | Minimum amplitude |
| `range` | float | Signal range (max - min) |
| `variance` | float | Signal variance |
| `skewness` | float | Signal skewness |
| `kurtosis` | float | Signal kurtosis |
| `rms` | float | Root mean square |
| `crest_factor` | float | Peak-to-RMS ratio |
| `zero_crossings` | int | Zero-crossing count |
| `dominant_freq` | float | Dominant frequency (Hz) |
| `spectral_energy` | float | Total spectral energy |
| `spectral_centroid` | float | Spectral centre of mass |
| `spectral_bandwidth` | float | Spectral bandwidth |
| `spectral_flatness` | float | Spectral flatness measure |
| `event` | int | Target label (0: no-event, 1: event) |

When several sensor files are combined, the source file is label-encoded into an additional `source_file_encoded` column, giving the 17 features reported in the paper.

## Methodology

### Features

Sixteen features are computed per one-second segment:

1. **Statistical**: mean, std, max, min, range, variance, skewness, kurtosis
2. **Amplitude**: RMS, crest factor
3. **Spectral**: dominant frequency, spectral energy, centroid, bandwidth, flatness
4. **Temporal**: zero crossings

### Feature selection

| Method | Description | Features selected |
|--------|-------------|-------------------|
| No selection | Full feature set | 17 |
| Variance Threshold | Removes low-variance features | 17 |
| SelectKBest | Univariate F-test | 10 |
| RFE | Recursive feature elimination | 8 |
| L1 Selection | Lasso regularisation | 9 |
| Tree Selection | ExtraTrees importance | 6 |

### Classification algorithms

| Family | Algorithms |
|--------|-----------|
| Tree-based | Random Forest, Extra Trees, Gradient Boosting, XGBoost, Decision Tree, AdaBoost |
| Linear | Logistic Regression, LDA, QDA |
| Instance-based | K-Nearest Neighbours |
| Kernel-based | Support Vector Classifier |
| Neural | Multi-Layer Perceptron |
| Probabilistic | Gaussian Naive Bayes |

Each algorithm is tuned with GridSearchCV under five-fold stratified cross-validation.

## Results

### Top configurations

| Rank | Algorithm | Feature selection | Features | CV accuracy |
|------|-----------|-------------------|----------|-------------|
| 1 | MLPClassifier | VarianceThreshold | 17 | 98.89 % |
| 2 | MLPClassifier | No selection | 17 | 98.89 % |
| 3 | MLPClassifier | RFE | 8 | 98.67 % |
| 4 | SVC | L1 Selection | 9 | 98.67 % |
| 5 | GradientBoosting | VarianceThreshold | 17 | 98.22 % |

### Cross-sensor validation

Accuracy of a model trained on the row sensor and tested on the column sensor:

| Train \ Test | m1ai1 | m1ai2 | m1ai0 |
|--------------|-------|-------|-------|
| m1ai1 | 1.000 | 0.907 | 0.913 |
| m1ai2 | 0.887 | 0.993 | 0.927 |
| m1ai0 | 0.920 | 0.953 | 1.000 |

## Figures

`ResultsVisualizer.generate_all_figures()` produces four figures:

1. **Performance heatmap** — algorithm against feature selection method
2. **Feature selection impact** — accuracy distribution and feature-count trade-off
3. **Algorithm comparison** — rankings, multi-metric radar chart, performance against consistency
4. **Statistical analysis** — confidence intervals, effect size, stability

## Testing

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
pytest tests/ --cov=src --cov-report=html
```

## Citation

```bibtex
@article{amin2026enhancing,
  title={Enhancing railway infrastructure monitoring with AI: A machine learning approach for event detection},
  author={Amin, Mohammad Adoul and Najeh, Taoufik and Sridharan, Naveen Venkatesh and Ghoul, Abdelhamid and Karim, Ramin},
  journal={Transportation Engineering},
  volume={23},
  pages={100414},
  year={2026},
  publisher={Elsevier},
  doi={10.1016/j.treng.2025.100414}
}
```

## License

MIT — see [LICENSE](LICENSE).

## Contact

Mohammad Adoul Amin — mohammed.amin.adoul@associated.ltu.se
Division of Operation and Maintenance Engineering, Luleå University of Technology, Sweden

## Acknowledgments

Measurements were carried out at the switching and crossing (S&C) test rig of the railway laboratory at Luleå University of Technology.
