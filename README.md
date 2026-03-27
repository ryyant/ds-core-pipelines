# ML Pipeline

A clean, configurable machine learning pipeline built for learning. Covers the full workflow from data extraction to model evaluation.

## Pipeline Stages

```
Extract → EDA → Process → Train → Evaluate → Save
```

1. **Extract** — Load data from sklearn built-in datasets or CSV files.
2. **EDA** — Scale-aware exploratory analysis. Adapts based on feature count:
   - ≤10 features: distribution plots
   - 11–50 features: correlation heatmap + distributions
   - 50+ features: PCA, null heatmap, variance analysis
3. **Process** — Handle missing values, encode categoricals, drop correlated features, scale, and split into train/test.
4. **Train** — Train one or all models with optional hyperparameter tuning (GridSearchCV). Supported models:
   - Random Forest, Logistic Regression, SVM, KNN, XGBoost, LightGBM
5. **Evaluate** — Train vs test metrics, cross-validation, OOB score (Random Forest), overfitting detection.
6. **Save** — Best model saved to `models/` via joblib.

## Project Structure

```
├── run.sh                # Entry point — activates venv and runs pipeline
├── main.py               # Logging setup, config loading
├── config.yaml           # All pipeline settings
├── requirements.txt
└── src/
    ├── data_extractor.py # DataExtractor
    ├── data_processor.py # DataProcessor
    ├── eda_analyzer.py   # EDAAnalyzer
    ├── model_trainer.py  # ModelTrainer
    ├── model_evaluator.py# ModelEvaluator
    ├── model_store.py    # ModelStore
    ├── visualizer.py     # Visualizer
    └── pipeline.py       # Pipeline (orchestrator)
```

## Setup

```bash
git clone <repo-url> && cd ds-pipelines
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

For XGBoost support on macOS: `brew install libomp`

## Usage

```bash
./run.sh
```

This activates the virtual environment, runs the pipeline, and writes all output to `logs/run_<datetime>.log`. No output is printed to the terminal.

## Configuration

Edit `config.yaml` to control every aspect of the pipeline:

- **data** — Source (`sklearn` or `csv`), dataset name, test split size
- **processing** — Scaling method, missing value strategy, correlation threshold
- **model** — Algorithm choice, `compare_all` to run all models, `tune` for GridSearchCV
- **eda** — Enable/disable exploratory analysis
- **output** — Directories for saved models and plots

## Output

Each run generates:

- `logs/run_<datetime>.log` — Full pipeline log
- `plots/` — EDA and evaluation plots
- `models/` — Best model saved as `.joblib`
