# Cosmic Signal Hunters

A machine-learning classification project that compares three classifiers across two astronomy datasets.

## Project Goal

The project trains and evaluates models on:

- **HTRU2:** classify pulsar candidates (`1`) versus non-pulsar / RFI-noise candidates (`0`).
- **MAGIC:** classify gamma events (`g`, mapped to `1`) versus hadron events (`h`, mapped to `0`).

The implementation is provided as Python scripts in `src/`; this project archive does not contain a Jupyter Notebook.

## Models and Method

The code evaluates Logistic Regression, Random Forest, and Linear Support Vector Machine (`LinearSVC`) on both datasets. It uses a stratified 80/20 train-test split (`random_state=42`), then `GridSearchCV` with 3-fold shuffled `StratifiedKFold` (`random_state=42`) and F1 scoring for parameter selection. StandardScaler is used in pipelines for Logistic Regression and LinearSVC. The model parameter grids are defined directly in `src/train_models.py`.

## Repository Layout

```text
Cosmic-Signal-Hunters/
├── data/
│   └── raw/                 # Original dataset files and descriptions
├── outputs/
│   ├── figures/             # EDA charts, confusion matrices, comparison plot
│   └── results/             # Saved metrics, reports, descriptive statistics
├── references/              # Dataset source and attribution notes
├── src/
│   ├── inspect_data.py      # Basic dataset inspection
│   ├── eda.py               # Exploratory analysis and figures
│   ├── train_models.py      # Model selection, training, evaluation
│   └── plot_results.py      # Model comparison visualization
└── requirements.txt
```

## Saved Results

The table below reproduces the values in `outputs/results/model_comparison.csv` (rounded to four decimal places).

| Dataset | Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| HTRU2 | Logistic Regression | 0.9707 | 0.7942 | 0.9177 | 0.8515 | 0.9723 |
| HTRU2 | Random Forest | 0.9777 | 0.8669 | 0.8933 | 0.8799 | 0.9698 |
| HTRU2 | Linear SVM | 0.9735 | 0.8157 | 0.9177 | 0.8637 | 0.9727 |
| MAGIC | Logistic Regression | 0.7805 | 0.8405 | 0.8163 | 0.8282 | 0.8337 |
| MAGIC | Random Forest | 0.8828 | 0.9011 | 0.9201 | 0.9105 | 0.9395 |
| MAGIC | Linear SVM | 0.7794 | 0.8346 | 0.8228 | 0.8287 | 0.8342 |

These are the saved outputs supplied with the project; they are not claimed to be results from a fresh rerun.

## Setup and Run (Windows PowerShell)

Run commands from the repository root. Python 3.10+ is recommended.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Run the scripts in order:

```powershell
python src/inspect_data.py
python src/eda.py
python src/train_models.py
python src/plot_results.py
```

The scripts read the input datasets from `data/raw/` and write generated files under `outputs/`. `train_models.py` performs grid search and writes the comparison CSV, classification reports, and confusion matrices.

## Notes

- The saved result tables and figures are included as outputs from the supplied project. Running the scripts again will regenerate outputs and may result in minor differences across library versions.
- `LinearSVC` uses `decision_function` scores for ROC-AUC; it does not provide probability estimates in this implementation.
- No trained model files are included; models are fitted when `src/train_models.py` runs.
- The original HTRU2 and MAGIC dataset descriptions are retained in `data/raw/`. See `references/dataset_sources.md` for attribution notes.

## Team

- Abdullah Mahmoud Abdelsamee
- Abdullah Waleed Rabah
- Zahran Sayed

Individual task assignments are not specified in the supplied project files.
