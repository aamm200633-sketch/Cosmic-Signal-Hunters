# Cosmic Signal Hunters

A Machine Learning classification project that compares three machine learning algorithms across two astronomy datasets.

## Project Overview

Cosmic Signal Hunters explores the use of Machine Learning to classify astronomical observations and distinguish between different types of signals.

The project uses two datasets:

- **HTRU2:** Classification of pulsar candidates (`1`) versus non-pulsar candidates (`0`).
- **MAGIC:** Classification of gamma-ray events (`g`, mapped to `1`) versus hadron events (`h`, mapped to `0`).

## Machine Learning Models

Three classification algorithms are implemented and compared:

1. Logistic Regression
2. Random Forest
3. Linear Support Vector Machine (LinearSVC)

The experimental workflow includes:

- Data inspection and exploratory data analysis (EDA).
- Data preprocessing and feature scaling.
- Stratified 80/20 train-test split.
- Hyperparameter tuning using GridSearchCV.
- 3-fold Stratified Cross-Validation.
- Model evaluation using Accuracy, Precision, Recall, F1-score, and ROC-AUC.
- Confusion matrices and performance comparison visualizations.

## Project Files

The repository contains the following project components:

| Files | Description |
|---|---|
| `eda.py` | Exploratory Data Analysis |
| `inspect_data.py` | Dataset inspection |
| `train_models.py` | Model training and hyperparameter tuning |
| `plot_results.py` | Results visualization |
| `HTRU 2.csv`, `HTRU 2.arff` | HTRU2 dataset files |
| `magic04.data`, `magic04.names` | MAGIC dataset files |
| `model_comparison.csv` | Model comparison metrics |
| `model_comparison.png` | Model comparison visualization |
| `*_confusion_matrix.png` | Confusion matrix plots |
| `*_report.txt` | Classification reports |
| `*_class_distribution.png` | Class distribution plots |
| `*_correlation.png` | Feature correlation plots |
| `*_feature_distributions.png` | Feature distribution plots |
| `*_descriptive_statistics.csv` | Descriptive statistics |
| `dataset_sources.md` | Dataset source information |
| `requirements.txt` | Python dependencies |

## Experimental Results

The following table summarizes the saved results included in the project.

| Dataset | Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| HTRU2 | Logistic Regression | 0.9707 | 0.7942 | 0.9177 | 0.8515 | 0.9723 |
| HTRU2 | Random Forest | 0.9777 | 0.8669 | 0.8933 | 0.8799 | 0.9698 |
| HTRU2 | Linear SVM | 0.9735 | 0.8157 | 0.9177 | 0.8637 | 0.9727 |
| MAGIC | Logistic Regression | 0.7805 | 0.8405 | 0.8163 | 0.8282 | 0.8337 |
| MAGIC | Random Forest | 0.8828 | 0.9011 | 0.9201 | 0.9105 | 0.9395 |
| MAGIC | Linear SVM | 0.7794 | 0.8346 | 0.8228 | 0.8287 | 0.8342 |

**Key Observation:** Random Forest achieved the highest accuracy and F1-score on both datasets among the evaluated models.

*Note: These values are the saved results supplied with the project, not results from a fresh execution.*

## Installation and Usage

### Requirements

- Python 3.10 or later
- Required Python packages listed in `requirements.txt`

### Setup

Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Run the Project

Execute the scripts in the following order:

```bash
python inspect_data.py
python eda.py
python train_models.py
python plot_results.py
```

Run the commands from the repository root directory.

## Important Notes

- The project is implemented using Python scripts; no Jupyter Notebook is included.
- `LinearSVC` uses `decision_function` scores for ROC-AUC evaluation.
- Trained model files are not included. Models are fitted when the training script is executed.
- Running the scripts again may produce slightly different results depending on the installed library versions.
- Dataset attribution and source information are documented in `dataset_sources.md`.

## Team Members and Contributions

### Abdullah Mahmoud Abdelsamee — Model Development

- Implemented Logistic Regression, Random Forest, and Linear SVM.
- Studied and explained the working principles of the selected algorithms.
- Defined model hyperparameters and parameter grids.
- Applied GridSearchCV and Cross-Validation.
- Trained models on both HTRU2 and MAGIC datasets.
- Compared model behavior and analyzed algorithm strengths and limitations.

### Abdullah Waleed Rabah — Data Preparation

- Researched and collected the HTRU2 and MAGIC datasets from the UCI Repository.
- Studied dataset features and target variables.
- Performed data loading and exploration.
- Examined class distributions.
- Prepared and preprocessed datasets for model training.
- Applied stratified Train/Test splitting and StandardScaler.
- Contributed to the Introduction, Datasets, and Data Preparation sections.

### Zahran Sayed — Evaluation and Analysis

- Evaluated models using Accuracy, Precision, Recall, and F1-score.
- Generated ROC curves and ROC-AUC evaluations.
- Created confusion matrices for the evaluated models.
- Compared model performance across both datasets.
- Generated result visualizations and comparison tables.
- Analyzed Random Forest performance.
- Contributed to limitations, future work, technical discussion, and conclusion.

## Acknowledgments

We acknowledge the UCI Machine Learning Repository for providing the datasets used in this project.

---

**Project:** Cosmic Signal Hunters  
**University:** Badr University in Assiut (BUA)  
**School:** Artificial Intelligence & Data Management
