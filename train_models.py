
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    ConfusionMatrixDisplay,
    classification_report
)


# 1. Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "raw"
RESULTS_DIR = PROJECT_DIR / "outputs" / "results"
FIGURES_DIR = PROJECT_DIR / "outputs" / "figures"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# 2. Load HTRU2 dataset
htru_columns = [
    "Profile_mean",
    "Profile_stdev",
    "Profile_skewness",
    "Profile_kurtosis",
    "DM_mean",
    "DM_stdev",
    "DM_skewness",
    "DM_kurtosis",
    "class"
]

htru = pd.read_csv(
    DATA_DIR / "HTRU_2.csv",
    header=None,
    names=htru_columns
)


# 3. Load MAGIC dataset
magic_columns = [
    "fLength", "fWidth", "fSize", "fConc", "fConc1",
    "fAsym", "fM3Long", "fM3Trans", "fAlpha", "fDist",
    "class"
]

magic = pd.read_csv(
    DATA_DIR / "magic04.data",
    header=None,
    names=magic_columns
)

# Convert class labels:
# g = gamma signal (1)
# h = hadron background (0)
magic["class"] = magic["class"].map({"g": 1, "h": 0})


# 4. Prepare datasets
datasets = {
    "HTRU2": htru,
    "MAGIC": magic
}


# 5. Define the three machine learning models
models = {
    "Logistic Regression": {
        "pipeline": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                class_weight="balanced",
                max_iter=2000,
                random_state=42
            ))
        ]),
        "params": {
            "model__C": [0.1, 1, 10]
        }
    },

    "Random Forest": {
        "pipeline": Pipeline([
            ("model", RandomForestClassifier(
                class_weight="balanced",
                random_state=42,
                n_jobs=-1
            ))
        ]),
        "params": {
            "model__n_estimators": [100, 200],
            "model__max_depth": [None, 10, 20],
            "model__min_samples_split": [2, 5]
        }
    },

    "Support Vector Machine": {
        "pipeline": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LinearSVC(
                class_weight="balanced",
                max_iter=10000,
                random_state=42
            ))
        ]),
        "params": {
            "model__C": [0.1, 1, 10]
        }
    }
}


# 6. Cross-validation setup
cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

all_results = []


# 7. Train and evaluate each model on each dataset
for dataset_name, df in datasets.items():

    print("\n" + "=" * 60)
    print(f"DATASET: {dataset_name}")
    print("=" * 60)

    X = df.drop(columns=["class"])
    y = df["class"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))

    for model_name, model_info in models.items():

        print(f"\nTraining: {model_name}")

        search = GridSearchCV(
            estimator=model_info["pipeline"],
            param_grid=model_info["params"],
            scoring="f1",
            cv=cv,
            n_jobs=-1,
            refit=True
        )

        search.fit(X_train, y_train)

        best_model = search.best_estimator_

        # Predictions on unseen test data
        y_pred = best_model.predict(X_test)

        # Calculate evaluation metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(
            y_test, y_pred, zero_division=0
        )
        recall = recall_score(
            y_test, y_pred, zero_division=0
        )
        f1 = f1_score(
            y_test, y_pred, zero_division=0
        )

        # LinearSVC provides decision scores for ROC-AUC
        
        # Calculate scores for ROC-AUC
        if hasattr(best_model, "predict_proba"):
            y_scores = best_model.predict_proba(X_test)[:, 1]
        else:
            y_scores = best_model.decision_function(X_test)

        roc_auc = roc_auc_score(y_test, y_scores)

        # Save results
        all_results.append({
            "Dataset": dataset_name,
            "Model": model_name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1-score": f1,
            "ROC-AUC": roc_auc,
            "Best Parameters": str(search.best_params_)
        })


        # Save confusion matrix
        display = ConfusionMatrixDisplay.from_predictions(
            y_test,
            y_pred,
            display_labels=["Class 0", "Class 1"],
            cmap="Blues"
        )

        display.ax_.set_title(
            f"{dataset_name} - {model_name}"
        )

        safe_model_name = model_name.replace(" ", "_")

        plt.tight_layout()
        plt.savefig(
            FIGURES_DIR /
            f"{dataset_name}_{safe_model_name}_confusion_matrix.png",
            dpi=300
        )
        plt.close()

        # Save detailed classification report
        report = classification_report(
            y_test,
            y_pred,
            zero_division=0
        )

        report_path = (
            RESULTS_DIR /
            f"{dataset_name}_{safe_model_name}_report.txt"
        )

        with open(report_path, "w", encoding="utf-8") as file:
            file.write(f"Dataset: {dataset_name}\n")
            file.write(f"Model: {model_name}\n")
            file.write(f"Best parameters: {search.best_params_}\n\n")
            file.write(report)

        print("Best parameters:", search.best_params_)
        print(f"Accuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1-score:  {f1:.4f}")
        print(f"ROC-AUC:   {roc_auc:.4f}")


# 8. Save the final comparison table
results_df = pd.DataFrame(all_results)

results_df.to_csv(
    RESULTS_DIR / "model_comparison.csv",
    index=False
)

print("\n" + "=" * 60)
print("FINAL MODEL COMPARISON")
print("=" * 60)

print(
    results_df[
        ["Dataset", "Model", "Accuracy", "Precision",
         "Recall", "F1-score", "ROC-AUC"]
    ].round(4).to_string(index=False)
)

print("\nTraining and evaluation completed successfully!")
print("Results saved in:", RESULTS_DIR)
print("Confusion matrices saved in:", FIGURES_DIR)
