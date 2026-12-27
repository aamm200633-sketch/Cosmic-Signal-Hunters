
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_DIR / "outputs" / "results"
FIGURES_DIR = PROJECT_DIR / "outputs" / "figures"

# Load saved model results
results = pd.read_csv(RESULTS_DIR / "model_comparison.csv")

# Metrics required by the assignment
metrics = ["Accuracy", "Precision", "Recall", "F1-score"]

models = [
    "Logistic Regression",
    "Random Forest",
    "Support Vector Machine"
]

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

for ax, dataset_name in zip(axes, ["HTRU2", "MAGIC"]):

    subset = results[results["Dataset"] == dataset_name]
    x = np.arange(len(metrics))
    width = 0.24

    for i, model_name in enumerate(models):

        model_data = subset[subset["Model"] == model_name]

        values = [
            model_data.iloc[0][metric]
            for metric in metrics
        ]

        ax.bar(
            x + (i - 1) * width,
            values,
            width,
            label=model_name
        )

    ax.set_title(f"{dataset_name} Model Comparison")
    ax.set_ylabel("Score")
    ax.set_xlabel("Evaluation Metrics")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

plt.suptitle(
    "Machine Learning Models Performance Comparison",
    fontsize=14
)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "model_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Comparison figure saved successfully!")
