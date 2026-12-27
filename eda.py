
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Define project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "raw"
FIGURES_DIR = PROJECT_DIR / "outputs" / "figures"
RESULTS_DIR = PROJECT_DIR / "outputs" / "results"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# 2. Define column names
htru_columns = [
    "Profile_mean", "Profile_stdev",
    "Profile_skewness", "Profile_kurtosis",
    "DM_mean", "DM_stdev",
    "DM_skewness", "DM_kurtosis", "class"
]

magic_columns = [
    "fLength", "fWidth", "fSize", "fConc", "fConc1",
    "fAsym", "fM3Long", "fM3Trans", "fAlpha", "fDist",
    "class"
]

# 3. Load datasets
htru = pd.read_csv(
    DATA_DIR / "HTRU_2.csv",
    header=None,
    names=htru_columns
)

magic = pd.read_csv(
    DATA_DIR / "magic04.data",
    header=None,
    names=magic_columns
)

datasets = {
    "HTRU2": htru,
    "MAGIC": magic
}

# 4. Select features for distribution plots
selected_features = {
    "HTRU2": [
        "Profile_mean", "Profile_kurtosis",
        "DM_mean", "DM_kurtosis"
    ],
    "MAGIC": [
        "fLength", "fWidth", "fSize", "fAlpha"
    ]
}

# 5. Explore each dataset
for name, df in datasets.items():

    print(f"\n{'=' * 40}")
    print(f"EDA: {name}")
    print("=" * 40)

    # Descriptive statistics
    numeric_df = df.drop(columns=["class"])
    print("\nDescriptive Statistics:")
    print(numeric_df.describe().round(2))

    # Save descriptive statistics
    numeric_df.describe().to_csv(
        RESULTS_DIR / f"{name}_descriptive_statistics.csv"
    )

    # Class distribution
    plt.figure(figsize=(7, 5))
    sns.countplot(data=df, x="class")
    plt.title(f"{name} - Class Distribution")
    plt.xlabel("Class")
    plt.ylabel("Number of Records")
    plt.tight_layout()
    plt.savefig(
        FIGURES_DIR / f"{name}_class_distribution.png",
        dpi=150
    )
    plt.close()

    # Correlation heatmap
    plt.figure(figsize=(10, 8))
    correlation = numeric_df.corr()
    sns.heatmap(
        correlation,
        cmap="coolwarm",
        center=0,
        annot=True,
        fmt=".2f"
    )
    plt.title(f"{name} - Feature Correlation")
    plt.tight_layout()
    plt.savefig(
        FIGURES_DIR / f"{name}_correlation.png",
        dpi=150
    )
    plt.close()

    # Feature distributions
    features = selected_features[name]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    for feature, ax in zip(features, axes.flatten()):
        sns.histplot(
            data=df,
            x=feature,
            kde=True,
            ax=ax
        )
        ax.set_title(f"{feature} Distribution")

    fig.suptitle(f"{name} - Feature Distributions")
    fig.tight_layout()
    fig.savefig(
        FIGURES_DIR / f"{name}_feature_distributions.png",
        dpi=150
    )
    plt.close(fig)

print("\nEDA completed successfully!")
print("Figures saved in outputs/figures")
print("Statistics saved in outputs/results")
