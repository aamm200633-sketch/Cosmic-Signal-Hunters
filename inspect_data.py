
from pathlib import Path
import pandas as pd

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "raw"

# HTRU2 column names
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

# Load HTRU2
htru = pd.read_csv(
    DATA_DIR / "HTRU_2.csv",
    header=None,
    names=htru_columns
)

# Load MAGIC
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

# Inspect datasets
for name, df in [("HTRU2", htru), ("MAGIC", magic)]:
    print(f"\n{'=' * 40}")
    print(name)
    print("=" * 40)

    print("Shape:", df.shape)
    print("\nFirst 5 rows:")
    print(df.head())

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nClass distribution:")
    print(df["class"].value_counts())
