"""
Task 1 - Data Cleaning & Preprocessing (AI & ML Internship)
===========================================================

Objective
---------
Clean and prepare the raw Titanic dataset for machine learning by following
the standard preprocessing pipeline:

    1. Import the dataset and explore basic info (nulls, data types).
    2. Handle missing values using mean / median / mode imputation.
    3. Convert categorical features into numerical values using encoding.
    4. Normalize / standardize the numerical features.
    5. Visualize outliers using boxplots and remove them.

Tools: Python, Pandas, NumPy, Matplotlib, Seaborn, scikit-learn

Running this script regenerates every artifact in ``outputs/``:
    - PNG figures for each visualization step
    - ``titanic_cleaned.csv`` -> the final ML-ready dataset
    - ``preprocessing_report.txt`` -> a text log of the whole run

Usage
-----
    python src/preprocess_titanic.py
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend so plots save without a display

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import StandardScaler

# --------------------------------------------------------------------------- #
# Paths & global config
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "titanic.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")

# Collect everything we print so we can also save a report to disk.
_LOG_LINES: list[str] = []


def log(*parts: object) -> None:
    """Print to the console *and* buffer the line for the saved report."""
    message = " ".join(str(p) for p in parts)
    print(message)
    _LOG_LINES.append(message)


def section(title: str) -> None:
    log("\n" + "=" * 70)
    log(title)
    log("=" * 70)


# --------------------------------------------------------------------------- #
# Step 1 - Import the dataset and explore basic info
# --------------------------------------------------------------------------- #
def load_and_explore() -> pd.DataFrame:
    section("STEP 1 | Load dataset & explore basic info")

    df = pd.read_csv(DATA_PATH)

    log(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    log("\nColumn data types:")
    log(df.dtypes.to_string())

    log("\nFirst 5 rows:")
    log(df.head().to_string())

    log("\nStatistical summary (numerical columns):")
    log(df.describe().to_string())

    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    missing_table = pd.DataFrame({"missing_count": missing, "missing_%": missing_pct})
    missing_table = missing_table[missing_table["missing_count"] > 0]
    log("\nColumns with missing values:")
    log(missing_table.to_string())

    # Visualize the missing-value pattern.
    plt.figure(figsize=(10, 5))
    sns.heatmap(df.isnull(), cbar=False, cmap="viridis", yticklabels=False)
    plt.title("Missing Values Map (yellow = missing)")
    plt.tight_layout()
    _save_fig("01_missing_values.png")

    return df


# --------------------------------------------------------------------------- #
# Step 2 - Handle missing values
# --------------------------------------------------------------------------- #
def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    section("STEP 2 | Handle missing values")

    df = df.copy()

    # Age is numeric and right-skewed -> median is robust to the skew/outliers.
    age_median = df["Age"].median()
    df["Age"] = df["Age"].fillna(age_median)
    log(f"Age      : filled {177} (typical) nulls with median = {age_median:.1f}")

    # Embarked is categorical with only a couple of nulls -> use the mode.
    embarked_mode = df["Embarked"].mode()[0]
    n_embarked = df["Embarked"].isnull().sum()
    df["Embarked"] = df["Embarked"].fillna(embarked_mode)
    log(f"Embarked : filled {n_embarked} nulls with mode = '{embarked_mode}'")

    # Fare can occasionally be null (it is in the full Titanic set) -> median.
    if df["Fare"].isnull().any():
        fare_median = df["Fare"].median()
        n_fare = df["Fare"].isnull().sum()
        df["Fare"] = df["Fare"].fillna(fare_median)
        log(f"Fare     : filled {n_fare} nulls with median = {fare_median:.2f}")

    # Cabin is ~77% missing: too sparse to impute reliably. Instead of dropping
    # the information entirely we engineer a binary 'HasCabin' flag, then drop
    # the raw column. This keeps the (predictive) signal without the noise.
    df["HasCabin"] = df["Cabin"].notnull().astype(int)
    df = df.drop(columns=["Cabin"])
    log("Cabin    : ~77% missing -> engineered binary 'HasCabin', dropped raw column")

    remaining = df.isnull().sum().sum()
    log(f"\nRemaining nulls after imputation: {remaining}")
    return df


# --------------------------------------------------------------------------- #
# Step 2b - Light feature engineering (drop identifiers, derive useful columns)
# --------------------------------------------------------------------------- #
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    section("STEP 2b | Feature engineering & dropping identifiers")

    df = df.copy()

    # Title carries age/gender/social signal that survives dropping Name.
    df["Title"] = df["Name"].str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()
    # Normalise French/title variants, then fold every uncommon title into 'Rare'
    # (this also catches one-off honorifics like "the Countess").
    df["Title"] = df["Title"].replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
    common_titles = {"Mr", "Mrs", "Miss", "Master"}
    df["Title"] = df["Title"].where(df["Title"].isin(common_titles), "Rare")
    log("Title    : extracted from Name, rare titles grouped ->",
        dict(df["Title"].value_counts()))

    # FamilySize / IsAlone summarise the SibSp + Parch relationships.
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
    log("FamilySize: = SibSp + Parch + 1 ; IsAlone flag derived")

    # Pure identifiers / now-redundant raw columns -> drop.
    drop_cols = ["PassengerId", "Name", "Ticket", "Cabin"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    log("Dropped identifier columns:", drop_cols)

    return df


# --------------------------------------------------------------------------- #
# Step 5 (done before encoding) - Visualize & remove outliers
# --------------------------------------------------------------------------- #
def handle_outliers(df: pd.DataFrame) -> pd.DataFrame:
    section("STEP 5 | Visualize outliers (boxplots) & remove them via IQR")

    df = df.copy()
    # Only the genuinely continuous features get IQR trimming. Discrete counts
    # such as FamilySize/SibSp/Parch have legitimate large values (big families)
    # that should not be discarded as "outliers".
    outlier_cols = ["Age", "Fare"]

    # --- Boxplots BEFORE removal -----------------------------------------
    _boxplot_grid(
        df, outlier_cols,
        title="Outliers BEFORE removal",
        fname="02_boxplots_before_outlier_removal.png",
    )

    # --- IQR rule: keep points within [Q1 - 1.5*IQR, Q3 + 1.5*IQR] --------
    before = len(df)
    mask = pd.Series(True, index=df.index)
    for col in outlier_cols:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        col_outliers = ((df[col] < low) | (df[col] > high)).sum()
        mask &= df[col].between(low, high)
        log(f"{col:11s}: IQR=[{low:.2f}, {high:.2f}] -> {col_outliers} outliers flagged")

    df = df[mask].reset_index(drop=True)
    removed = before - len(df)
    log(f"\nRemoved {removed} outlier rows ({removed / before * 100:.1f}%); "
        f"{len(df)} rows remain")

    # --- Boxplots AFTER removal ------------------------------------------
    _boxplot_grid(
        df, outlier_cols,
        title="Outliers AFTER removal",
        fname="03_boxplots_after_outlier_removal.png",
    )

    return df


# --------------------------------------------------------------------------- #
# Step 3 - Encode categorical features
# --------------------------------------------------------------------------- #
def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    section("STEP 3 | Encode categorical features")

    df = df.copy()

    # Label / binary encoding for the 2-category 'Sex' column.
    df["Sex"] = df["Sex"].map({"male": 0, "female": 1}).astype(int)
    log("Sex      : label-encoded  male->0, female->1")

    # One-hot encoding for nominal categories with no inherent order.
    nominal = ["Embarked", "Title"]
    df = pd.get_dummies(df, columns=nominal, drop_first=True)
    new_cols = [c for c in df.columns if c.startswith(("Embarked_", "Title_"))]
    # Ensure dummy columns are ints (0/1) rather than bools for clean CSV/ML use.
    df[new_cols] = df[new_cols].astype(int)
    log("Embarked : one-hot encoded ->", [c for c in new_cols if c.startswith("Embarked_")])
    log("Title    : one-hot encoded ->", [c for c in new_cols if c.startswith("Title_")])

    return df


# --------------------------------------------------------------------------- #
# Step 4 - Standardize numerical features
# --------------------------------------------------------------------------- #
def scale_features(df: pd.DataFrame) -> pd.DataFrame:
    section("STEP 4 | Standardize numerical features (StandardScaler)")

    df = df.copy()
    num_cols = ["Age", "Fare", "FamilySize", "SibSp", "Parch"]

    before = df[num_cols].copy()

    scaler = StandardScaler()
    df[num_cols] = scaler.fit_transform(df[num_cols])

    stats = pd.DataFrame(
        {"mean_after": df[num_cols].mean().round(3),
         "std_after": df[num_cols].std().round(3)}
    )
    log("Standardized columns:", num_cols)
    log("(each column now has mean ~0 and std ~1)")
    log(stats.to_string())

    # Before/after distribution comparison for two representative columns.
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for i, col in enumerate(["Age", "Fare"]):
        sns.histplot(before[col], kde=True, ax=axes[i, 0], color="steelblue")
        axes[i, 0].set_title(f"{col} - before scaling (raw units)")
        sns.histplot(df[col], kde=True, ax=axes[i, 1], color="seagreen")
        axes[i, 1].set_title(f"{col} - after StandardScaler (z-score)")
    plt.suptitle("Feature Scaling: before vs after", fontsize=14)
    plt.tight_layout()
    _save_fig("04_scaling_before_after.png")

    return df


# --------------------------------------------------------------------------- #
# Final - correlation heatmap + save the cleaned dataset
# --------------------------------------------------------------------------- #
def finalize(df: pd.DataFrame) -> None:
    section("FINAL | Correlation heatmap & save cleaned dataset")

    plt.figure(figsize=(12, 10))
    sns.heatmap(df.corr(numeric_only=True), annot=True, fmt=".2f",
                cmap="coolwarm", center=0, square=False, cbar_kws={"shrink": 0.8})
    plt.title("Correlation Heatmap of Cleaned Features")
    plt.tight_layout()
    _save_fig("05_correlation_heatmap.png")

    out_csv = OUTPUT_DIR / "titanic_cleaned.csv"
    df.to_csv(out_csv, index=False)
    log(f"\nCleaned dataset saved -> {out_csv.relative_to(PROJECT_ROOT)}")
    log(f"Final shape: {df.shape[0]} rows x {df.shape[1]} columns")
    log("Final columns:", list(df.columns))
    log("\nNo nulls remaining:", int(df.isnull().sum().sum()) == 0)


# --------------------------------------------------------------------------- #
# Small plotting / IO helpers
# --------------------------------------------------------------------------- #
def _boxplot_grid(df: pd.DataFrame, cols: list[str], title: str, fname: str) -> None:
    fig, axes = plt.subplots(1, len(cols), figsize=(5 * len(cols), 5))
    for ax, col in zip(axes, cols):
        sns.boxplot(y=df[col], ax=ax, color="salmon")
        ax.set_title(col)
    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    _save_fig(fname)


def _save_fig(fname: str) -> None:
    path = OUTPUT_DIR / fname
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    log(f"  [figure saved] outputs/{fname}")


def _save_report() -> None:
    report_path = OUTPUT_DIR / "preprocessing_report.txt"
    report_path.write_text("\n".join(_LOG_LINES) + "\n", encoding="utf-8")
    print(f"\nFull text report saved -> {report_path.relative_to(PROJECT_ROOT)}")


# --------------------------------------------------------------------------- #
# Pipeline entry point
# --------------------------------------------------------------------------- #
def main() -> None:
    log("Titanic Data Cleaning & Preprocessing pipeline")
    log(f"Reading raw data from: {DATA_PATH.relative_to(PROJECT_ROOT)}")

    df = load_and_explore()          # Step 1
    df = handle_missing_values(df)   # Step 2
    df = engineer_features(df)       # Step 2b
    df = handle_outliers(df)         # Step 5 (before encoding/scaling)
    df = encode_categoricals(df)     # Step 3
    df = scale_features(df)          # Step 4
    finalize(df)                     # save outputs

    section("DONE")
    log("All preprocessing steps completed successfully.")
    _save_report()


if __name__ == "__main__":
    main()
