
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "stratified_sample.parquet"
)


# ============================================================
# 2. LOAD SAMPLE
# ============================================================

print("=" * 70)
print("PROJECT 2 - STRATIFIED SAMPLE VALIDATION")
print("=" * 70)

df = pd.read_parquet(DATA_PATH)

print("\nDATASET INFORMATION")
print("-" * 40)

print("Rows:", len(df))
print("Columns:", len(df.columns))
print("File size:", round(DATA_PATH.stat().st_size / (1024 * 1024), 2), "MB")


# ============================================================
# 3. CHECK TARGET LABEL
# ============================================================

print("\nTARGET LABEL VALIDATION")
print("-" * 40)

if "Label" not in df.columns:
    raise ValueError("Target column 'Label' is missing.")

print("Unique classes:", df["Label"].nunique())
print("Missing labels:", df["Label"].isna().sum())

print("\nClass distribution:")
print(df["Label"].value_counts())


# ============================================================
# 4. CHECK METADATA COLUMN
# ============================================================

print("\nMETADATA CHECK")
print("-" * 40)

if "_source_file" in df.columns:
    print("_source_file exists.")
    print("It will be excluded from model features.")
else:
    print("_source_file is not present.")


# ============================================================
# 5. CHECK MISSING VALUES
# ============================================================

print("\nMISSING VALUE CHECK")
print("-" * 40)

missing = df.isna().sum()
missing = missing[missing > 0].sort_values(ascending=False)

if missing.empty:
    print("No missing values found.")
else:
    print(missing)


# ============================================================
# 6. CHECK INFINITE VALUES
# ============================================================

print("\nINFINITE VALUE CHECK")
print("-" * 40)

numeric_df = df.select_dtypes(include=[np.number])

infinite_counts = np.isinf(numeric_df).sum()
infinite_counts = infinite_counts[infinite_counts > 0]

if infinite_counts.empty:
    print("No infinite values found.")
else:
    print(infinite_counts)


# ============================================================
# 7. CHECK DUPLICATES
# ============================================================

print("\nDUPLICATE CHECK")
print("-" * 40)

print("Duplicate records:", df.duplicated().sum())


# ============================================================
# 8. IDENTIFY FEATURE TYPES
# ============================================================

print("\nFEATURE TYPE IDENTIFICATION")
print("-" * 40)

excluded_columns = ["Label", "_source_file"]

feature_columns = [
    col for col in df.columns
    if col not in excluded_columns
]

# Protocol is a numerical code representing a protocol category.
categorical_features = ["Protocol"]

numerical_features = [
    col for col in feature_columns
    if col not in categorical_features
]

print("Total model features:", len(feature_columns))
print("Categorical features:", categorical_features)
print("Numerical features:", len(numerical_features))


# ============================================================
# 9. FINAL SUMMARY
# ============================================================

print("\nVALIDATION COMPLETED")
print("=" * 70)
