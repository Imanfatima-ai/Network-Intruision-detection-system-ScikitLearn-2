
from pathlib import Path

import pandas as pd

from preprocessor import (
    CATEGORICAL_FEATURES,
    EXCLUDED_COLUMNS,
    create_preprocessor
)


# ============================================================
# 1. LOAD TRAINING DATA
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

TRAIN_PATH = BASE_DIR / "data" / "processed" / "train.parquet"

train_df = pd.read_parquet(TRAIN_PATH)


# ============================================================
# 2. SEPARATE FEATURES AND TARGET
# ============================================================

y_train = train_df["Label"]

X_train = train_df.drop(
    columns=EXCLUDED_COLUMNS,
    errors="ignore"
)

numerical_features = [
    column
    for column in X_train.columns
    if column not in CATEGORICAL_FEATURES
]


# ============================================================
# 3. CREATE PREPROCESSOR
# ============================================================

preprocessor = create_preprocessor(numerical_features)


# ============================================================
# 4. DISPLAY CONFIGURATION
# ============================================================

print("=" * 65)
print("PREPROCESSING COMPONENT VERIFICATION")
print("=" * 65)

print("\nTraining records:", len(X_train))
print("Target classes:", y_train.nunique())

print("\nNumerical features:", len(numerical_features))
print("Categorical features:", CATEGORICAL_FEATURES)

print("\nPreprocessing configuration:")
print(preprocessor)

print("\nPreprocessor created successfully.")
print("It has NOT been fitted yet.")

print("=" * 65)
