
from pathlib import Path
import sys
import time

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = BASE_DIR / "src"

sys.path.insert(0, str(SRC_DIR))

from preprocessing.preprocessor import (
    CATEGORICAL_FEATURES,
    EXCLUDED_COLUMNS,
    create_preprocessor
)

# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

TRAIN_PATH = BASE_DIR / "data" / "processed" / "train.parquet"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "final_random_forest_pipeline.joblib"

RANDOM_STATE = 42

# --------------------------------------------------
# LOAD TRAINING DATA
# --------------------------------------------------

print("=" * 70)
print("FINAL RANDOM FOREST MODEL TRAINING")
print("=" * 70)

train_df = pd.read_parquet(TRAIN_PATH)

X_train = train_df.drop(
    columns=EXCLUDED_COLUMNS,
    errors="ignore"
)

y_train = train_df["Label"]

numerical_features = [
    column for column in X_train.columns
    if column not in CATEGORICAL_FEATURES
]

print(f"\nTraining records: {len(X_train)}")
print(f"Features: {X_train.shape[1]}")
print(f"Classes: {y_train.nunique()}")

# --------------------------------------------------
# CREATE PREPROCESSOR
# --------------------------------------------------

preprocessor = create_preprocessor(numerical_features)

# --------------------------------------------------
# CREATE TUNED RANDOM FOREST
# --------------------------------------------------

classifier = RandomForestClassifier(
    n_estimators=150,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=4,
    max_features=0.5,
    class_weight="balanced_subsample",
    random_state=RANDOM_STATE,
    n_jobs=-1
)

final_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", classifier)
])

# --------------------------------------------------
# TRAIN FINAL MODEL
# --------------------------------------------------

print("\nTraining final model using all training records...")

start_time = time.time()

final_pipeline.fit(X_train, y_train)

training_time = time.time() - start_time

# --------------------------------------------------
# SAVE MODEL
# --------------------------------------------------

joblib.dump(final_pipeline, MODEL_PATH)

print("\n" + "=" * 70)
print("FINAL MODEL TRAINING COMPLETED")
print("=" * 70)

print(f"\nTraining time: {training_time:.2f} seconds")
print(f"Model saved to: {MODEL_PATH}")
print(f"Model size: {MODEL_PATH.stat().st_size / (1024 * 1024):.2f} MB")

print("\nTraining classes learned:")
for class_name in final_pipeline.named_steps["classifier"].classes_:
    print(f"- {class_name}")

print("\nFINAL MODEL READY FOR EVALUATION")
print("=" * 70)
