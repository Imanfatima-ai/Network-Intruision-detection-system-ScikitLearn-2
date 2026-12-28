
from pathlib import Path
import sys
import time

import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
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
# CONFIGURATION
# --------------------------------------------------

TRAIN_PATH = BASE_DIR / "data" / "processed" / "train.parquet"
REPORT_DIR = BASE_DIR / "reports"

RANDOM_STATE = 42
CV_FOLDS = 3
N_ITER = 10

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# LOAD TRAINING DATA
# --------------------------------------------------

print("=" * 70)
print("RANDOM FOREST HYPERPARAMETER TUNING")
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
# BUILD PIPELINE
# --------------------------------------------------

preprocessor = create_preprocessor(numerical_features)

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        random_state=RANDOM_STATE,
        n_jobs=-1
    ))
])

# --------------------------------------------------
# HYPERPARAMETER SEARCH SPACE
# --------------------------------------------------

parameter_distributions = {
    "classifier__n_estimators": [100, 150, 200],
    "classifier__max_depth": [15, 20, 25, None],
    "classifier__min_samples_split": [2, 5, 10],
    "classifier__min_samples_leaf": [1, 2, 4],
    "classifier__max_features": ["sqrt", 0.5],
    "classifier__class_weight": [
        "balanced",
        "balanced_subsample"
    ]
}

# --------------------------------------------------
# CROSS VALIDATION
# --------------------------------------------------

cv = StratifiedKFold(
    n_splits=CV_FOLDS,
    shuffle=True,
    random_state=RANDOM_STATE
)

search = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=parameter_distributions,
    n_iter=N_ITER,
    scoring="f1_macro",
    cv=cv,
    random_state=RANDOM_STATE,
    n_jobs=1,
    verbose=2,
    return_train_score=False,
    error_score="raise"
)

# --------------------------------------------------
# RUN SEARCH
# --------------------------------------------------

print("\nStarting hyperparameter search...")
print(f"Configurations: {N_ITER}")
print(f"Cross-validation folds: {CV_FOLDS}")

start_time = time.time()

search.fit(X_train, y_train)

elapsed_time = time.time() - start_time

# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

print("\n" + "=" * 70)
print("BEST RANDOM FOREST CONFIGURATION")
print("=" * 70)

print("\nBest Macro F1:", round(search.best_score_, 4))

print("\nBest Parameters:")

for parameter, value in search.best_params_.items():
    print(f"{parameter}: {value}")

print(f"\nTotal tuning time: {elapsed_time:.2f} seconds")

# --------------------------------------------------
# SAVE SEARCH RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(search.cv_results_)

results_df = results_df.sort_values(
    by="rank_test_score"
)

results_path = REPORT_DIR / "random_forest_tuning_results.csv"

results_df.to_csv(results_path, index=False)

# Save best parameters separately
best_params_df = pd.DataFrame([
    {
        "Parameter": key,
        "Best Value": str(value)
    }
    for key, value in search.best_params_.items()
])

best_params_path = REPORT_DIR / "best_random_forest_parameters.csv"

best_params_df.to_csv(best_params_path, index=False)

print("\nResults saved:")
print(results_path)
print(best_params_path)

print("\nHYPERPARAMETER TUNING COMPLETED")
print("=" * 70)
