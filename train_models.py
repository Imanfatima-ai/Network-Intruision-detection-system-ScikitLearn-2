
from pathlib import Path
import sys
import time

BASE_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = BASE_DIR / "src"

sys.path.insert(0, str(SRC_DIR))

import pandas as pd

from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from preprocessing.preprocessor import (
    CATEGORICAL_FEATURES,
    EXCLUDED_COLUMNS,
    create_preprocessor
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

TRAIN_PATH = BASE_DIR / "data" / "processed" / "train.parquet"
REPORT_DIR = BASE_DIR / "reports"

RANDOM_STATE = 42
CV_FOLDS = 3

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD TRAINING DATA
# ============================================================

print("=" * 70)
print("NETWORK INTRUSION DETECTION - MODEL COMPARISON")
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

print("\nTraining records:", len(X_train))
print("Features:", len(X_train.columns))
print("Classes:", y_train.nunique())


# ============================================================
# 3. DEFINE CLASSIFIERS
# ============================================================

models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    "Extra Trees": ExtraTreesClassifier(
        n_estimators=100,
        max_depth=20,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    "Logistic Regression": LogisticRegression(
        max_iter=300,
        class_weight="balanced",
        solver="lbfgs",
        random_state=RANDOM_STATE
    )
}


# ============================================================
# 4. CROSS-VALIDATION CONFIGURATION
# ============================================================

cv = StratifiedKFold(
    n_splits=CV_FOLDS,
    shuffle=True,
    random_state=RANDOM_STATE
)

scoring = {
    "accuracy": "accuracy",
    "macro_f1": "f1_macro",
    "weighted_f1": "f1_weighted"
}


# ============================================================
# 5. TRAIN AND EVALUATE MODELS
# ============================================================

results = []

for model_name, classifier in models.items():

    print("\n" + "=" * 70)
    print("MODEL:", model_name)
    print("=" * 70)

    preprocessor = create_preprocessor(numerical_features)

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ]
    )

    start_time = time.time()

    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        return_train_score=False,
        error_score="raise"
    )

    elapsed = time.time() - start_time

    result = {
        "Model": model_name,
        "Accuracy": scores["test_accuracy"].mean(),
        "Macro F1": scores["test_macro_f1"].mean(),
        "Weighted F1": scores["test_weighted_f1"].mean(),
        "Training Time (seconds)": elapsed
    }

    results.append(result)

    print("Accuracy:", round(result["Accuracy"], 4))
    print("Macro F1:", round(result["Macro F1"], 4))
    print("Weighted F1:", round(result["Weighted F1"], 4))
    print("Time:", round(elapsed, 2), "seconds")


# ============================================================
# 6. SAVE COMPARISON RESULTS
# ============================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Macro F1",
    ascending=False
)

output_path = REPORT_DIR / "model_comparison.csv"

results_df.to_csv(output_path, index=False)


# ============================================================
# 7. DISPLAY FINAL COMPARISON
# ============================================================

print("\n" + "=" * 70)
print("FINAL MODEL COMPARISON")
print("=" * 70)

print(results_df.to_string(index=False))

print("\nBest model by Macro F1:")
print(results_df.iloc[0]["Model"])

print("\nResults saved to:", output_path)

print("\nMODEL COMPARISON COMPLETED")
print("=" * 70)
