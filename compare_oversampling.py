
import time

import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline as SklearnPipeline

from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline

import sys
from pathlib import Path

# Add the project root directory to Python's import path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.preprocessor import create_preprocessor

# --------------------------------------------------
# 1. Load training data
# --------------------------------------------------

print("=" * 65)
print("CONTROLLED OVERSAMPLING EXPERIMENT")
print("=" * 65)

train_path = "data/processed/train.parquet"

df = pd.read_parquet(train_path)

X = df.drop(columns=["Label", "_source_file"], errors="ignore")
y = df["Label"]

print("\nTraining shape:", df.shape)
print("Number of classes:", y.nunique())


# --------------------------------------------------
# 2. Identify numerical features
# --------------------------------------------------

numerical_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

print("Numerical features:", len(numerical_features))
print("Categorical features:", ["Protocol"])


# --------------------------------------------------
# 3. Configure cross-validation
# --------------------------------------------------

cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)


# --------------------------------------------------
# 4. Define the original Random Forest
# --------------------------------------------------

rf_parameters = {
    "n_estimators": 150,
    "min_samples_split": 2,
    "min_samples_leaf": 4,
    "max_features": 0.5,
    "max_depth": None,
    "class_weight": "balanced_subsample",
    "random_state": 42,
    "n_jobs": -1
}


# --------------------------------------------------
# 5. Build both pipelines
# --------------------------------------------------

# Pipeline A: Original approach
original_pipeline = SklearnPipeline(
    steps=[
        (
            "preprocessor",
            create_preprocessor(numerical_features)
        ),
        (
            "classifier",
            RandomForestClassifier(**rf_parameters)
        )
    ]
)


# Pipeline B: Targeted oversampling
#
# Oversampling happens inside each CV training fold.
# XSS is raised to approximately the Brute Force count
# within each fold.

xss_label = "Web Attack \ufffd XSS"

oversampling_pipeline = ImbPipeline(
    steps=[
        (
            "preprocessor",
            create_preprocessor(numerical_features)
        ),
        (
            "oversampler",
            RandomOverSampler(
                sampling_strategy={
                    xss_label: 784
                },
                random_state=42
            )
        ),
        (
            "classifier",
            RandomForestClassifier(**rf_parameters)
        )
    ]
)


# --------------------------------------------------
# 6. Evaluate both approaches
# --------------------------------------------------

experiments = {
    "Original Random Forest": original_pipeline,
    "Random Forest + XSS Oversampling": oversampling_pipeline
}

results = []

for experiment_name, pipeline in experiments.items():

    print("\n" + "-" * 65)
    print("Experiment:", experiment_name)
    print("-" * 65)

    start_time = time.time()

    scores = cross_validate(
        pipeline,
        X,
        y,
        cv=cv,
        scoring={
            "accuracy": "accuracy",
            "macro_f1": "f1_macro",
            "weighted_f1": "f1_weighted"
        },
        n_jobs=1,
        return_train_score=False
    )

    elapsed = time.time() - start_time

    result = {
        "Experiment": experiment_name,
        "Accuracy": scores["test_accuracy"].mean(),
        "Macro_F1": scores["test_macro_f1"].mean(),
        "Weighted_F1": scores["test_weighted_f1"].mean(),
        "Time_Seconds": elapsed
    }

    results.append(result)

    print(f"Accuracy:    {result['Accuracy']:.4f}")
    print(f"Macro F1:    {result['Macro_F1']:.4f}")
    print(f"Weighted F1: {result['Weighted_F1']:.4f}")
    print(f"Time:        {elapsed:.2f} seconds")


# --------------------------------------------------
# 7. Save comparison
# --------------------------------------------------

results_df = pd.DataFrame(results)

output_path = "reports/oversampling_comparison.csv"

results_df.to_csv(output_path, index=False)

print("\n" + "=" * 65)
print("FINAL COMPARISON")
print("=" * 65)

print(results_df.to_string(index=False))

print("\nResults saved to:", output_path)
