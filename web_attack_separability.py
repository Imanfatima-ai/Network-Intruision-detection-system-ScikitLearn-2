
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.impute import SimpleImputer


PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_FILE = PROJECT_ROOT / "data" / "processed" / "train.parquet"
REPORTS_DIR = PROJECT_ROOT / "reports"


def analyze_separability():

    print("=" * 65)
    print("WEB ATTACK FEATURE SEPARABILITY ANALYSIS")
    print("=" * 65)

    df = pd.read_parquet(TRAIN_FILE)

    brute_force = "Web Attack \ufffd Brute Force"
    xss = "Web Attack \ufffd XSS"

    selected = df[df["Label"].isin([brute_force, xss])].copy()

    # Brute Force = 1, XSS = 0
    y = (selected["Label"] == brute_force).astype(int)

    X = selected.drop(
        columns=["Label", "_source_file"],
        errors="ignore"
    )

    X = X.select_dtypes(include="number")

    # Replace infinite values with missing values
    X = X.replace([np.inf, -np.inf], np.nan)

    # Median imputation for this analysis only
    imputer = SimpleImputer(strategy="median")
    X_values = imputer.fit_transform(X)

    results = []

    for index, feature in enumerate(X.columns):

        values = X_values[:, index]

        # Constant features cannot distinguish the classes
        if np.unique(values).size < 2:
            continue

        auc = roc_auc_score(y, values)

        # AUC is made direction-independent
        separation_score = max(auc, 1 - auc)

        results.append({
            "Feature": feature,
            "ROC_AUC": auc,
            "Separation_Score": separation_score
        })

    result_df = pd.DataFrame(results)

    result_df = result_df.sort_values(
        "Separation_Score",
        ascending=False
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    output_file = (
        REPORTS_DIR / "web_attack_feature_separability.csv"
    )

    result_df.to_csv(output_file, index=False)

    print(f"\nRecords analyzed: {len(selected):,}")
    print(f"Numerical features analyzed: {len(result_df)}")

    print("\nTOP 20 MOST SEPARATING FEATURES:")
    print(result_df.head(20).to_string(index=False))

    print("\nREPORT SAVED:")
    print(output_file)

    print("\nAnalysis completed successfully.")


if __name__ == "__main__":
    analyze_separability()
