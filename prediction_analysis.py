
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = PROJECT_ROOT / "reports" / "demo_traffic_predictions.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"


def analyze_predictions():

    print("=" * 65)
    print("NETWORK INTRUSION PREDICTION ANALYSIS")
    print("=" * 65)

    # 1. Check input file
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Prediction file not found: {INPUT_FILE}"
        )

    # 2. Load predictions
    df = pd.read_csv(INPUT_FILE)

    if df.empty:
        raise ValueError("Prediction file contains no records.")

    required_columns = [
        "Predicted_Label",
        "Max_Class_Probability"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    # 3. Validate probability values
    probabilities = pd.to_numeric(
        df["Max_Class_Probability"],
        errors="coerce"
    )

    if probabilities.isna().any():
        raise ValueError(
            "Invalid or missing probability values found."
        )

    if not probabilities.between(0, 1).all():
        raise ValueError(
            "Probability values must be between 0 and 1."
        )

    df["Max_Class_Probability"] = probabilities

    # 4. Calculate predicted class distribution
    class_summary = (
        df["Predicted_Label"]
        .value_counts()
        .rename_axis("Predicted_Class")
        .reset_index(name="Record_Count")
    )

    class_summary["Percentage"] = (
        class_summary["Record_Count"] / len(df) * 100
    )

    # 5. Calculate probability statistics
    probability_summary = (
        df.groupby("Predicted_Label")["Max_Class_Probability"]
        .agg(["mean", "min", "max"])
        .reset_index()
    )

    probability_summary.columns = [
        "Predicted_Class",
        "Average_Probability",
        "Minimum_Probability",
        "Maximum_Probability"
    ]

    # 6. Save reports
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    class_summary.to_csv(
        REPORTS_DIR / "prediction_class_distribution.csv",
        index=False
    )

    probability_summary.to_csv(
        REPORTS_DIR / "prediction_probability_summary.csv",
        index=False
    )

    # 7. Create class distribution chart
    plt.figure(figsize=(12, 6))

    plt.bar(
        class_summary["Predicted_Class"],
        class_summary["Record_Count"]
    )

    plt.title("Predicted Network Traffic Class Distribution")
    plt.xlabel("Predicted Traffic Class")
    plt.ylabel("Number of Records")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    plt.savefig(
        REPORTS_DIR / "prediction_class_distribution.png",
        dpi=300
    )

    plt.close()

    # 8. Display results
    print(f"\nTotal records analyzed: {len(df):,}")

    print("\nPREDICTED CLASS DISTRIBUTION")
    print(class_summary.to_string(index=False))

    print("\nPROBABILITY SUMMARY BY CLASS")
    print(probability_summary.to_string(index=False))

    print("\nOVERALL PROBABILITY STATISTICS")
    print(f"Average: {probabilities.mean():.4f}")
    print(f"Minimum: {probabilities.min():.4f}")
    print(f"Maximum: {probabilities.max():.4f}")

    print("\nREPORTS SAVED:")
    print("reports/prediction_class_distribution.csv")
    print("reports/prediction_probability_summary.csv")
    print("reports/prediction_class_distribution.png")

    print("\nPrediction analysis completed successfully.")


if __name__ == "__main__":
    analyze_predictions()
