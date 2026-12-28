
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_FILE = PROJECT_ROOT / "data" / "processed" / "train.parquet"
REPORTS_DIR = PROJECT_ROOT / "reports"


def analyze_class_imbalance():

    print("=" * 65)
    print("TRAINING DATA CLASS IMBALANCE ANALYSIS")
    print("=" * 65)

    # Load training data
    df = pd.read_parquet(TRAIN_FILE)

    if "Label" not in df.columns:
        raise ValueError("Label column not found.")

    # Calculate class counts
    counts = df["Label"].value_counts()

    summary = pd.DataFrame({
        "Class": counts.index,
        "Record_Count": counts.values
    })

    # Calculate percentages
    summary["Percentage"] = (
        summary["Record_Count"] / len(df) * 100
    )

    # Calculate imbalance ratio
    majority_count = summary["Record_Count"].max()

    summary["Imbalance_Ratio"] = (
        majority_count / summary["Record_Count"]
    ).round(2)

    # Sort from rarest to most frequent
    summary = summary.sort_values(
        "Record_Count",
        ascending=True
    )

    # Save CSV
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    summary.to_csv(
        REPORTS_DIR / "class_imbalance_report.csv",
        index=False
    )

    # Create visualization
    plt.figure(figsize=(12, 8))

    plt.barh(
        summary["Class"],
        summary["Record_Count"]
    )

    plt.xscale("log")
    plt.xlabel("Number of Training Records (log scale)")
    plt.ylabel("Traffic Class")
    plt.title("Training Dataset Class Imbalance")

    plt.tight_layout()

    plt.savefig(
        REPORTS_DIR / "class_imbalance_distribution.png",
        dpi=300
    )

    plt.close()

    # Display results
    print(f"\nTotal training records: {len(df):,}")
    print(f"Number of classes: {len(summary)}")

    print("\nCLASS DISTRIBUTION:")
    print(summary.to_string(index=False))

    print("\nREPORTS SAVED:")
    print("reports/class_imbalance_report.csv")
    print("reports/class_imbalance_distribution.png")


if __name__ == "__main__":
    analyze_class_imbalance()
