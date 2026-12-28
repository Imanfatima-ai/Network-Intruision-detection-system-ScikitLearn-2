
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_FILE = PROJECT_ROOT / "data" / "processed" / "train.parquet"
REPORTS_DIR = PROJECT_ROOT / "reports"


def analyze_web_attacks():

    print("=" * 65)
    print("WEB ATTACK FEATURE DISTRIBUTION ANALYSIS")
    print("=" * 65)

    df = pd.read_parquet(TRAIN_FILE)

    # Select the two classes
    target_classes = [
        "Web Attack \ufffd Brute Force",
        "Web Attack \ufffd XSS"
    ]

    web_df = df[df["Label"].isin(target_classes)].copy()

    if web_df.empty:
        raise ValueError(
            "No matching Web Attack classes found. "
            "Check the exact labels in the dataset."
        )

    print("\nSelected class counts:")
    print(web_df["Label"].value_counts().to_string())

    # Select numerical features
    numerical_features = (
        web_df.select_dtypes(include="number").columns.tolist()
    )

    # Calculate class-wise means
    means = web_df.groupby("Label")[numerical_features].mean().T

    # Calculate class-wise medians
    medians = web_df.groupby("Label")[numerical_features].median().T

    # Save reports
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    means.to_csv(
        REPORTS_DIR / "web_attack_feature_means.csv"
    )

    medians.to_csv(
        REPORTS_DIR / "web_attack_feature_medians.csv"
    )

    # Calculate absolute difference between class means
    if len(means.columns) == 2:

        comparison = pd.DataFrame({
            "Feature": means.index,
            "Mean_Difference": (
                means.iloc[:, 0] - means.iloc[:, 1]
            ).abs()
        })

        comparison = comparison.sort_values(
            "Mean_Difference",
            ascending=False
        )

        comparison.to_csv(
            REPORTS_DIR / "web_attack_feature_differences.csv",
            index=False
        )

        print("\nTop 15 features by absolute mean difference:")
        print(comparison.head(15).to_string(index=False))

    # Plot selected feature distributions
    selected_features = [
        "Flow Duration",
        "Flow Bytes/s",
        "Flow Packets/s",
        "Fwd Packet Length Mean",
        "Bwd Packet Length Mean"
    ]

    available_features = [
        feature for feature in selected_features
        if feature in web_df.columns
    ]

    for feature in available_features:

        plt.figure(figsize=(9, 5))

        for label in target_classes:

            values = web_df.loc[
                web_df["Label"] == label,
                feature
            ].dropna()

            plt.hist(
                values,
                bins=40,
                alpha=0.5,
                label=label
            )

        plt.title(f"{feature}: Brute Force vs XSS")
        plt.xlabel(feature)
        plt.ylabel("Frequency")
        plt.legend()
        plt.tight_layout()

        safe_name = (
            feature.lower()
            .replace(" ", "_")
            .replace("/", "_")
        )

        plt.savefig(
            REPORTS_DIR / f"web_attack_{safe_name}.png",
            dpi=200
        )

        plt.close()

    print("\nREPORTS SAVED:")
    print("web_attack_feature_means.csv")
    print("web_attack_feature_medians.csv")
    print("web_attack_feature_differences.csv")
    print("Individual feature distribution charts")

    print("\nWeb attack feature analysis completed.")


if __name__ == "__main__":
    analyze_web_attacks()
