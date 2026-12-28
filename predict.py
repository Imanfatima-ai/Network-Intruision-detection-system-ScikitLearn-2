
from pathlib import Path
import argparse

import joblib
import pandas as pd


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "final_random_forest_pipeline.joblib"
REPORTS_DIR = PROJECT_ROOT / "reports"


def predict_traffic(input_path, output_path=None):
    """Load network traffic from CSV and predict its class."""

    # 1. Check that the input file exists
    input_path = Path(input_path)

    if not input_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_path}")

    # 2. Check that the trained model exists
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Trained model not found: {MODEL_PATH}")

    # 3. Load the trained pipeline
    print("Loading trained model...")
    model = joblib.load(MODEL_PATH)

    # 4. Read the incoming traffic records
    print("Reading input CSV...")
    traffic = pd.read_csv(input_path)

    if traffic.empty:
        raise ValueError("The input CSV contains no records.")

    print(f"Records received: {len(traffic):,}")

    # 5. Get the feature names expected by the fitted preprocessor
    preprocessor = model.named_steps["preprocessor"]
    expected_features = list(preprocessor.feature_names_in_)

    # 6. Check whether required features are present
    missing_features = [
        feature for feature in expected_features
        if feature not in traffic.columns
    ]

    if missing_features:
        raise ValueError(
            "The input CSV is missing required features:\n"
            + "\n".join(missing_features)
        )

    # 7. Select only the features used during training.
    # Extra columns such as Label or _source_file are not model inputs.
    X = traffic[expected_features].copy()

    # 8. Make predictions
    print("Predicting traffic classes...")
    predictions = model.predict(X)

    # 9. Calculate the highest class probability for each record.
    # This is a model probability, not a guaranteed measure of certainty.
    probabilities = model.predict_proba(X)
    max_probabilities = probabilities.max(axis=1)

    # 10. Add results to a copy of the original input
    results = traffic.copy()
    results["Predicted_Label"] = predictions
    results["Max_Class_Probability"] = max_probabilities

    # 11. Decide where to save the results
    if output_path is None:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        output_path = (
            REPORTS_DIR /
            f"{input_path.stem}_predictions.csv"
        )
    else:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

    results.to_csv(output_path, index=False)

    # 12. Display a summary
    print("\n" + "=" * 60)
    print("NETWORK TRAFFIC PREDICTION COMPLETE")
    print("=" * 60)

    print(f"Total records: {len(results):,}")
    print(f"Predictions saved to: {output_path}")

    print("\nPredicted class counts:")
    print(results["Predicted_Label"].value_counts())

    print("\nFirst five predictions:")
    print(
        results[
            ["Predicted_Label", "Max_Class_Probability"]
        ].head()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Predict network intrusion classes from a CSV file."
    )

    parser.add_argument(
        "input",
        help="Path to the input CSV file."
    )

    parser.add_argument(
        "--output",
        help="Optional path for the predictions CSV."
    )

    args = parser.parse_args()

    predict_traffic(args.input, args.output)
