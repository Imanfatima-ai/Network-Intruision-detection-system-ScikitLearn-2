
from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt

# --------------------------------------------------
# PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = BASE_DIR / "models" / "final_random_forest_pipeline.joblib"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

print("=" * 70)
print("RANDOM FOREST FEATURE IMPORTANCE ANALYSIS")
print("=" * 70)

print("\nLoading trained model...")

pipeline = joblib.load(MODEL_PATH)

print("Model loaded successfully.")

# --------------------------------------------------
# EXTRACT FEATURE IMPORTANCE
# --------------------------------------------------

preprocessor = pipeline.named_steps["preprocessor"]
classifier = pipeline.named_steps["classifier"]

feature_names = preprocessor.get_feature_names_out()
importance_values = classifier.feature_importances_

if len(feature_names) != len(importance_values):
    raise ValueError("Feature names and importance values do not match.")

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance_values
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
).reset_index(drop=True)

# --------------------------------------------------
# DISPLAY TOP 20 FEATURES
# --------------------------------------------------

print("\n" + "=" * 70)
print("TOP 20 MOST IMPORTANT FEATURES")
print("=" * 70)

print(
    importance_df.head(20).to_string(
        index=False,
        formatters={"Importance": "{:.6f}".format}
    )
)

# --------------------------------------------------
# SAVE COMPLETE FEATURE IMPORTANCE
# --------------------------------------------------

csv_path = REPORT_DIR / "feature_importance.csv"

importance_df.to_csv(csv_path, index=False)

print(f"\nComplete feature importance saved: {csv_path}")

# --------------------------------------------------
# VISUALIZE TOP 20 FEATURES
# --------------------------------------------------

top_features = importance_df.head(20).sort_values(
    by="Importance",
    ascending=True
)

fig, ax = plt.subplots(figsize=(12, 9))

ax.barh(
    top_features["Feature"],
    top_features["Importance"]
)

ax.set_title("Random Forest - Top 20 Feature Importance")
ax.set_xlabel("Importance Score")
ax.set_ylabel("Network Traffic Features")

plt.tight_layout()

plot_path = REPORT_DIR / "feature_importance.png"

plt.savefig(
    plot_path,
    dpi=200,
    bbox_inches="tight"
)

plt.close()

# --------------------------------------------------
# COMPLETION
# --------------------------------------------------

print(f"Feature importance chart saved: {plot_path}")

print("\nTotal transformed features:", len(feature_names))
print("Sum of importance scores:", round(importance_values.sum(), 6))

print("\nFEATURE IMPORTANCE ANALYSIS COMPLETED")
print("=" * 70)
