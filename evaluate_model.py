
from pathlib import Path
import sys

import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

BASE_DIR = Path(__file__).resolve().parents[2]
TEST_PATH = BASE_DIR / "data" / "processed" / "test.parquet"
MODEL_PATH = BASE_DIR / "models" / "final_random_forest_pipeline.joblib"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# LOAD TEST DATA
# --------------------------------------------------

print("=" * 70)
print("FINAL NETWORK INTRUSION MODEL EVALUATION")
print("=" * 70)

test_df = pd.read_parquet(TEST_PATH)

X_test = test_df.drop(
    columns=["Label", "_source_file"],
    errors="ignore"
)

y_test = test_df["Label"]

print(f"\nTest records: {len(X_test)}")
print(f"Features: {X_test.shape[1]}")
print(f"Actual classes: {y_test.nunique()}")

# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

print("\nLoading trained Random Forest pipeline...")

model = joblib.load(MODEL_PATH)

print("Model loaded successfully.")

# --------------------------------------------------
# MAKE PREDICTIONS
# --------------------------------------------------

print("\nPredicting test records...")

y_pred = model.predict(X_test)

print("Predictions completed.")

# --------------------------------------------------
# CALCULATE EVALUATION METRICS
# --------------------------------------------------

accuracy = accuracy_score(y_test, y_pred)

precision_macro = precision_score(
    y_test, y_pred, average="macro", zero_division=0
)

recall_macro = recall_score(
    y_test, y_pred, average="macro", zero_division=0
)

f1_macro = f1_score(
    y_test, y_pred, average="macro", zero_division=0
)

precision_weighted = precision_score(
    y_test, y_pred, average="weighted", zero_division=0
)

recall_weighted = recall_score(
    y_test, y_pred, average="weighted", zero_division=0
)

f1_weighted = f1_score(
    y_test, y_pred, average="weighted", zero_division=0
)

print("\n" + "=" * 70)
print("OVERALL TEST RESULTS")
print("=" * 70)

print(f"\nAccuracy:           {accuracy:.4f}")
print(f"Macro Precision:    {precision_macro:.4f}")
print(f"Macro Recall:       {recall_macro:.4f}")
print(f"Macro F1:           {f1_macro:.4f}")

print(f"\nWeighted Precision: {precision_weighted:.4f}")
print(f"Weighted Recall:    {recall_weighted:.4f}")
print(f"Weighted F1:        {f1_weighted:.4f}")

# --------------------------------------------------
# CLASSIFICATION REPORT
# --------------------------------------------------

print("\n" + "=" * 70)
print("CLASSIFICATION REPORT")
print("=" * 70)

report = classification_report(
    y_test,
    y_pred,
    zero_division=0
)

print(report)

report_dict = classification_report(
    y_test,
    y_pred,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report_dict).transpose()

report_path = REPORT_DIR / "classification_report.csv"

report_df.to_csv(report_path)

# --------------------------------------------------
# CONFUSION MATRIX
# --------------------------------------------------

print("\nGenerating confusion matrix...")

class_labels = model.named_steps["classifier"].classes_

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=class_labels
)

cm_df = pd.DataFrame(
    cm,
    index=class_labels,
    columns=class_labels
)

cm_path = REPORT_DIR / "confusion_matrix.csv"

cm_df.to_csv(cm_path)

# --------------------------------------------------
# CONFUSION MATRIX VISUALIZATION
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(16, 13))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_labels
)

display.plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=90,
    values_format="d",
    colorbar=True
)

plt.title("Network Intrusion Detection - Confusion Matrix")
plt.tight_layout()

plot_path = REPORT_DIR / "confusion_matrix.png"

plt.savefig(plot_path, dpi=200, bbox_inches="tight")
plt.close()

# --------------------------------------------------
# SAVE OVERALL METRICS
# --------------------------------------------------

metrics_df = pd.DataFrame([
    {"Metric": "Accuracy", "Score": accuracy},
    {"Metric": "Macro Precision", "Score": precision_macro},
    {"Metric": "Macro Recall", "Score": recall_macro},
    {"Metric": "Macro F1", "Score": f1_macro},
    {"Metric": "Weighted Precision", "Score": precision_weighted},
    {"Metric": "Weighted Recall", "Score": recall_weighted},
    {"Metric": "Weighted F1", "Score": f1_weighted}
])

metrics_path = REPORT_DIR / "final_model_metrics.csv"

metrics_df.to_csv(metrics_path, index=False)

# --------------------------------------------------
# COMPLETION
# --------------------------------------------------

print("\n" + "=" * 70)
print("EVALUATION REPORTS SAVED")
print("=" * 70)

print(f"\nClassification report: {report_path}")
print(f"Confusion matrix CSV:  {cm_path}")
print(f"Confusion matrix plot: {plot_path}")
print(f"Overall metrics:       {metrics_path}")

print("\nFINAL MODEL EVALUATION COMPLETED")
print("=" * 70)
