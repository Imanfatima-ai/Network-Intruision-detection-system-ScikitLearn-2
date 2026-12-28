
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "stratified_sample.parquet"
)

OUTPUT_DIR = BASE_DIR / "data" / "processed"

TEST_SIZE = 0.20
RANDOM_STATE = 42


# ============================================================
# 2. LOAD DATASET
# ============================================================

print("=" * 70)
print("PROJECT 2 - STRATIFIED TRAIN TEST SPLITTING")
print("=" * 70)

df = pd.read_parquet(INPUT_PATH)

print("\nOriginal records:", len(df))


# ============================================================
# 3. REMOVE EXACT DUPLICATES
# ============================================================

duplicate_count = df.duplicated().sum()

print("\nDuplicate records found:", duplicate_count)

df = df.drop_duplicates().reset_index(drop=True)

print("Records after duplicate removal:", len(df))


# ============================================================
# 4. SEPARATE FEATURES AND TARGET
# ============================================================

if "Label" not in df.columns:
    raise ValueError("Target column 'Label' is missing.")

X = df.drop(columns=["Label"])
y = df["Label"]

print("\nFEATURE AND TARGET INFORMATION")
print("-" * 40)

print("Feature records:", X.shape)
print("Target records:", y.shape)
print("Number of classes:", y.nunique())


# ============================================================
# 5. CHECK RARE CLASSES
# ============================================================

class_counts = y.value_counts()

print("\nCLASS COUNTS BEFORE SPLITTING")
print("-" * 40)

print(class_counts)

if class_counts.min() < 2:
    raise ValueError(
        "At least one class has fewer than 2 records. "
        "Stratified splitting cannot safely preserve it."
    )


# ============================================================
# 6. STRATIFIED TRAIN TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)


# ============================================================
# 7. REBUILD TRAIN AND TEST DATAFRAMES
# ============================================================

train_df = X_train.copy()
train_df["Label"] = y_train

test_df = X_test.copy()
test_df["Label"] = y_test


# ============================================================
# 8. SAVE DATASETS
# ============================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

train_path = OUTPUT_DIR / "train.parquet"
test_path = OUTPUT_DIR / "test.parquet"

train_df.to_parquet(train_path, index=False)
test_df.to_parquet(test_path, index=False)


# ============================================================
# 9. DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 70)
print("TRAIN TEST SPLIT COMPLETED")
print("=" * 70)

print("\nTRAINING SET")
print("-" * 40)
print("Records:", len(train_df))
print("Features:", len(X_train.columns))
print("Classes:", train_df["Label"].nunique())

print("\nTESTING SET")
print("-" * 40)
print("Records:", len(test_df))
print("Features:", len(X_test.columns))
print("Classes:", test_df["Label"].nunique())

print("\nTRAINING CLASS DISTRIBUTION")
print("-" * 40)
print(y_train.value_counts())

print("\nTESTING CLASS DISTRIBUTION")
print("-" * 40)
print(y_test.value_counts())

print("\nSAVED FILES")
print("-" * 40)
print("Training:", train_path)
print("Testing:", test_path)

print("\nNo preprocessing was fitted during splitting.")
print("Missing values will be handled inside the ML pipeline.")

print("\nSPLITTING FINISHED")
print("=" * 70)
