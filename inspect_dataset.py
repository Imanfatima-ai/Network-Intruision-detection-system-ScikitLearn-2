
from pathlib import Path
import pyarrow.parquet as pq

DATA_PATH = Path(
    r"C:\Users\Elishba Kanwal\Desktop\Network_Intrusion_Detection"
    r"\data\processed\quality_cleaned_dataset.parquet"
)


def inspect_dataset():
    print("=" * 70)
    print("PROJECT 2 - DATASET INSPECTION")
    print("=" * 70)

    if not DATA_PATH.exists():
        print(f"ERROR: Dataset not found: {DATA_PATH}")
        return

    parquet_file = pq.ParquetFile(DATA_PATH)

    print("\nDATASET INFORMATION")
    print("-" * 40)
    print(f"Rows: {parquet_file.metadata.num_rows:,}")
    print(f"Columns: {parquet_file.metadata.num_columns}")

    print("\nCOLUMN NAMES")
    print("-" * 40)
    for column in parquet_file.schema.names:
        print(column)

    print("\nCOLUMN TYPES")
    print("-" * 40)
    print(parquet_file.schema)

    print("\nSAMPLE RECORDS")
    print("-" * 40)

    # Read only the first 1,000 records.
    sample = next(
        parquet_file.iter_batches(batch_size=1000)
    ).to_pandas()

    print(sample.head(5).to_string())

    print("\nSAMPLE LABEL DISTRIBUTION")
    print("-" * 40)
    print(sample["Label"].value_counts())

    print("\nSAMPLE MISSING VALUES")
    print("-" * 40)
    print(sample.isnull().sum().sort_values(ascending=False).head(15))

    print("\nINSPECTION COMPLETED")


if __name__ == "__main__":
    inspect_dataset()
