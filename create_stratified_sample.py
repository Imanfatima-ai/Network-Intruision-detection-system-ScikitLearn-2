
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


# Project 1 source dataset
SOURCE_PATH = Path(
    r"C:\Users\Elishba Kanwal\Desktop\Network_Intrusion_Detection"
    r"\data\processed\quality_cleaned_dataset.parquet"
)

# Project 2 output
PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "stratified_sample.parquet"

# Maximum records to retain for each class
SAMPLES_PER_CLASS = 10_000

# Batch size controls memory usage
BATCH_SIZE = 50_000

RANDOM_SEED = 42


def create_sample():
    print("=" * 70)
    print("STRATIFIED DATASET SAMPLING")
    print("=" * 70)

    if not SOURCE_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {SOURCE_PATH}")

    parquet_file = pq.ParquetFile(SOURCE_PATH)

    print(f"\nOriginal records: {parquet_file.metadata.num_rows:,}")
    print(f"Maximum per class: {SAMPLES_PER_CLASS:,}")
    print(f"Batch size: {BATCH_SIZE:,}")

    rng = np.random.default_rng(RANDOM_SEED)

    # Each class maintains its own randomly selected records.
    reservoirs = {}

    processed = 0

    for batch in parquet_file.iter_batches(
        batch_size=BATCH_SIZE
    ):
        df = batch.to_pandas()
        processed += len(df)

        # Assign an independent random key to every record.
        df["_random_key"] = rng.random(len(df))

        for label, group in df.groupby("Label", sort=False):
            if label not in reservoirs:
                reservoirs[label] = group.head(0)

            combined = pd.concat(
                [reservoirs[label], group],
                ignore_index=True
            )

            # Keep the records with the smallest random keys.
            reservoirs[label] = (
                combined.nsmallest(
                    SAMPLES_PER_CLASS,
                    "_random_key"
                )
                .reset_index(drop=True)
            )

        if processed % 250_000 < BATCH_SIZE:
            print(f"Processed: {processed:,} records")

        del df

    # Combine the samples from all classes.
    sample = pd.concat(
        reservoirs.values(),
        ignore_index=True
    )

    # Remove temporary and source metadata.
    sample = sample.drop(
        columns=["_random_key", "_source_file"],
        errors="ignore"
    )

    # Protocol represents a category, not a continuous measurement.
    sample["Protocol"] = sample["Protocol"].astype("string")

    # Save the sample.
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    sample.to_parquet(
        OUTPUT_PATH,
        index=False,
        compression="snappy"
    )

    print("\n" + "=" * 70)
    print("SAMPLING COMPLETED")
    print("=" * 70)

    print(f"Original records scanned: {processed:,}")
    print(f"Sample records: {len(sample):,}")
    print(f"Number of classes: {sample['Label'].nunique()}")

    print("\nSAMPLE DISTRIBUTION")
    print("-" * 40)
    print(sample["Label"].value_counts().to_string())

    print(f"\nSaved to: {OUTPUT_PATH}")
    print(
        f"Sample size: "
        f"{OUTPUT_PATH.stat().st_size / (1024 ** 2):.2f} MB"
    )


if __name__ == "__main__":
    create_sample()
