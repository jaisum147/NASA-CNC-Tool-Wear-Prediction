
import scipy.io
import numpy as np
import pandas as pd
import os

# Load NASA milling dataset
file_path = "NASA_Milling_Data/mill.mat"

print("Loading NASA Milling Dataset...")
data = scipy.io.loadmat(file_path)

mill = data["mill"]

# Sensor names
sensor_names = [
    "smcAC",
    "smcDC",
    "vib_table",
    "vib_spindle",
    "AE_table",
    "AE_spindle"
]

# Metadata fields
metadata_fields = [
    "case",
    "run",
    "VB",
    "time",
    "DOC",
    "feed",
    "material"
]

records = []

print("Extracting features from 167 milling runs...")

for i in range(mill.shape[1]):

    run_data = mill[0, i]

    record = {}

    # Extract metadata
    for field in metadata_fields:
        record[field] = np.asarray(
            run_data[field]
        ).item()

    # Extract statistical features from each sensor
    for sensor in sensor_names:

        signal = np.asarray(
            run_data[sensor]
        ).flatten()

        record[f"{sensor}_mean"] = np.mean(signal)
        record[f"{sensor}_std"] = np.std(signal)
        record[f"{sensor}_rms"] = np.sqrt(
            np.mean(signal ** 2)
        )
        record[f"{sensor}_min"] = np.min(signal)
        record[f"{sensor}_max"] = np.max(signal)
        record[f"{sensor}_range"] = (
            np.max(signal) - np.min(signal)
        )

    records.append(record)

# Create DataFrame
df = pd.DataFrame(records)

# Save extracted dataset
output_path = os.path.join(
    "NASA_Milling_Data",
    "nasa_milling_features.csv"
)

df.to_csv(output_path, index=False)

print("\n========== EXTRACTION COMPLETE ==========")

print("Total milling runs:", len(df))
print("Total columns:", len(df.columns))

print("\nDataset preview:")
print(df.head())

print("\nTool wear (VB) values:")
print(df["VB"].describe())

print("\nMissing values:")
print(df.isnull().sum().sum())

print("\nSaved successfully to:", output_path)
