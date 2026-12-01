
import pandas as pd
import numpy as np

file_path = "NASA_Milling_Data/nasa_milling_cleaned_features.csv"

df = pd.read_csv(file_path)

sensor_columns = [
    col for col in df.columns
    if any(col.startswith(sensor) for sensor in [
        "smcAC", "smcDC",
        "vib_table", "vib_spindle",
        "AE_table", "AE_spindle"
    ])
]

print("========== CLEANED DATA VALIDATION ==========")

print("\nDataset shape:", df.shape)

print("\nMissing values by column:")
print(df.isna().sum()[df.isna().sum() > 0])

print("\nInfinite values in sensor features:")
print(np.isinf(df[sensor_columns]).sum().sum())

print("\nSensor feature statistics:")
print(df[sensor_columns].describe().round(4).to_string())

print("\nLargest absolute sensor feature values:")
print(
    df[sensor_columns]
    .abs()
    .max()
    .sort_values(ascending=False)
    .round(4)
    .to_string()
)

print("\nCase 12, Run 1 after cleaning:")
print(
    df[(df["case"] == 12) & (df["run"] == 1)]
    .to_string(index=False)
)

print("\n========== VALIDATION COMPLETE ==========")
