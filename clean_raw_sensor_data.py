
import scipy.io
import numpy as np
import pandas as pd

data = scipy.io.loadmat("NASA_Milling_Data/mill.mat")
mill = data["mill"]

sensors = [
    "smcAC", "smcDC",
    "vib_table", "vib_spindle",
    "AE_table", "AE_spindle"
]

records = []

for i in range(mill.shape[1]):

    run_data = mill[0, i]

    case = int(np.asarray(run_data["case"]).item())
    run = int(np.asarray(run_data["run"]).item())

    vb = float(np.asarray(run_data["VB"]).item())

    # Exclude the severely corrupted run
    if case == 2 and run == 1:
        print("Excluded Case 2, Run 1")
        continue

    row = {
        "case": case,
        "run": run,
        "VB": vb
    }

    for sensor in sensors:

        signal = np.asarray(
            run_data[sensor]
        ).flatten().copy()

        # Identify extreme isolated readings
        signal[np.abs(signal) > 1000] = np.nan

        # Calculate features using valid readings
        row[f"{sensor}_mean"] = np.nanmean(signal)
        row[f"{sensor}_std"] = np.nanstd(signal)
        row[f"{sensor}_rms"] = np.sqrt(
            np.nanmean(signal ** 2)
        )
        row[f"{sensor}_min"] = np.nanmin(signal)
        row[f"{sensor}_max"] = np.nanmax(signal)

    records.append(row)

df = pd.DataFrame(records)

output_path = "NASA_Milling_Data/nasa_milling_cleaned_features.csv"

df.to_csv(output_path, index=False)

print("\n========== CLEANING RESULTS ==========")
print("Total runs:", len(df))
print("Missing VB values:", df["VB"].isna().sum())
print("Remaining missing values:", df.isna().sum().sum())
print("Saved:", output_path)

print("\nFirst five rows:")
print(df.head())
