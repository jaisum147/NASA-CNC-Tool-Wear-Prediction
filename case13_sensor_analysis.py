
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv(
    "NASA_Milling_Data/nasa_milling_cleaned_features.csv"
)

case13 = df[
    (df["case"] == 13) &
    (df["VB"].notna())
].copy()

sensors = [
    "smcAC_rms",
    "smcDC_rms",
    "vib_table_rms",
    "vib_spindle_rms",
    "AE_table_rms",
    "AE_spindle_rms"
]

print("========== CASE 13 SENSOR ANALYSIS ==========")

print("\nCorrelation with tool wear:")

correlations = case13[sensors + ["VB"]].corr()["VB"]
print(correlations.drop("VB").sort_values(ascending=False))

print("\nSensor readings across runs:")
print(
    case13[["run", "VB"] + sensors]
    .round(4)
    .to_string(index=False)
)

# Plot sensor features against tool wear
fig, axes = plt.subplots(2, 3, figsize=(15, 9))

for ax, sensor in zip(axes.flatten(), sensors):

    ax.scatter(case13["VB"], case13[sensor])

    ax.set_title(sensor)
    ax.set_xlabel("Tool Wear VB (mm)")
    ax.set_ylabel("Sensor RMS")

plt.tight_layout()

plt.savefig(
    "NASA_Milling_Data/plots/case13_sensor_analysis.png",
    dpi=300
)

plt.close()

print("\nPlot saved successfully.")
print("\n========== COMPLETE ==========")
