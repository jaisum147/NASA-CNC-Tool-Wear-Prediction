
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load clean dataset
df = pd.read_csv(
    "NASA_Milling_Data/nasa_milling_labeled.csv"
)

# Create output folder
os.makedirs("NASA_Milling_Data/plots", exist_ok=True)

sns.set_theme(style="whitegrid")

# 1. Tool wear distribution
plt.figure(figsize=(9, 5))
sns.histplot(df["VB"], bins=20, kde=True)

plt.title("Distribution of Actual CNC Tool Wear")
plt.xlabel("Flank Wear (VB) in mm")
plt.ylabel("Number of Milling Runs")

plt.savefig("NASA_Milling_Data/plots/tool_wear_distribution.png",
            dpi=300, bbox_inches="tight")
plt.show()

# 2. Tool wear across experimental runs
plt.figure(figsize=(10, 5))
sns.scatterplot(data=df, x="run", y="VB", hue="case",
                palette="viridis", s=70)

plt.title("Tool Wear Across Milling Runs")
plt.xlabel("Run Number")
plt.ylabel("Flank Wear (VB) in mm")

plt.savefig("NASA_Milling_Data/plots/tool_wear_runs.png",
            dpi=300, bbox_inches="tight")
plt.show()

# 3. Sensor correlation with tool wear
sensor_features = [
    "smcAC_mean",
    "smcDC_mean",
    "vib_table_rms",
    "vib_spindle_rms",
    "AE_table_rms",
    "AE_spindle_rms"
]

correlations = df[sensor_features + ["VB"]].corr()

plt.figure(figsize=(10, 7))
sns.heatmap(correlations, annot=True, cmap="coolwarm",
            fmt=".2f", linewidths=0.5)

plt.title("Sensor Features and Tool Wear Correlation")

plt.savefig("NASA_Milling_Data/plots/sensor_correlation.png",
            dpi=300, bbox_inches="tight")
plt.show()

print("All three visualizations created successfully!")
print("Check NASA_Milling_Data/plots/")
