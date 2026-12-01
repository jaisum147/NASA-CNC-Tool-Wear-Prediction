
import pandas as pd

# Load clean NASA dataset
df = pd.read_csv(
    "NASA_Milling_Data/nasa_milling_labeled.csv"
)

# Select sensor features
features = [
    "smcAC_mean",
    "smcDC_mean",
    "smcAC_rms",
    "smcDC_rms",
    "vib_table_rms",
    "vib_spindle_rms",
    "AE_table_rms",
    "AE_spindle_rms",
    "DOC",
    "feed"
]

# Calculate correlation with actual tool wear
correlations = df[features + ["VB"]].corr()["VB"]

# Sort correlations
correlations = correlations.drop("VB").sort_values(
    ascending=False,
    key=abs
)

print("========== SENSOR CORRELATION ANALYSIS ==========")

print("\nCorrelation with actual tool wear (VB):")
print(correlations)

print("\n=================================================")

# Save results
correlations.to_csv(
    "NASA_Milling_Data/tool_wear_correlations.csv",
    header=["Correlation_with_VB"]
)

print("\nCorrelation results saved successfully!")
