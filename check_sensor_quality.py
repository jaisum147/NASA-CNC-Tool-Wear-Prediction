
import pandas as pd

df = pd.read_csv(
    "NASA_Milling_Data/nasa_milling_labeled.csv"
)

sensor_features = [
    "smcAC_mean",
    "smcDC_mean",
    "smcAC_rms",
    "smcDC_rms",
    "vib_table_rms",
    "vib_spindle_rms",
    "AE_table_rms",
    "AE_spindle_rms"
]

print("========== SENSOR DATA QUALITY ==========")

print("\n1. Unique values in each feature:")

for feature in sensor_features:
    print(feature, ":", df[feature].nunique())

print("\n2. Standard deviation:")

print(df[sensor_features].std())

print("\n3. Correlation between sensor features:")

print(df[sensor_features].corr().round(3))

print("\n4. First 10 sensor records:")

print(df[sensor_features].head(10).round(5))

print("\n5. Duplicate rows:", df.duplicated().sum())

print("\n==========================================")
