import pandas as pd

df = pd.read_csv(
    "NASA_Milling_Data/nasa_milling_modeling.csv"
)

sensors = [
    "smcAC_rms",
    "smcDC_rms"
]

print("========== SENSOR RMS RANGE BY CASE ==========")

summary = (
    df.groupby("case")[sensors]
    .agg(["mean", "std", "min", "max"])
    .round(4)
)

print(summary.to_string())

print("\n========== TOOL WEAR RANGE BY CASE ==========")

wear = (
    df.groupby("case")["VB"]
    .agg(["count", "mean", "min", "max"])
    .round(4)
)

print(wear.to_string())

print("\n========== COMPLETE ==========")