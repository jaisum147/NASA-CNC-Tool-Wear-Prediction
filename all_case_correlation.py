
import pandas as pd

df = pd.read_csv(
    "NASA_Milling_Data/nasa_milling_modeling.csv"
)

sensors = [
    "smcAC_rms",
    "smcDC_rms",
    "vib_table_rms",
    "vib_spindle_rms",
    "AE_table_rms",
    "AE_spindle_rms"
]

print("========== OVERALL SENSOR CORRELATION ==========")

print(
    df[sensors + ["VB"]]
    .corr()["VB"]
    .drop("VB")
    .sort_values(ascending=False)
    .round(4)
)

print("\n========== CASE-WISE SENSOR CORRELATION ==========")

for case, group in df.groupby("case"):

    if len(group) < 5:
        continue

    print(f"\nCase {case} | Labelled runs: {len(group)}")

    correlations = (
        group[sensors + ["VB"]]
        .corr()["VB"]
        .drop("VB")
    )

    print(correlations.round(3).to_string())

print("\n========== COMPLETE ==========")
