
import pandas as pd

file_path = "NASA_Milling_Data/nasa_milling_features.csv"

df = pd.read_csv(file_path)

print("========== MISSING VB ANALYSIS ==========")

missing = df[df["VB"].isna()]

print("\nTotal missing VB values:", len(missing))

print("\nRuns with missing VB:")
print(missing[["case", "run", "time", "VB"]].to_string(index=False))

print("\nMissing VB values by case:")
print(missing.groupby("case").size())

print("\nAvailable VB measurements by case:")
print(df.groupby("case")["VB"].count())

print("\n=========================================")
