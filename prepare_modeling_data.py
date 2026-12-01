
import pandas as pd

df = pd.read_csv(
    "NASA_Milling_Data/nasa_milling_cleaned_features.csv"
)

# Keep only runs with measured tool wear
model_df = df.dropna(subset=["VB"]).copy()

model_df.to_csv(
    "NASA_Milling_Data/nasa_milling_modeling.csv",
    index=False
)

print("========== MODELING DATASET ==========")
print("Total labelled runs:", len(model_df))
print("Total features:", len(model_df.columns) - 3)
print("Missing VB:", model_df["VB"].isna().sum())

print("\nTool wear distribution:")
print(model_df["VB"].describe())

print("\nRuns per case:")
print(model_df.groupby("case").size())

print("\nSaved: NASA_Milling_Data/nasa_milling_modeling.csv")
