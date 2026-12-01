
import pandas as pd

# Load extracted NASA features
df = pd.read_csv(
    "NASA_Milling_Data/nasa_milling_features.csv"
)

print("Original dataset:", df.shape)

# Keep only rows with actual measured tool wear
clean_df = df.dropna(subset=["VB"]).copy()

# Save the clean dataset
output_path = "NASA_Milling_Data/nasa_milling_labeled.csv"

clean_df.to_csv(output_path, index=False)

print("\n========== CLEAN DATASET ==========")

print("Original runs:", len(df))
print("Runs with measured tool wear:", len(clean_df))
print("Runs excluded due to missing VB:", len(df) - len(clean_df))

print("\nTool wear statistics:")
print(clean_df["VB"].describe())

print("\nTool wear by experimental case:")
print(clean_df.groupby("case")["VB"].agg(
    ["count", "mean", "min", "max"]
))

print("\nMissing values in target:", clean_df["VB"].isna().sum())

print("\nSaved:", output_path)
print("===================================")
