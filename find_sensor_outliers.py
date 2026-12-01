
import pandas as pd
import numpy as np

df = pd.read_csv(
    "NASA_Milling_Data/nasa_milling_labeled.csv"
)

features = [
    "smcAC_mean",
    "smcDC_mean",
    "smcAC_rms",
    "smcDC_rms",
    "vib_table_rms",
    "vib_spindle_rms",
    "AE_table_rms",
    "AE_spindle_rms"
]

print("========== EXTREME VALUE ANALYSIS ==========")

for feature in features:

    print(f"\nFeature: {feature}")

    print("Minimum:", df[feature].min())
    print("Maximum:", df[feature].max())
    print("Median:", df[feature].median())

    # Show the five largest absolute values
    largest = df.loc[
        df[feature].abs().nlargest(5).index,
        ["case", "run", "VB", feature]
    ]

    print("\nFive largest absolute values:")
    print(largest.to_string(index=False))

print("\n========== NON-FINITE VALUES ==========")

print(
    "Infinite values:",
    np.isinf(df[features].to_numpy()).sum()
)

print(
    "NaN values:",
    df[features].isna().sum().sum()
)

print("\n=======================================")
