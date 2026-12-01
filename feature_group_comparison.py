import pandas as pd

from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# Load dataset
df = pd.read_csv(
    "NASA_Milling_Data/nasa_milling_modeling.csv"
)

y = df["VB"]
groups = df["case"]

# Define feature groups
feature_groups = {

    "Current Only": [
        "smcAC_rms",
        "smcDC_rms"
    ],

    "Current + Acoustic": [
        "smcAC_rms",
        "smcDC_rms",
        "AE_table_rms",
        "AE_spindle_rms"
    ],

    "All Six RMS Features": [
        "smcAC_rms",
        "smcDC_rms",
        "vib_table_rms",
        "vib_spindle_rms",
        "AE_table_rms",
        "AE_spindle_rms"
    ]
}

cv = GroupKFold(n_splits=5)

print("========== FEATURE GROUP COMPARISON ==========")

for name, features in feature_groups.items():

    X = df[features]

    model = make_pipeline(
        StandardScaler(),
        Ridge(alpha=1.0)
    )

    predictions = cross_val_predict(
        model,
        X,
        y,
        cv=cv,
        groups=groups
    )

    mae = mean_absolute_error(y, predictions)

    rmse = mean_squared_error(
        y,
        predictions
    ) ** 0.5

    r2 = r2_score(y, predictions)

    print(f"\n{name}")
    print(f"Number of features: {len(features)}")
    print(f"MAE:  {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2:   {r2:.4f}")

print("\n========== COMPLETE ==========")