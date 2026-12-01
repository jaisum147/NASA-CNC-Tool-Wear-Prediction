import pandas as pd

from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.dummy import DummyRegressor

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load dataset
df = pd.read_csv(
    "NASA_Milling_Data/nasa_milling_modeling.csv"
)

# Select only spindle current features
features = [
    "smcAC_rms",
    "smcDC_rms"
]

X = df[features]
y = df["VB"]
groups = df["case"]

# Grouped cross-validation
cv = GroupKFold(n_splits=5)

models = {
    "Current-only Ridge": make_pipeline(
        StandardScaler(),
        Ridge(alpha=1.0)
    ),

    "Dummy Baseline": DummyRegressor(
        strategy="mean"
    )
}

print("========== CURRENT-ONLY MODEL RESULTS ==========")

for name, model in models.items():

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
    print(f"MAE:  {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2:   {r2:.4f}")

print("\n========== COMPLETE ==========")