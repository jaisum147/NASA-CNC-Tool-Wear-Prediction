
import pandas as pd
import numpy as np

from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load dataset
df = pd.read_csv(
    "NASA_Milling_Data/nasa_milling_modeling.csv"
)

# Sensor features only
X = df.drop(columns=["case", "run", "VB"])
y = df["VB"]

# Groups prevent runs from the same case appearing
# in both training and testing folds.
groups = df["case"]

cv = GroupKFold(n_splits=5)

models = {
    "Dummy Baseline": DummyRegressor(strategy="mean"),

    "Ridge Regression": make_pipeline(
        StandardScaler(),
        Ridge(alpha=1.0)
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=300,
        max_depth=5,
        min_samples_leaf=2,
        random_state=42
    ),

    "Extra Trees": ExtraTreesRegressor(
        n_estimators=300,
        max_depth=5,
        min_samples_leaf=2,
        random_state=42
    )
}

results = []

print("========== CNC TOOL WEAR REGRESSION ==========")
print("Cross-validation: 5-fold GroupKFold")
print("Number of runs:", len(df))
print("Number of sensor features:", X.shape[1])

for name, model in models.items():

    predictions = cross_val_predict(
        model,
        X,
        y,
        groups=groups,
        cv=cv
    )

    mae = mean_absolute_error(y, predictions)
    rmse = np.sqrt(mean_squared_error(y, predictions))
    r2 = r2_score(y, predictions)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

results_df = pd.DataFrame(results)
results_df = results_df.sort_values("MAE")

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

results_df.to_csv(
    "NASA_Milling_Data/regression_model_comparison.csv",
    index=False
)

print("\nResults saved successfully.")
