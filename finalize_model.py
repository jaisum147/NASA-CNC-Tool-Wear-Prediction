import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# --------------------------------------------------
# 1. PATHS AND SETTINGS
# --------------------------------------------------

DATA_PATH = Path("NASA_Milling_Data/nasa_milling_modeling.csv")
OUTPUT_DIR = Path("NASA_Milling_Data/final_model")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

sensors = [
    "smcAC",
    "smcDC",
    "vib_table",
    "vib_spindle",
    "AE_table",
    "AE_spindle"
]

statistics = [
    "mean",
    "std",
    "rms",
    "min",
    "max"
]

features = [
    f"{sensor}_{stat}"
    for sensor in sensors
    for stat in statistics
]

target = "VB"

# Check that all expected columns exist
missing_columns = [
    column for column in features + [target, "case"]
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns in dataset: {missing_columns}"
    )

X = df[features]
y = df[target]
groups = df["case"]

print("========== FINAL MODEL TRAINING ==========")
print(f"Dataset rows: {len(df)}")
print(f"Number of features: {len(features)}")
print(f"Number of machining cases: {groups.nunique()}")


# --------------------------------------------------
# 3. DEFINE MODEL
# --------------------------------------------------

model = make_pipeline(
    StandardScaler(),
    Ridge(alpha=1.0)
)


# --------------------------------------------------
# 4. GROUPED CROSS-VALIDATION
# --------------------------------------------------

cv = GroupKFold(n_splits=5)

oof_predictions = cross_val_predict(
    model,
    X,
    y,
    cv=cv,
    groups=groups
)

# Original predictions are retained for honest evaluation
raw_mae = mean_absolute_error(y, oof_predictions)

raw_rmse = np.sqrt(
    mean_squared_error(y, oof_predictions)
)

raw_r2 = r2_score(y, oof_predictions)

# Tool wear cannot physically be negative.
# Also report metrics after clipping predictions to zero.
clipped_predictions = np.maximum(oof_predictions, 0)

clipped_mae = mean_absolute_error(
    y,
    clipped_predictions
)

clipped_rmse = np.sqrt(
    mean_squared_error(y, clipped_predictions)
)

clipped_r2 = r2_score(
    y,
    clipped_predictions
)


# --------------------------------------------------
# 5. SAVE CROSS-VALIDATION PREDICTIONS
# --------------------------------------------------

prediction_results = pd.DataFrame({
    "case": groups,
    "actual_VB_mm": y,
    "predicted_VB_raw_mm": oof_predictions,
    "predicted_VB_clipped_mm": clipped_predictions
})

prediction_results["absolute_error_mm"] = abs(
    prediction_results["actual_VB_mm"]
    - prediction_results["predicted_VB_clipped_mm"]
)

prediction_results.to_csv(
    OUTPUT_DIR / "cross_validation_predictions.csv",
    index=False
)


# --------------------------------------------------
# 6. TRAIN FINAL MODEL ON ALL LABELLED DATA
# --------------------------------------------------

model.fit(X, y)


# --------------------------------------------------
# 7. SAVE MODEL AND METADATA
# --------------------------------------------------

model_bundle = {
    "model": model,
    "features": features,
    "target": target,
    "model_name": "Ridge Regression",
    "ridge_alpha": 1.0,
    "scaling": "StandardScaler",
    "training_rows": len(df),
    "machining_cases": sorted(
        int(case) for case in groups.unique()
    ),
    "dataset": "NASA Milling Wear Dataset"
}

joblib.dump(
    model_bundle,
    OUTPUT_DIR / "nasa_tool_wear_model.pkl"
)


# --------------------------------------------------
# 8. SAVE EVALUATION METRICS
# --------------------------------------------------

metrics = {
    "model": "Ridge Regression",
    "validation": "5-fold GroupKFold grouped by machining case",
    "training_rows": int(len(df)),
    "number_of_features": len(features),
    "number_of_cases": int(groups.nunique()),
    "raw_predictions": {
        "MAE_mm": float(raw_mae),
        "RMSE_mm": float(raw_rmse),
        "R2": float(raw_r2)
    },
    "nonnegative_predictions": {
        "MAE_mm": float(clipped_mae),
        "RMSE_mm": float(clipped_rmse),
        "R2": float(clipped_r2)
    },
    "warning": (
        "Cross-validation results are not independent external "
        "test-set results. Final model was fitted on all labelled rows."
    )
}

with open(
    OUTPUT_DIR / "evaluation_metrics.json",
    "w"
) as file:
    json.dump(metrics, file, indent=4)


# --------------------------------------------------
# 9. SAVE MODEL COEFFICIENTS
# --------------------------------------------------

ridge = model.named_steps["ridge"]

coefficients = pd.DataFrame({
    "feature": features,
    "standardized_coefficient": ridge.coef_
})

coefficients["absolute_coefficient"] = abs(
    coefficients["standardized_coefficient"]
)

coefficients = coefficients.sort_values(
    "absolute_coefficient",
    ascending=False
)

coefficients.to_csv(
    OUTPUT_DIR / "model_coefficients.csv",
    index=False
)


# --------------------------------------------------
# 10. DISPLAY FINAL RESULTS
# --------------------------------------------------

print("\n========== GROUPED CROSS-VALIDATION RESULTS ==========")

print("\nRaw predictions:")
print(f"MAE:  {raw_mae:.4f} mm")
print(f"RMSE: {raw_rmse:.4f} mm")
print(f"R2:   {raw_r2:.4f}")

print("\nPredictions clipped to nonnegative values:")
print(f"MAE:  {clipped_mae:.4f} mm")
print(f"RMSE: {clipped_rmse:.4f} mm")
print(f"R2:   {clipped_r2:.4f}")

print("\n========== SAVED FILES ==========")

print("nasa_tool_wear_model.pkl")
print("cross_validation_predictions.csv")
print("evaluation_metrics.json")
print("model_coefficients.csv")

print("\nFinal model trained on all labelled data.")
print("========== PROJECT MODEL FINALIZED ==========")