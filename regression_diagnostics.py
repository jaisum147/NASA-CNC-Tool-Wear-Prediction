
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error

# Load data
df = pd.read_csv(
    "NASA_Milling_Data/nasa_milling_modeling.csv"
)

X = df.drop(columns=["case", "run", "VB"])
y = df["VB"]
groups = df["case"]

# Grouped cross-validation
cv = GroupKFold(n_splits=5)

model = make_pipeline(
    StandardScaler(),
    Ridge(alpha=1.0)
)

# Generate out-of-fold predictions
predictions = np.zeros(len(df))
fold_numbers = np.zeros(len(df), dtype=int)

for fold, (train_idx, test_idx) in enumerate(
    cv.split(X, y, groups), start=1
):

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]

    model.fit(X_train, y_train)

    predictions[test_idx] = model.predict(X_test)
    fold_numbers[test_idx] = fold

# Create diagnostic dataframe
results = pd.DataFrame({
    "case": df["case"],
    "run": df["run"],
    "actual_VB": y,
    "predicted_VB": predictions,
    "error": predictions - y,
    "absolute_error": np.abs(predictions - y),
    "fold": fold_numbers
})

results.to_csv(
    "NASA_Milling_Data/ridge_predictions.csv",
    index=False
)

print("========== PREDICTION DIAGNOSTICS ==========")

print("\nOverall MAE:",
      round(mean_absolute_error(y, predictions), 5))

print("\nMAE by machining case:")
print(
    results.groupby("case")["absolute_error"]
    .agg(["count", "mean"])
    .round(4)
    .to_string()
)

print("\nFive largest prediction errors:")
print(
    results.nlargest(5, "absolute_error")[
        ["case", "run", "actual_VB",
         "predicted_VB", "absolute_error"]
    ].round(4).to_string(index=False)
)

# Actual vs predicted plot
plt.figure(figsize=(8, 6))
plt.scatter(y, predictions, alpha=0.75)

minimum = min(y.min(), predictions.min())
maximum = max(y.max(), predictions.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--"
)

plt.xlabel("Actual Tool Wear (mm)")
plt.ylabel("Predicted Tool Wear (mm)")
plt.title("Ridge Regression: Actual vs Predicted")
plt.tight_layout()

plt.savefig(
    "NASA_Milling_Data/plots/actual_vs_predicted.png",
    dpi=300
)
plt.close()

# Residual plot
residuals = predictions - y

plt.figure(figsize=(8, 6))
plt.scatter(predictions, residuals, alpha=0.75)
plt.axhline(0, linestyle="--")

plt.xlabel("Predicted Tool Wear (mm)")
plt.ylabel("Prediction Error (mm)")
plt.title("Ridge Regression: Residual Analysis")
plt.tight_layout()

plt.savefig(
    "NASA_Milling_Data/plots/ridge_residuals.png",
    dpi=300
)
plt.close()

print("\nDiagnostic plots saved.")
print("Predictions saved.")
print("\n========== COMPLETE ==========")
