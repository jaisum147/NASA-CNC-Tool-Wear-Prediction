
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# STEP 1: LOAD DATASET
# ==========================================

data = pd.read_csv("ai4i2020.csv")

print("\nMachine Failure Distribution:")
print(data["Machine failure"].value_counts())

print("\nFailure Percentage:")
print(data["Machine failure"].value_counts(normalize=True) * 100)

# ==========================================
# STEP 2: SELECT FEATURES
# ==========================================

features = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

X = data[features]
y = data["Machine failure"]

# ==========================================
# STEP 3: SPLIT DATASET
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ==========================================
# STEP 4: RANDOM FOREST
# ==========================================

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced"
)

rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)

print("\n========== RANDOM FOREST RESULTS ==========")
print("Accuracy:", accuracy_score(y_test, rf_pred))

print("\nClassification Report:")
print(classification_report(y_test, rf_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, rf_pred))

# ==========================================
# STEP 5: DECISION TREE
# ==========================================

dt_model = DecisionTreeClassifier(
    random_state=42,
    class_weight="balanced"
)

dt_model.fit(X_train, y_train)
dt_pred = dt_model.predict(X_test)

print("\n========== DECISION TREE RESULTS ==========")
print("Accuracy:", accuracy_score(y_test, dt_pred))

print("\nClassification Report:")
print(classification_report(y_test, dt_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, dt_pred))

# ==========================================
# STEP 6: LOGISTIC REGRESSION
# ==========================================

lr_model = LogisticRegression(
    max_iter=2000,
    class_weight="balanced",
    random_state=42
)

lr_model.fit(X_train, y_train)
lr_pred = lr_model.predict(X_test)

print("\n========== LOGISTIC REGRESSION RESULTS ==========")
print("Accuracy:", accuracy_score(y_test, lr_pred))

print("\nClassification Report:")
print(classification_report(y_test, lr_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, lr_pred))

# ==========================================
# STEP 7: MODEL COMPARISON
# ==========================================

models = {
    "Random Forest": rf_model,
    "Decision Tree": dt_model,
    "Logistic Regression": lr_model
}

print("\n========== MODEL COMPARISON ==========")

for name, trained_model in models.items():

    predictions = trained_model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    report = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0
    )

    precision = report["1"]["precision"]
    recall = report["1"]["recall"]
    f1 = report["1"]["f1-score"]

    print(f"\n{name}")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")

# ==========================================
# STEP 8: SAVE RANDOM FOREST MODEL
# ==========================================

joblib.dump(rf_model, "machine_failure_model.pkl")

print("\nRandom Forest model saved successfully!")
print("All three models trained and evaluated!")


