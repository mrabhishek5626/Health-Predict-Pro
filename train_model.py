import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# ===========================
# Diabetes Model
# ===========================

print("Training Diabetes Model...")

diabetes = pd.read_csv("diabetes dataset.csv")

X = diabetes.drop("Outcome", axis=1)
y = diabetes["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

diabetes_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

diabetes_model.fit(X_train, y_train)

joblib.dump(diabetes_model, "diabetes_model.pkl")

print("✅ Diabetes Model Saved")


# ===========================
# Heart Disease Model
# ===========================

print("Training Heart Disease Model...")

heart = pd.read_csv("heart disease dataset.csv")

X = heart.drop("target", axis=1)
y = heart["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

heart_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

heart_model.fit(X_train, y_train)

joblib.dump(heart_model, "heart_model.pkl")

print("✅ Heart Disease Model Saved")


# ===========================
# Parkinson's Model
# ===========================

print("Training Parkinson's Model...")

parkinsons = pd.read_csv("parkinson's dataset.csv")

# Agar "name" column hai to hatao
if "name" in parkinsons.columns:
    X = parkinsons.drop(["name", "status"], axis=1)
else:
    X = parkinsons.drop("status", axis=1)

y = parkinsons["status"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

parkinsons_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

parkinsons_model.fit(X_train, y_train)

joblib.dump(parkinsons_model, "parkinsons_model.pkl")

print("✅ Parkinson's Model Saved")

print("\n🎉 All Models Created Successfully!")