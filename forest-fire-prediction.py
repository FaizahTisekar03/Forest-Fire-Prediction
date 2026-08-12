# ==========================================================
#        FOREST FIRE PREDICTION USING RANDOM FOREST
# ==========================================================

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ==========================================================
# Load Dataset
# ==========================================================

print("=" * 65)
print("        FOREST FIRE PREDICTION USING RANDOM FOREST")
print("=" * 65)

df = pd.read_csv("forest_fire_dataset.csv")
# If your file name is different, change it here.

print("\nDataset Loaded Successfully")
print("-" * 65)
print("Total Records :", len(df))
print("Total Columns :", len(df.columns))

# ==========================================================
# Display Dataset
# ==========================================================

print("\nFirst 5 Records")
print("-" * 65)
print(df.head())

print("\nDataset Information")
print("-" * 65)
print(df.info())

print("\nMissing Values")
print("-" * 65)
print(df.isnull().sum())

# ==========================================================
# Encode Target Column
# ==========================================================

encoder = LabelEncoder()
df["Fire"] = encoder.fit_transform(df["Fire"])

# ==========================================================
# Features and Target
# ==========================================================

X = df.drop("Fire", axis=1)
y = df["Fire"]

# ==========================================================
# Train Test Split
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Records :", len(X_train))
print("Testing Records  :", len(X_test))

# ==========================================================
# Random Forest Model
# ==========================================================

print("\nTraining Random Forest Model...")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

print("Model Trained Successfully")

# ==========================================================
# Prediction
# ==========================================================

y_pred = model.predict(X_test)

# ==========================================================
# Accuracy
# ==========================================================

accuracy = accuracy_score(y_test, y_pred)

print("\n" + "=" * 65)
print("MODEL PERFORMANCE")
print("=" * 65)

print(f"\nAccuracy : {accuracy * 100:.2f}%")

# ==========================================================
# Classification Report
# ==========================================================

print("\nClassification Report")
print("-" * 65)
print(classification_report(y_test, y_pred))

# ==========================================================
# Confusion Matrix
# ==========================================================

print("\nConfusion Matrix")
print("-" * 65)
print(confusion_matrix(y_test, y_pred))

# ==========================================================
# Feature Importance
# ==========================================================

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance")
print("-" * 65)
print(importance)

# ==========================================================
# Save Model
# ==========================================================

joblib.dump(model, "forest_fire_model.pkl")

print("\nModel Saved Successfully")
print("Model Name : forest_fire_model.pkl")

# ==========================================================
# Sample Prediction
# ==========================================================

print("\n" + "=" * 65)
print("SAMPLE PREDICTION")
print("=" * 65)

sample = pd.DataFrame({
    "Temperature": [38],
    "Humidity": [25],
    "Wind": [18],
    "Rain": [0]
})

prediction = model.predict(sample)

result = encoder.inverse_transform(prediction)

print("\nInput Values")
print("-" * 65)
print(sample)

print("\nPrediction Result")
print("-" * 65)
print("Forest Fire :", result[0])

print("\nProject Executed Successfully")
print("=" * 65)