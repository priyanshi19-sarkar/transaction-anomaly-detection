import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
import joblib
import os

# Load dataset
df = pd.read_csv("dataset/creditcard.csv.zip")

# Remove duplicates
df = df.drop_duplicates()

# Separate features and target
# Separate features and target
# The web application uses Time and Amount
X = df[["Time", "Amount"]]
y = df["Class"]

# Scale Time and Amount
scaler = StandardScaler()
X[["Time", "Amount"]] = scaler.fit_transform(
    X[["Time", "Amount"]]
)

# Create Isolation Forest model
model = IsolationForest(
    n_estimators=100,
    contamination=0.01,
    random_state=42
)

# Train model
model.fit(X)

# Predict anomalies
predictions = model.predict(X)

# Isolation Forest:
# 1  = normal
# -1 = anomaly

df["Prediction"] = predictions

# Convert prediction into our format
df["Anomaly"] = df["Prediction"].apply(
    lambda x: 1 if x == -1 else 0
)

print("===== MODEL RESULTS =====")

print("\nNormal transactions detected:")
print((df["Anomaly"] == 0).sum())

print("\nAnomalous transactions detected:")
print((df["Anomaly"] == 1).sum())

print("\nActual fraudulent transactions:")
print((y == 1).sum())

# Create models folder
os.makedirs("models", exist_ok=True)

# Save model and scaler
joblib.dump(model, "models/isolation_forest.pkl")
joblib.dump(scaler, "models/scaler.pkl")

print("\nModel saved successfully!")
print("Scaler saved successfully!")