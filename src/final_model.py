import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, confusion_matrix

# Load dataset
df = pd.read_csv("dataset/creditcard.csv.zip")

# Remove duplicates
df = df.drop_duplicates()

# Separate features and target
X = df.drop("Class", axis=1)
y = df["Class"]

# Scale Time and Amount
scaler = StandardScaler()

X[["Time", "Amount"]] = scaler.fit_transform(
    X[["Time", "Amount"]]
)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Train ONLY using normal transactions
X_train_normal = X_train[y_train == 0]

print("Training transactions:", X_train_normal.shape)
print("Testing transactions:", X_test.shape)

# Create Isolation Forest
model = IsolationForest(
    n_estimators=200,
    contamination=0.003,
    random_state=42
)

# Train on normal transactions
model.fit(X_train_normal)

# Predict test transactions
predictions = model.predict(X_test)

# Convert:
# -1 = anomaly → 1
#  1 = normal  → 0
predictions = [1 if value == -1 else 0 for value in predictions]

print("\n===== CONFUSION MATRIX =====")
print(confusion_matrix(y_test, predictions))

print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(y_test, predictions))

# Create models folder
os.makedirs("models", exist_ok=True)

# Save model
joblib.dump(model, "models/isolation_forest.pkl")

# Save scaler
joblib.dump(scaler, "models/scaler.pkl")

print("\nModel saved successfully!")
print("Scaler saved successfully!")