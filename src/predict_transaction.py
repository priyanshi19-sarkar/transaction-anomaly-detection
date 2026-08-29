import pandas as pd
import joblib

# Load trained model and scaler
model = joblib.load("models/isolation_forest.pkl")
scaler = joblib.load("models/scaler.pkl")

# Load dataset
df = pd.read_csv("dataset/creditcard.csv.zip")
df = df.drop_duplicates()

# Select one transaction for testing
transaction = df.drop("Class", axis=1).iloc[[0]]

# Scale Time and Amount
transaction[["Time", "Amount"]] = scaler.transform(
    transaction[["Time", "Amount"]]
)

# Make prediction
prediction = model.predict(transaction)[0]

# Get anomaly score
score = model.decision_function(transaction)[0]

print("===== TRANSACTION ANALYSIS =====")

print("Anomaly Score:", round(score, 6))

if prediction == -1:
    print("Status: ANOMALOUS")
    print("⚠️ Suspicious transaction detected!")
else:
    print("Status: NORMAL")
    print("✅ Transaction appears normal.")