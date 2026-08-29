import pandas as pd
import joblib

# Load dataset
df = pd.read_csv("dataset/creditcard.csv.zip")

# Get an actual fraudulent transaction
fraud = df[df["Class"] == 1].iloc[0]

# Load trained model and scaler
model = joblib.load("models/isolation_forest.pkl")
scaler = joblib.load("models/scaler.pkl")

# Get all features except Class
features = df.drop("Class", axis=1).columns.tolist()

# Create one-row DataFrame
transaction = pd.DataFrame([fraud[features].values], columns=features)

# Scale Time and Amount
transaction[["Time", "Amount"]] = scaler.transform(
    transaction[["Time", "Amount"]]
)

# Predict
prediction = model.predict(transaction)[0]
score = model.decision_function(transaction)[0]

print("===== REAL ANOMALY TEST =====")
print("Actual Class:", int(fraud["Class"]))
print("Time:", fraud["Time"])
print("Amount:", fraud["Amount"])
print("Model Prediction:", prediction)
print("Anomaly Score:", round(score, 6))

if prediction == -1:
    print("RESULT: ANOMALOUS TRANSACTION")
else:
    print("RESULT: NORMAL TRANSACTION")