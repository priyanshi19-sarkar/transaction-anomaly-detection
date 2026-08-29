import pandas as pd
import joblib

# Load dataset
df = pd.read_csv("dataset/creditcard.csv.zip")

# Load model and scaler
model = joblib.load("models/isolation_forest.pkl")
scaler = joblib.load("models/scaler.pkl")

# Separate features
X = df.drop("Class", axis=1)

# Scale Time and Amount
X[["Time", "Amount"]] = scaler.transform(
    X[["Time", "Amount"]]
)

# Get actual fraud rows
fraud_indices = df[df["Class"] == 1].index

fraud_data = X.loc[fraud_indices]

# Predict
predictions = model.predict(fraud_data)

# Count detected anomalies
detected = sum(predictions == -1)
total = len(predictions)

print("===== FRAUD DETECTION TEST =====")
print("Total fraudulent transactions:", total)
print("Detected as anomalies:", detected)
print("Missed:", total - detected)

detection_rate = (detected / total) * 100

print("Fraud detection rate:", round(detection_rate, 2), "%")