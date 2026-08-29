import pandas as pd
import joblib

# Load trained model and scaler
model = joblib.load("models/isolation_forest.pkl")
scaler = joblib.load("models/scaler.pkl")

def predict_transaction(transaction):
    data = pd.DataFrame([transaction])

    # Scale Time and Amount
    data[["Time", "Amount"]] = scaler.transform(
        data[["Time", "Amount"]]
    )

    prediction = model.predict(data)

    if prediction[0] == -1:
        return "Anomalous Transaction"
    else:
        return "Normal Transaction"


# Example transaction
transaction = {
    "Time": 406.0,
    "V1": -1.35,
    "V2": 1.05,
    "V3": -0.35,
    "V4": 2.1,
    "V5": -0.5,
    "V6": 0.2,
    "V7": -0.3,
    "V8": 0.1,
    "V9": -0.2,
    "V10": -0.4,
    "V11": 0.5,
    "V12": -0.3,
    "V13": 0.2,
    "V14": -0.5,
    "V15": 0.1,
    "V16": -0.2,
    "V17": -0.3,
    "V18": 0.2,
    "V19": 0.1,
    "V20": -0.1,
    "V21": 0.05,
    "V22": -0.05,
    "V23": 0.02,
    "V24": -0.1,
    "V25": 0.05,
    "V26": -0.02,
    "V27": 0.01,
    "V28": 0.02,
    "Amount": 100.0
}

result = predict_transaction(transaction)

print("Prediction:", result)