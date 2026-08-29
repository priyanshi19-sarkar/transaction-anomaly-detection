from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load model and scaler
model = joblib.load("models/isolation_forest.pkl")
scaler = joblib.load("models/scaler.pkl")

# Dashboard statistics
total_transactions = 0
normal_transactions = 0
anomalous_transactions = 0
transaction_history = []


@app.route("/")
def home():
    # Calculate detection rate
    if total_transactions > 0:
        normal_rate = round(
            (normal_transactions / total_transactions) * 100, 2
        )
    else:
        normal_rate = 0

    return render_template(
        "index.html",
        total=total_transactions,
        normal=normal_transactions,
        anomalous=anomalous_transactions,
        normal_rate=normal_rate
    )


@app.route("/predict", methods=["POST"])
def predict():

    global total_transactions
    global normal_transactions
    global anomalous_transactions

    amount = float(request.form["amount"])
    time = float(request.form["time"])

    # Create a sample transaction
    # Create transaction using the same features used during training
    transaction = pd.DataFrame(
        [[time, amount]],
        columns=["Time", "Amount"]
    )

    # Scale Time and Amount
    transaction[["Time", "Amount"]] = scaler.transform(
        transaction[["Time", "Amount"]]
    )

    prediction = model.predict(transaction)[0]
    score = model.decision_function(transaction)[0]

    # Update dashboard statistics
    total_transactions += 1

    if prediction == -1:
        anomalous_transactions += 1
        result = "ANOMALOUS TRANSACTION"
        message = "⚠️ Suspicious transaction detected!"
    else:
        normal_transactions += 1
        result = "NORMAL TRANSACTION"
        message = "✅ Transaction appears normal."

    # Calculate normal transaction percentage
    normal_rate = round(
        (normal_transactions / total_transactions) * 100, 2
    )
    transaction_history.append({

        "time": time,
        "amount": amount,
        "result": result,
        "score": round(score, 6)
   })

   # Keep only the latest 10 transactions
    if len(transaction_history) > 10:
        transaction_history.pop(0)

    return render_template(
        "index.html",
        result=result,
        message=message,
        score=round(score, 6),
        total=total_transactions,
        normal=normal_transactions,
        anomalous=anomalous_transactions,
        normal_rate=normal_rate,
        history=transaction_history
    )


if __name__ == "__main__":
    app.run(debug=True)