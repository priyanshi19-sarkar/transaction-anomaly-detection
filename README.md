# AI-Powered Transaction Anomaly Detection System

An AI-based web application that detects potentially anomalous financial transactions using Machine Learning and provides real-time risk analysis.

## Features

- Transaction anomaly detection using Isolation Forest
- Transaction amount and time analysis
- Anomaly score calculation
- Normal and anomalous transaction classification
- Risk-level indication
- Transaction monitoring dashboard
- Recent transaction history
- Flask-based web interface

## Technologies Used

- Python
- Flask
- Pandas
- Scikit-learn
- Joblib
- HTML
- CSS
- Machine Learning

## Machine Learning Model

The project uses the **Isolation Forest** algorithm for unsupervised anomaly detection.

The model identifies transactions that differ significantly from normal transaction patterns.

### Prediction

- `1` → Normal transaction
- `-1` → Anomalous transaction

## Project Structure

```text
transaction-anomaly-detection/
│
├── app/
│   ├── app.py
│   ├── templates/
│   │   └── index.html
│   └── static/
│       └── style.css
│
├── models/
│   ├── isolation_forest.pkl
│   └── scaler.pkl
│
├── src/
│   ├── train_model.py
│   ├── predict.py
│   ├── predict_transaction.py
│   └── ...
│
├── requirements.txt
├── .gitignore
└── README.md