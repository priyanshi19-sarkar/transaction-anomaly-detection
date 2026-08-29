import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score, f1_score

# Load dataset
df = pd.read_csv("dataset/creditcard.csv.zip")
df = df.drop_duplicates()

X = df.drop("Class", axis=1)
y = df["Class"]

# Scale Time and Amount
scaler = StandardScaler()
X[["Time", "Amount"]] = scaler.fit_transform(
    X[["Time", "Amount"]]
)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

contamination_values = [0.001, 0.0017, 0.002, 0.003, 0.005]

print("===== MODEL COMPARISON =====")

for contamination in contamination_values:

    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=42
    )

    model.fit(X_train)

    prediction = model.predict(X_test)

    # -1 = anomaly, 1 = normal
    prediction = [1 if value == -1 else 0 for value in prediction]

    precision = precision_score(y_test, prediction, zero_division=0)
    recall = recall_score(y_test, prediction, zero_division=0)
    f1 = f1_score(y_test, prediction, zero_division=0)

    print("\nContamination:", contamination)
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))