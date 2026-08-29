import pandas as pd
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

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

# Create Isolation Forest
model = IsolationForest(
    n_estimators=200,
    contamination=0.0017,
    random_state=42
)

# Train ONLY on training data
model.fit(X_train)

# Predict test data
predictions = model.predict(X_test)

# Convert:
# Isolation Forest -1 = anomaly
# Isolation Forest  1 = normal
predictions = [1 if x == -1 else 0 for x in predictions]

print("\n===== CONFUSION MATRIX =====")
print(confusion_matrix(y_test, predictions))

print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(y_test, predictions))