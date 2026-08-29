import pandas as pd

# Load dataset
df = pd.read_csv("dataset/creditcard.csv.zip")

# Find actual fraudulent/anomalous transactions
anomalies = df[df["Class"] == 1]

print("Number of anomalous transactions:", len(anomalies))
print("\nFirst anomalous transaction:")
print("Time:", anomalies.iloc[0]["Time"])
print("Amount:", anomalies.iloc[0]["Amount"])
print("Class:", anomalies.iloc[0]["Class"])