import pandas as pd

# Load dataset
df = pd.read_csv("dataset/creditcard.csv.zip")

# Display first 5 rows
print("First 5 transactions:")
print(df.head())

# Dataset size
print("\nDataset shape:")
print(df.shape)

# Column names
print("\nColumns:")
print(df.columns.tolist())

# Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# Check fraud/normal transactions
print("\nTransaction classes:")
print(df["Class"].value_counts())