import pandas as pd
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv("dataset/creditcard.csv.zip")

print("Original shape:", df.shape)

# Check and remove duplicate rows
duplicates = df.duplicated().sum()
print("Duplicate rows:", duplicates)

df = df.drop_duplicates()

print("Shape after removing duplicates:", df.shape)

# Check missing values
print("\nMissing values:")
print(df.isnull().sum().sum())

# Separate features and target
X = df.drop("Class", axis=1)
y = df["Class"]

print("\nFeatures shape:", X.shape)
print("Target shape:", y.shape)

# Scale Amount and Time
scaler = StandardScaler()

X[["Amount", "Time"]] = scaler.fit_transform(
    X[["Amount", "Time"]]
)

print("\nData preprocessing completed!")
print(X.head())