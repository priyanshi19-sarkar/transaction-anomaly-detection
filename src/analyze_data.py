import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("dataset/creditcard.csv.zip")

# Basic information
print("===== DATASET INFORMATION =====")
print(df.info())

# Check missing values
print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

# Check duplicate rows
print("\n===== DUPLICATES =====")
print("Number of duplicate rows:", df.duplicated().sum())

# Check transaction classes
print("\n===== TRANSACTION CLASSES =====")
print(df["Class"].value_counts())

# Percentage of each class
print("\n===== CLASS PERCENTAGE =====")
print(df["Class"].value_counts(normalize=True) * 100)

# Statistical summary
print("\n===== STATISTICAL SUMMARY =====")
print(df.describe())

# Visualize transaction classes

class_counts = df["Class"].value_counts()

plt.figure(figsize=(6, 4))
class_counts.plot(kind="bar")

plt.title("Normal vs Fraudulent Transactions")
plt.xlabel("Transaction Class")
plt.ylabel("Number of Transactions")

plt.xticks(rotation=0)
plt.tight_layout()
plt.show()