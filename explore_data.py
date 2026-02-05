import pandas as pd

# Load dataset
df = pd.read_csv("data/crypto_data.csv")

print("===================================")
print("DATASET SHAPE (rows, columns):")
print(df.shape)

print("\n===================================")
print("COLUMN NAMES:")
print(df.columns.tolist())

print("\n===================================")
print("DATA TYPES:")
print(df.dtypes)

print("\n===================================")
print("MISSING VALUES PER COLUMN:")
print(df.isnull().sum())

print("\n===================================")
print("FIRST 5 ROWS:")
print(df.head())