import pandas as pd

data = pd.read_csv("ai4i2020.csv")

print("Dataset information:")
print(data.info())

print("\nMissing values:")
print(data.isnull().sum())

print("\nStatistical summary:")
print(data.describe())

print("\nMachine failure counts:")
print(data["Machine failure"].value_counts())