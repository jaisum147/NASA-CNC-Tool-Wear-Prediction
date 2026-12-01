import pandas as pd

# Load dataset
data = pd.read_csv("ai4i2020.csv")

# Display first five records
print(data.head())

# Display dataset information
print(data.info())

# Display number of rows and columns
print("Dataset shape:", data.shape)
